"""A no-hardware vLLM executor that blocks on ATLAHS/HTSim.

This adapter is loaded through vLLM's public custom executor backend.  It
keeps the real vLLM V1 scheduler and engine loop, but replaces model execution
with a blocking simulator call and deterministic synthetic token output.
"""

from __future__ import annotations

import csv
import os
import time
from concurrent.futures import Future
from functools import cached_property
from pathlib import Path
from typing import Any

import torch

from vllm.tasks import SupportedTask
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import ModelRunnerOutput

from .bridge import BlockingSimulatorBridge


class AtlahsClosedLoopExecutor(Executor):
    """Drive an external simulator once per vLLM scheduler iteration.

    This executor never initializes a model worker, allocates a hardware KV
    cache, or runs a model kernel.  A tiny logical KV-cache specification is
    exposed only so vLLM's production scheduler exercises its normal
    allocation, prefill, decode, and completion paths.
    """

    supports_pp = False

    def _init_executor(self) -> None:
        self.bridge = BlockingSimulatorBridge.from_env()
        self.synthetic_token_id = int(
            os.environ.get("ATLAHS_CLOSED_LOOP_SYNTHETIC_TOKEN_ID", "42")
        )
        self.prompt_lengths: dict[str, int] = {}
        self.max_output_tokens: dict[str, int] = {}
        self.generated_tokens: dict[str, int] = {}
        self.first_seen_ns: dict[str, int] = {}
        self.first_token_ns: dict[str, int] = {}
        self.completed_ns: dict[str, int] = {}
        self.request_steps: dict[str, int] = {}

    def get_kv_cache_specs(self) -> list[dict[str, KVCacheSpec]]:
        """Return one minimal logical attention layer for scheduler state."""

        spec = FullAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        )
        return [{"atlahs.logical_attention": spec}]

    def determine_available_memory(self) -> list[int]:
        """Provide logical capacity without querying any hardware device."""

        logical_memory_mib = int(
            os.environ.get("ATLAHS_CLOSED_LOOP_LOGICAL_KV_MIB", "64")
        )
        return [logical_memory_mib * 1024 * 1024]

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        """Accept scheduler KV configuration without allocating memory."""

        if len(kv_cache_configs) != 1:
            raise RuntimeError(
                "the closed-loop executor expects one logical vLLM worker"
            )

    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        """Block on the simulator, then return deterministic token IDs."""

        start_ns = time.monotonic_ns()
        step = self._scheduler_step_manifest(scheduler_output, start_ns)
        result = self.bridge.run(step)
        output = self._make_model_output(scheduler_output, time.monotonic_ns())
        step_record = {
            "iteration": result.iteration,
            "execute_wall_time_s": (time.monotonic_ns() - start_ns) / 1e9,
            "simulator_wall_time_s": result.wall_time_s,
            "simulated_time_us": result.simulated_time_us,
            "sampled_request_count": sum(
                bool(token_ids) for token_ids in output.sampled_token_ids
            ),
        }
        self._append_csv(self.bridge.output_dir / "executor-steps.csv", step_record)
        self._write_request_metrics()

        if not non_block:
            return output
        future: Future[ModelRunnerOutput] = Future()
        future.set_result(output)
        return future

    def collective_rpc(
        self,
        method: str | Any,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
    ) -> Any:
        """Handle control-plane no-ops and reject worker-dependent RPCs."""

        if method == "reset_mm_cache":
            result = [None]
            if not non_block:
                return result
            future: Future[list[None]] = Future()
            future.set_result(result)
            return future
        raise NotImplementedError(
            f"closed-loop executor has no worker RPC target for {method!r}"
        )

    @cached_property
    def supported_tasks(self) -> tuple[SupportedTask, ...]:
        """The adapter implements only deterministic generation."""

        return ("generate",)

    def check_health(self) -> None:
        """The bridge is healthy while its output directory remains writable."""

        if not os.access(self.bridge.output_dir, os.W_OK):
            raise RuntimeError(
                f"closed-loop output is not writable: {self.bridge.output_dir}"
            )

    def shutdown(self) -> None:
        """Flush request metrics; there is no hardware worker to stop."""

        self._write_request_metrics()

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        """Synchronous simulation is intentionally incompatible with overlap."""

        return False

    def _scheduler_step_manifest(
        self, scheduler_output: SchedulerOutput, start_ns: int
    ) -> dict[str, Any]:
        new_requests = {
            request.req_id: request for request in scheduler_output.scheduled_new_reqs
        }
        cached = scheduler_output.scheduled_cached_reqs
        cached_state = {
            req_id: {
                "num_computed_tokens": cached.num_computed_tokens[index],
                "num_output_tokens": cached.num_output_tokens[index],
            }
            for index, req_id in enumerate(cached.req_ids)
        }
        requests = []
        for req_id, scheduled_tokens in scheduler_output.num_scheduled_tokens.items():
            if req_id in new_requests:
                request = new_requests[req_id]
                prompt_length = len(request.prompt_token_ids or [])
                num_computed_tokens = request.num_computed_tokens
                num_output_tokens = 0
                self.prompt_lengths[req_id] = prompt_length
                if request.sampling_params is None:
                    raise RuntimeError("closed-loop generation needs sampling params")
                self.max_output_tokens[req_id] = request.sampling_params.max_tokens
                self.generated_tokens.setdefault(req_id, 0)
                self.first_seen_ns.setdefault(req_id, start_ns)
                self.request_steps.setdefault(req_id, 0)
            else:
                state = cached_state[req_id]
                prompt_length = self.prompt_lengths[req_id]
                num_computed_tokens = state["num_computed_tokens"]
                num_output_tokens = state["num_output_tokens"]
            phase = "prefill" if num_computed_tokens < prompt_length else "decode"
            self.request_steps[req_id] = self.request_steps.get(req_id, 0) + 1
            requests.append(
                {
                    "request_id": req_id,
                    "phase": phase,
                    "prompt_tokens": prompt_length,
                    "num_computed_tokens_before": num_computed_tokens,
                    "num_output_tokens_before": num_output_tokens,
                    "num_scheduled_tokens": scheduled_tokens,
                }
            )

        return {
            "executor": "AtlahsClosedLoopExecutor",
            "total_num_scheduled_tokens": (scheduler_output.total_num_scheduled_tokens),
            "requests": requests,
            "finished_request_ids": sorted(scheduler_output.finished_req_ids),
        }

    def _make_model_output(
        self, scheduler_output: SchedulerOutput, completed_ns: int
    ) -> ModelRunnerOutput:
        new_requests = {
            request.req_id: request for request in scheduler_output.scheduled_new_reqs
        }
        cached = scheduler_output.scheduled_cached_reqs
        cached_computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
        req_ids = list(scheduler_output.num_scheduled_tokens)
        sampled_token_ids: list[list[int]] = []

        for req_id in req_ids:
            if req_id in new_requests:
                computed_before = new_requests[req_id].num_computed_tokens
            else:
                computed_before = cached_computed[req_id]
            computed_after = (
                computed_before + scheduler_output.num_scheduled_tokens[req_id]
            )
            if computed_after < self.prompt_lengths[req_id]:
                sampled_token_ids.append([])
                continue

            sampled_token_ids.append([self.synthetic_token_id])
            generated = self.generated_tokens.get(req_id, 0) + 1
            self.generated_tokens[req_id] = generated
            self.first_token_ns.setdefault(req_id, completed_ns)
            if generated >= self.max_output_tokens[req_id]:
                self.completed_ns.setdefault(req_id, completed_ns)

        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: index for index, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled_token_ids,
        )

    def _write_request_metrics(self) -> None:
        path = self.bridge.output_dir / "request-metrics.csv"
        rows = []
        for req_id, first_seen_ns in self.first_seen_ns.items():
            first_token_ns = self.first_token_ns.get(req_id)
            completed_ns = self.completed_ns.get(req_id)
            rows.append(
                {
                    "request_id": req_id,
                    "prompt_tokens": self.prompt_lengths[req_id],
                    "output_tokens": self.generated_tokens.get(req_id, 0),
                    "scheduler_iterations": self.request_steps.get(req_id, 0),
                    "ttft_s": (
                        (first_token_ns - first_seen_ns) / 1e9
                        if first_token_ns is not None
                        else ""
                    ),
                    "ttot_s": (
                        (completed_ns - first_seen_ns) / 1e9
                        if completed_ns is not None
                        else ""
                    ),
                    "completed": completed_ns is not None,
                }
            )
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _append_csv(path: Path, record: dict[str, Any]) -> None:
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

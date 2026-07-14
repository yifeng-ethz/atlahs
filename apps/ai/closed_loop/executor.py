"""A no-hardware vLLM executor that blocks on ATLAHS/HTSim.

This adapter is loaded through vLLM's public custom executor backend.  It
keeps the real vLLM V1 scheduler and engine loop, but replaces model execution
with a blocking simulator call. Captured token IDs advance scheduler state until
the final unprocessed output, where a sentinel completes the request. Captured
routing remains the traffic source.
"""

from __future__ import annotations

import csv
import hashlib
import json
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
from .routing_artifact import RoutingArtifact, RoutingArtifactError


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
        self.request_indices: dict[str, int] = {}
        self.token_sequences: dict[str, list[int]] = {}
        self.simulated_elapsed_s: dict[str, float] = {}
        self.simulated_first_token_s: dict[str, float] = {}
        self.simulated_completed_s: dict[str, float] = {}
        self.latency_scope: str | None = None
        self.backend: str | None = None
        self.comparison_eligible: bool | None = None
        self.comparison_status: str | None = None
        self.comparison_reasons: tuple[str, ...] | None = None
        self.run_manifest_sha256: str | None = None
        self.comparison_key_sha256: str | None = None
        self.run_manifest_fields: dict[str, str | int | bool | None] = {}
        self.run_start_iteration: int | None = None
        self.run_iteration_count = 0
        routing_trace = os.environ.get("ATLAHS_CLOSED_LOOP_ROUTING_TRACE")
        if not routing_trace:
            raise RuntimeError(
                "ATLAHS_CLOSED_LOOP_ROUTING_TRACE is required: the hardware-free "
                "executor replays routes captured by a real MoE forward pass and "
                "will not invent expert destinations from scheduler token counts"
            )
        self.routing_trace = Path(routing_trace).expanduser().resolve()
        if not self.routing_trace.is_file():
            raise RuntimeError(f"routing trace does not exist: {self.routing_trace}")
        self.routing_trace_sha256 = self._sha256(self.routing_trace)
        self._load_routing_artifact()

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
        """Block on the simulator, then return captured next-token IDs."""

        start_ns = time.monotonic_ns()
        step = self._scheduler_step_manifest(scheduler_output, start_ns)
        result = self.bridge.run(step)
        result_scope = str(result.payload.get("latency_scope", "unspecified"))
        result_backend = str(result.payload.get("backend", "unspecified"))
        comparison = result.payload.get("comparison_eligibility")
        if not isinstance(comparison, dict):
            comparison = {
                "eligible": False,
                "status": "exploratory-non-comparable",
                "reasons": ["simulator-result-omitted-comparison-eligibility"],
            }
        eligible = comparison.get("eligible")
        status = comparison.get("status")
        reasons = comparison.get("reasons")
        if (
            not isinstance(eligible, bool)
            or not isinstance(status, str)
            or not status
            or not isinstance(reasons, list)
            or any(not isinstance(reason, str) or not reason for reason in reasons)
        ):
            raise RuntimeError("simulator returned invalid comparison eligibility")
        comparison_reasons = tuple(reasons)
        if self.latency_scope is None:
            self.latency_scope = result_scope
        elif self.latency_scope != result_scope:
            raise RuntimeError(
                "simulator changed latency_scope between scheduler iterations: "
                f"{self.latency_scope!r} -> {result_scope!r}"
            )
        if self.backend is None:
            self.backend = result_backend
        elif self.backend != result_backend:
            raise RuntimeError(
                "simulator changed backend between scheduler iterations: "
                f"{self.backend!r} -> {result_backend!r}"
            )
        if self.comparison_eligible is None:
            self.comparison_eligible = eligible
            self.comparison_status = status
            self.comparison_reasons = comparison_reasons
        elif (
            self.comparison_eligible != eligible
            or self.comparison_status != status
            or self.comparison_reasons != comparison_reasons
        ):
            raise RuntimeError(
                "simulator changed comparison eligibility between iterations"
            )
        self._record_run_manifest(result.payload)
        simulated_delta_s = result.simulated_time_us / 1e6
        for req_id in scheduler_output.num_scheduled_tokens:
            self.simulated_elapsed_s[req_id] = (
                self.simulated_elapsed_s.get(req_id, 0.0) + simulated_delta_s
            )
        output = self._make_model_output(scheduler_output, time.monotonic_ns())
        step_record = {
            "iteration": result.iteration,
            "execute_wall_time_s": (time.monotonic_ns() - start_ns) / 1e9,
            "simulator_wall_time_s": result.wall_time_s,
            "simulated_time_us": result.simulated_time_us,
            "comparison_eligible": eligible,
            "comparison_status": status,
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

    def _load_routing_artifact(self) -> None:
        try:
            artifact = RoutingArtifact.load(self.routing_trace)
        except RoutingArtifactError as error:
            raise RuntimeError(f"cannot load routing trace: {error}") from error
        if artifact.token_ids is None:
            raise RuntimeError(
                "routing trace needs token_ids for content-correct scheduler replay"
            )
        self.routing_artifact = artifact
        self.artifact_prompt_counts = self._artifact_counts(
            artifact, "prompt_token_counts"
        )
        self.artifact_generated_counts = self._artifact_counts(
            artifact, "generated_token_counts"
        )
        self.artifact_token_ids = {
            (int(request_index), int(position)): int(token_id)
            for request_index, position, token_id in zip(
                artifact.request_index,
                artifact.sequence_position,
                artifact.token_ids,
            )
        }
        for request_index, (prompt_count, generated_count) in enumerate(
            zip(self.artifact_prompt_counts, self.artifact_generated_counts)
        ):
            expected_positions = list(range(prompt_count + generated_count - 1))
            actual_positions = sorted(
                position
                for index, position in self.artifact_token_ids
                if index == request_index
            )
            if actual_positions != expected_positions:
                raise RuntimeError(
                    f"routing trace request {request_index} does not contain the "
                    "exact processed-token positions implied by its metadata"
                )

    @staticmethod
    def _artifact_counts(artifact: RoutingArtifact, name: str) -> tuple[int, ...]:
        metadata = artifact.metadata.get("user")
        values = metadata.get(name) if isinstance(metadata, dict) else None
        if not isinstance(values, list) or len(values) != len(artifact.request_ids):
            raise RuntimeError(
                f"routing trace needs one {name} value per captured request"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in values
        ):
            raise RuntimeError(f"routing trace {name} values must be positive integers")
        return tuple(values)

    def _register_new_request(
        self, req_id: str, request: Any, request_index: int, start_ns: int
    ) -> None:
        if request_index >= len(self.routing_artifact.request_ids):
            raise RuntimeError(
                f"scheduler request {req_id!r} has no captured request index"
            )
        if req_id in self.token_sequences:
            raise RuntimeError(f"scheduler request {req_id!r} was registered twice")

        prompt_token_ids = [
            int(token_id) for token_id in request.prompt_token_ids or []
        ]
        prompt_count = self.artifact_prompt_counts[request_index]
        expected_prompt = [
            self.artifact_token_ids[(request_index, position)]
            for position in range(prompt_count)
        ]
        if prompt_token_ids != expected_prompt:
            raise RuntimeError(
                f"scheduler request {req_id!r} prompt token IDs do not match "
                f"captured request index {request_index}"
            )
        if request.sampling_params is None:
            raise RuntimeError("closed-loop generation needs sampling params")
        max_output_tokens = int(request.sampling_params.max_tokens)
        expected_output_tokens = self.artifact_generated_counts[request_index]
        if max_output_tokens != expected_output_tokens:
            raise RuntimeError(
                f"scheduler request {req_id!r} max_tokens={max_output_tokens} does "
                f"not match captured output count {expected_output_tokens}"
            )

        self.prompt_lengths[req_id] = prompt_count
        self.max_output_tokens[req_id] = max_output_tokens
        self.generated_tokens[req_id] = 0
        self.first_seen_ns[req_id] = start_ns
        self.request_steps[req_id] = 0
        self.token_sequences[req_id] = prompt_token_ids
        self.simulated_elapsed_s[req_id] = 0.0

    def _scheduled_token_ids(
        self, req_id: str, request_index: int, start: int, count: int
    ) -> list[int]:
        end = start + count
        expected = []
        for position in range(start, end):
            key = (request_index, position)
            if key not in self.artifact_token_ids:
                raise RuntimeError(
                    f"routing trace has no processed token for request {req_id!r} "
                    f"at sequence position {position}"
                )
            expected.append(self.artifact_token_ids[key])
        sequence = self.token_sequences[req_id]
        if end > len(sequence) or sequence[start:end] != expected:
            raise RuntimeError(
                f"scheduler token sequence for request {req_id!r} does not match "
                f"captured positions [{start}, {end})"
            )
        return expected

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
                request_index = self.request_indices.setdefault(
                    req_id, len(self.request_indices)
                )
                self._register_new_request(req_id, request, request_index, start_ns)
                prompt_length = self.prompt_lengths[req_id]
                num_computed_tokens = request.num_computed_tokens
                num_output_tokens = 0
            else:
                state = cached_state[req_id]
                prompt_length = self.prompt_lengths[req_id]
                num_computed_tokens = state["num_computed_tokens"]
                num_output_tokens = state["num_output_tokens"]
                if num_output_tokens != self.generated_tokens[req_id]:
                    raise RuntimeError(
                        f"scheduler request {req_id!r} reports {num_output_tokens} "
                        "output tokens, but the replay sequence contains "
                        f"{self.generated_tokens[req_id]}"
                    )
            phase = "prefill" if num_computed_tokens < prompt_length else "decode"
            self.request_steps[req_id] = self.request_steps.get(req_id, 0) + 1
            request_index = self.request_indices[req_id]
            token_ids = self._scheduled_token_ids(
                req_id,
                request_index,
                num_computed_tokens,
                scheduled_tokens,
            )
            requests.append(
                {
                    "request_id": req_id,
                    "request_index": request_index,
                    "phase": phase,
                    "prompt_tokens": prompt_length,
                    "num_computed_tokens_before": num_computed_tokens,
                    "num_output_tokens_before": num_output_tokens,
                    "num_scheduled_tokens": scheduled_tokens,
                    "token_ids": token_ids,
                }
            )

        return {
            "executor": "AtlahsClosedLoopExecutor",
            "total_num_scheduled_tokens": (scheduler_output.total_num_scheduled_tokens),
            "requests": requests,
            "finished_request_ids": sorted(scheduler_output.finished_req_ids),
            "routing_trace": {
                "path": str(self.routing_trace),
                "sha256": self.routing_trace_sha256,
                "mode": "trace-replay",
            },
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

            sequence = self.token_sequences[req_id]
            if computed_after != len(sequence):
                raise RuntimeError(
                    f"scheduler request {req_id!r} would sample after sequence "
                    f"position {computed_after}, but {len(sequence)} tokens are known"
                )
            request_index = self.request_indices[req_id]
            generated_before = self.generated_tokens.get(req_id, 0)
            expected_outputs = self.artifact_generated_counts[request_index]
            if generated_before >= expected_outputs:
                raise RuntimeError(
                    f"scheduler request {req_id!r} exceeded its captured output count"
                )
            next_position = computed_after
            sampled_token_id = self.artifact_token_ids.get(
                (request_index, next_position)
            )
            is_final_output = generated_before + 1 == expected_outputs
            final_unprocessed_position = (
                self.prompt_lengths[req_id] + expected_outputs - 1
            )
            if sampled_token_id is None:
                if not is_final_output or next_position != final_unprocessed_position:
                    raise RuntimeError(
                        f"routing trace is missing the next captured token for "
                        f"request {req_id!r} at sequence position {next_position}"
                    )
                sampled_token_id = self.synthetic_token_id

            sampled_token_ids.append([sampled_token_id])
            sequence.append(sampled_token_id)
            generated = generated_before + 1
            self.generated_tokens[req_id] = generated
            self.first_token_ns.setdefault(req_id, completed_ns)
            self.simulated_first_token_s.setdefault(
                req_id, self.simulated_elapsed_s[req_id]
            )
            if generated >= self.max_output_tokens[req_id]:
                self.completed_ns.setdefault(req_id, completed_ns)
                self.simulated_completed_s.setdefault(
                    req_id, self.simulated_elapsed_s[req_id]
                )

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
                    "backend": self.backend or "unspecified",
                    "prompt_tokens": self.prompt_lengths[req_id],
                    "output_tokens": self.generated_tokens.get(req_id, 0),
                    "scheduler_iterations": self.request_steps.get(req_id, 0),
                    "latency_basis": "htsim_virtual_time",
                    "latency_scope": self.latency_scope or "unspecified",
                    "comparison_eligible": bool(self.comparison_eligible),
                    "comparison_status": (
                        self.comparison_status or "exploratory-non-comparable"
                    ),
                    "comparison_reasons": json.dumps(
                        self.comparison_reasons
                        or ("simulator-result-omitted-comparison-eligibility",)
                    ),
                    **self.run_manifest_fields,
                    "ttft_s": (
                        self.simulated_first_token_s[req_id]
                        if req_id in self.simulated_first_token_s
                        else ""
                    ),
                    "ttot_s": (
                        self.simulated_completed_s[req_id]
                        if req_id in self.simulated_completed_s
                        else ""
                    ),
                    "scheduled_service_wall_ttft_s": (
                        (first_token_ns - first_seen_ns) / 1e9
                        if first_token_ns is not None
                        else ""
                    ),
                    "scheduled_service_wall_ttot_s": (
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

    def _record_run_manifest(self, payload: dict[str, Any]) -> None:
        """Bind request metrics to immutable inputs and a comparison contract."""

        artifacts = payload.get("artifacts")
        routing = payload.get("routing_artifact")
        commands = payload.get("commands")
        if not isinstance(artifacts, dict) or not isinstance(routing, dict):
            raise RuntimeError("simulator result omitted immutable artifact records")
        if not isinstance(commands, dict):
            raise RuntimeError("simulator result omitted its command provenance")

        iteration = payload.get("iteration")
        base_seed = commands.get("base_seed")
        iteration_seed = commands.get("iteration_seed")
        seed_policy = commands.get("seed_policy")
        if (
            isinstance(iteration, bool)
            or not isinstance(iteration, int)
            or isinstance(base_seed, bool)
            or not isinstance(base_seed, int)
            or isinstance(iteration_seed, bool)
            or not isinstance(iteration_seed, int)
            or seed_policy != "base-plus-iteration"
            or iteration_seed != base_seed + iteration
        ):
            raise RuntimeError("simulator result has an invalid RNG seed contract")
        if self.run_start_iteration is None:
            self.run_start_iteration = iteration
        expected_iteration = self.run_start_iteration + self.run_iteration_count
        if iteration != expected_iteration:
            raise RuntimeError(
                "simulator iterations are not contiguous within the run contract"
            )

        def digest(name: str) -> str:
            record = artifacts.get(name)
            value = record.get("sha256") if isinstance(record, dict) else None
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise RuntimeError(
                    f"simulator result has no valid SHA-256 for {name!r}"
                )
            return value

        content_sha256 = routing.get("content_sha256")
        if not isinstance(content_sha256, str) or len(content_sha256) != 64:
            raise RuntimeError("simulator result omitted routing content SHA-256")
        vllm_source_json = os.environ.get("ATLAHS_CLOSED_LOOP_VLLM_SOURCE", "{}")
        try:
            vllm_source = json.loads(vllm_source_json)
        except json.JSONDecodeError as error:
            raise RuntimeError("invalid ATLAHS_CLOSED_LOOP_VLLM_SOURCE") from error
        if not isinstance(vllm_source, dict):
            raise RuntimeError("ATLAHS_CLOSED_LOOP_VLLM_SOURCE must be a JSON object")

        scheduler_contract = {
            "scheduler_shell_model": str(self.model_config.model),
            "scheduler_shell_model_revision": self.model_config.revision,
            "max_model_len": int(self.model_config.max_model_len),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
            "max_num_seqs": int(self.scheduler_config.max_num_seqs),
            "block_size": int(self.cache_config.block_size),
            "vllm_source": vllm_source,
        }
        htsim_revision = str(commands.get("htsim_revision", "unreported"))
        comparison_contract = {
            "routing_file_sha256": digest("routing_npz"),
            "routing_content_sha256": content_sha256,
            "topology_sha256": digest("topology"),
            "txt2bin_sha256": digest("txt2bin_executable"),
            "htsim_source_revision": htsim_revision,
            "rng_seed_contract": {
                "base_seed": base_seed,
                "policy": seed_policy,
                "run_start_iteration": self.run_start_iteration,
            },
            "network_contract": payload.get("network_contract"),
            "scheduler_contract": scheduler_contract,
        }
        full_contract = {
            "schema": "atlahs-closed-loop-run-manifest-v1",
            "comparison_contract": comparison_contract,
            "backend_id": payload.get("backend_id"),
            "backend_contract": payload.get("backend_contract"),
            "htsim_executable_sha256": digest("htsim_executable"),
        }
        comparison_sha256 = self._json_sha256(comparison_contract)
        full_sha256 = self._json_sha256(full_contract)
        if self.run_manifest_sha256 is None:
            self.run_manifest_sha256 = full_sha256
            self.comparison_key_sha256 = comparison_sha256
            self.run_manifest_fields = {
                "run_id": full_sha256[:16],
                "run_manifest_sha256": full_sha256,
                "comparison_key_sha256": comparison_sha256,
                "routing_artifact_sha256": digest("routing_npz"),
                "topology_sha256": digest("topology"),
                "htsim_executable_sha256": digest("htsim_executable"),
                "htsim_revision": htsim_revision,
                "vllm_revision": str(vllm_source.get("commit", "unreported")),
                "vllm_source_dirty": bool(vllm_source.get("dirty", True)),
                "scheduler_shell_model": str(self.model_config.model),
                "scheduler_shell_model_revision": (
                    self.model_config.revision or "unreported"
                ),
                "max_num_batched_tokens": int(
                    self.scheduler_config.max_num_batched_tokens
                ),
                "rng_base_seed": base_seed,
                "rng_run_start_iteration": self.run_start_iteration,
            }
            manifest = {
                **full_contract,
                "run_manifest_sha256": full_sha256,
                "comparison_key_sha256": comparison_sha256,
            }
            (self.bridge.output_dir / "run-manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        elif (
            self.run_manifest_sha256 != full_sha256
            or self.comparison_key_sha256 != comparison_sha256
        ):
            raise RuntimeError(
                "immutable run or comparison contract changed between iterations"
            )
        self.run_iteration_count += 1

    @staticmethod
    def _json_sha256(value: Any) -> str:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _append_csv(path: Path, record: dict[str, Any]) -> None:
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as input_file:
            for block in iter(lambda: input_file.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

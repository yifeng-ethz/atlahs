"""Tests for exact token replay through the no-hardware executor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from apps.ai.closed_loop.executor import AtlahsClosedLoopExecutor
from apps.ai.closed_loop.routing_artifact import RoutingArtifact


def make_artifact(path: Path) -> None:
    artifact = RoutingArtifact.create(
        request_ids=["capture-0"],
        request_index=[0, 0, 0, 0],
        sequence_position=[0, 1, 2, 3],
        token_ids=[10, 11, 20, 21],
        phases=["prefill", "prefill", "decode", "decode"],
        source_gpu_rank=[0] * 4,
        logical_expert_ids=np.asarray([[[0, 1]]] * 4),
        moe_layer_ids=[1],
        expert_to_gpu_rank=[0, 1],
        gpu_rank_to_node=[0, 1],
        dispatch_payload_bytes=16,
        combine_payload_bytes=16,
        provenance={"source": "test"},
        metadata={
            "prompt_token_counts": [2],
            "generated_token_counts": [3],
        },
    )
    artifact.save(path)


def scheduler_output(
    *,
    new_request: object | None = None,
    computed_before: int = 0,
    output_tokens_before: int = 0,
) -> SimpleNamespace:
    req_id = "replay-0"
    cached = SimpleNamespace(
        req_ids=[] if new_request is not None else [req_id],
        num_computed_tokens=[] if new_request is not None else [computed_before],
        num_output_tokens=[] if new_request is not None else [output_tokens_before],
    )
    scheduled_tokens = 2 if new_request is not None else 1
    return SimpleNamespace(
        scheduled_new_reqs=[] if new_request is None else [new_request],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={req_id: scheduled_tokens},
        total_num_scheduled_tokens=scheduled_tokens,
        finished_req_ids=set(),
    )


class ExecutorTokenReplayTest(unittest.TestCase):
    def make_executor(self, path: Path) -> AtlahsClosedLoopExecutor:
        executor = AtlahsClosedLoopExecutor.__new__(AtlahsClosedLoopExecutor)
        executor.routing_trace = path
        executor.routing_trace_sha256 = "test-sha256"
        executor.synthetic_token_id = 99
        executor.prompt_lengths = {}
        executor.max_output_tokens = {}
        executor.generated_tokens = {}
        executor.first_seen_ns = {}
        executor.first_token_ns = {}
        executor.completed_ns = {}
        executor.request_steps = {}
        executor.request_indices = {}
        executor.token_sequences = {}
        executor.simulated_elapsed_s = {}
        executor.simulated_first_token_s = {}
        executor.simulated_completed_s = {}
        executor.run_manifest_sha256 = None
        executor.comparison_key_sha256 = None
        executor.run_manifest_fields = {}
        executor.run_start_iteration = None
        executor.run_iteration_count = 0
        executor._load_routing_artifact()
        return executor

    def test_manifest_and_sampling_follow_captured_token_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "routes.npz"
            make_artifact(path)
            executor = self.make_executor(path)
            new_request = SimpleNamespace(
                req_id="replay-0",
                prompt_token_ids=[10, 11],
                num_computed_tokens=0,
                sampling_params=SimpleNamespace(max_tokens=3),
            )

            prefill = scheduler_output(new_request=new_request)
            prefill_manifest = executor._scheduler_step_manifest(prefill, 100)
            self.assertEqual(prefill_manifest["requests"][0]["token_ids"], [10, 11])
            self.assertEqual(
                executor._make_model_output(prefill, 200).sampled_token_ids,
                [[20]],
            )

            first_decode = scheduler_output(computed_before=2, output_tokens_before=1)
            decode_manifest = executor._scheduler_step_manifest(first_decode, 300)
            self.assertEqual(decode_manifest["requests"][0]["token_ids"], [20])
            self.assertEqual(
                executor._make_model_output(first_decode, 400).sampled_token_ids,
                [[21]],
            )

            final_decode = scheduler_output(computed_before=3, output_tokens_before=2)
            final_manifest = executor._scheduler_step_manifest(final_decode, 500)
            self.assertEqual(final_manifest["requests"][0]["token_ids"], [21])
            self.assertEqual(
                executor._make_model_output(final_decode, 600).sampled_token_ids,
                [[99]],
            )
            self.assertEqual(executor.token_sequences["replay-0"], [10, 11, 20, 21, 99])

    def test_rejects_prompt_content_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "routes.npz"
            make_artifact(path)
            executor = self.make_executor(path)
            request = SimpleNamespace(
                req_id="replay-0",
                prompt_token_ids=[10, 12],
                num_computed_tokens=0,
                sampling_params=SimpleNamespace(max_tokens=3),
            )

            with self.assertRaisesRegex(RuntimeError, "prompt token IDs do not match"):
                executor._scheduler_step_manifest(
                    scheduler_output(new_request=request), 100
                )

    def test_run_manifest_binds_metrics_to_immutable_comparison_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            path = directory / "routes.npz"
            make_artifact(path)
            executor = self.make_executor(path)
            executor.bridge = SimpleNamespace(output_dir=directory)
            executor.model_config = SimpleNamespace(
                model="scheduler-shell",
                revision="model-commit",
                max_model_len=128,
            )
            executor.scheduler_config = SimpleNamespace(
                max_num_batched_tokens=16,
                max_num_seqs=1,
            )
            executor.cache_config = SimpleNamespace(block_size=16)
            artifacts = {
                "routing_npz": {"sha256": "a" * 64},
                "topology": {"sha256": "b" * 64},
                "txt2bin_executable": {"sha256": "c" * 64},
                "htsim_executable": {"sha256": "d" * 64},
            }
            payload = {
                "iteration": 0,
                "artifacts": artifacts,
                "routing_artifact": {"content_sha256": "e" * 64},
                "commands": {
                    "htsim_revision": "htsim-commit",
                    "seed_policy": "base-plus-iteration",
                    "base_seed": 7,
                    "iteration_seed": 7,
                },
                "network_contract": {"link_bps": 400_000_000_000},
                "backend_id": "dcqcn",
                "backend_contract": {"profile": "dcqcn"},
            }
            with mock.patch.dict(
                "os.environ",
                {
                    "ATLAHS_CLOSED_LOOP_VLLM_SOURCE": (
                        '{"commit":"vllm-commit","dirty":false}'
                    )
                },
            ):
                executor._record_run_manifest(payload)
                executor._record_run_manifest(
                    {
                        **payload,
                        "iteration": 1,
                        "commands": {
                            **payload["commands"],
                            "iteration_seed": 8,
                        },
                    }
                )

            self.assertTrue((directory / "run-manifest.json").is_file())
            self.assertEqual(
                executor.run_manifest_fields["comparison_key_sha256"],
                executor.comparison_key_sha256,
            )
            changed = {
                **payload,
                "iteration": 2,
                "commands": {**payload["commands"], "iteration_seed": 9},
                "network_contract": {"link_bps": 1},
            }
            with self.assertRaisesRegex(RuntimeError, "contract changed"):
                executor._record_run_manifest(changed)


if __name__ == "__main__":
    unittest.main()

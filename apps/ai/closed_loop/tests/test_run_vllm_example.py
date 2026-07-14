"""Tests for content-correct closed-loop workload derivation."""

from __future__ import annotations

import argparse
import unittest

import numpy as np

from apps.ai.closed_loop.routing_artifact import RoutingArtifact
from apps.ai.closed_loop.run_vllm_example import (
    derive_replay_workload,
    prompt_length_list,
    validate_replay_workload,
)


def make_artifact(*, include_token_ids: bool = True) -> RoutingArtifact:
    token_ids = [10, 11, 20, 21, 30, 40] if include_token_ids else None
    return RoutingArtifact.create(
        request_ids=["capture-0", "capture-1"],
        request_index=[0, 0, 0, 0, 1, 1],
        sequence_position=[0, 1, 2, 3, 0, 1],
        token_ids=token_ids,
        phases=["prefill", "prefill", "decode", "decode", "prefill", "decode"],
        source_gpu_rank=[0] * 6,
        logical_expert_ids=np.asarray([[[0, 1]]] * 6),
        moe_layer_ids=[1],
        expert_to_gpu_rank=[0, 1],
        gpu_rank_to_node=[0, 1],
        dispatch_payload_bytes=16,
        combine_payload_bytes=16,
        provenance={"source": "test"},
        metadata={
            "prompt_token_counts": [2, 1],
            "generated_token_counts": [3, 2],
        },
    )


class ReplayWorkloadTest(unittest.TestCase):
    def test_derives_exact_prompt_content_and_per_request_outputs(self) -> None:
        workload = derive_replay_workload(make_artifact())

        self.assertEqual(workload.prompt_token_ids, ((10, 11), (30,)))
        self.assertEqual(workload.prompt_lengths, (2, 1))
        self.assertEqual(workload.output_token_counts, (3, 2))

    def test_optional_shape_arguments_only_validate_artifact(self) -> None:
        workload = derive_replay_workload(make_artifact())
        args = argparse.Namespace(
            requests=2,
            prompt_tokens=None,
            prompt_lengths=(2, 1),
            output_tokens=None,
        )

        validate_replay_workload(args, workload)

    def test_rejects_uniform_output_gate_for_nonuniform_capture(self) -> None:
        workload = derive_replay_workload(make_artifact())
        args = argparse.Namespace(
            requests=None,
            prompt_tokens=None,
            prompt_lengths=None,
            output_tokens=3,
        )

        with self.assertRaisesRegex(ValueError, "does not match captured"):
            validate_replay_workload(args, workload)

    def test_requires_token_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "has no token_ids"):
            derive_replay_workload(make_artifact(include_token_ids=False))

    def test_rejects_nonpositive_context_length(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError):
            prompt_length_list("8,0,16")


if __name__ == "__main__":
    unittest.main()

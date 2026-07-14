"""Tests for exact vLLM routed-expert capture conversion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apps.ai.closed_loop.capture_vllm_routing import (
    CaptureError,
    _normalize_expert_placement,
    build_parser,
    collect_routes,
    linear_no_eplb_placement,
    resolve_moe_layer_ids,
    validate_selected_routes,
)
from apps.ai.closed_loop.routing_artifact import RoutingArtifact


class CaptureVllmRoutingTest(unittest.TestCase):
    def test_requires_explicit_deepep_backend(self) -> None:
        action = next(
            action
            for action in build_parser()._actions
            if action.dest == "all2all_backend"
        )

        self.assertTrue(action.required)
        self.assertEqual(
            tuple(action.choices),
            ("deepep_high_throughput", "deepep_low_latency", "deepep_v2"),
        )

    def test_resolves_deepseek_sparse_layers(self) -> None:
        config = SimpleNamespace(
            num_hidden_layers=6,
            n_routed_experts=16,
            first_k_dense_replace=2,
            moe_layer_freq=1,
        )

        layer_ids, source = resolve_moe_layer_ids(config, None)

        self.assertEqual(layer_ids, [2, 3, 4, 5])
        self.assertEqual(source, "config.first_k_dense_replace")

    def test_requires_explicit_ids_for_ambiguous_layout(self) -> None:
        config = SimpleNamespace(num_hidden_layers=4, num_experts=8)

        with self.assertRaisesRegex(CaptureError, "cannot derive"):
            resolve_moe_layer_ids(config, None)

        layer_ids, source = resolve_moe_layer_ids(config, "1,3")
        self.assertEqual(layer_ids, [1, 3])
        self.assertEqual(source, "explicit")

    def test_rejects_dense_model(self) -> None:
        config = SimpleNamespace(num_hidden_layers=4)

        with self.assertRaisesRegex(CaptureError, "dense model"):
            resolve_moe_layer_ids(config, None)

    def test_linear_placement_matches_contiguous_remainder_policy(self) -> None:
        placement = linear_no_eplb_placement(10, [4, 7, 9])

        np.testing.assert_array_equal(
            placement,
            np.asarray([4, 4, 4, 4, 7, 7, 7, 9, 9, 9]),
        )

    def test_expands_static_placement_across_moe_layers(self) -> None:
        placement = _normalize_expert_placement(
            [0, 0, 1, 1], moe_layer_ids=[1, 3], num_experts=4
        )

        np.testing.assert_array_equal(
            placement,
            np.asarray([[0, 0, 1, 1], [0, 0, 1, 1]]),
        )

    def test_collects_prompt_and_decode_token_rows(self) -> None:
        routed = np.arange(5 * 4 * 2).reshape(5, 4, 2) % 8
        completion = SimpleNamespace(
            token_ids=[20, 21, 22],
            routed_experts=routed,
        )
        output = SimpleNamespace(
            request_id="request-a",
            prompt_token_ids=[10, 11, 12],
            outputs=[completion],
        )

        captured = collect_routes([output], source_gpu_rank=3)

        self.assertEqual(captured.request_ids, ["request-a"])
        np.testing.assert_array_equal(captured.request_index, [0] * 5)
        np.testing.assert_array_equal(captured.token_ids, [10, 11, 12, 20, 21])
        self.assertEqual(
            captured.phases,
            ["prefill", "prefill", "prefill", "decode", "decode"],
        )
        np.testing.assert_array_equal(captured.source_gpu_rank, [3] * 5)
        np.testing.assert_array_equal(captured.logical_expert_ids, routed)

    def test_fails_when_vllm_returns_no_routes(self) -> None:
        completion = SimpleNamespace(token_ids=[20], routed_experts=None)
        output = SimpleNamespace(
            request_id="dense-request",
            prompt_token_ids=[10],
            outputs=[completion],
        )

        with self.assertRaisesRegex(CaptureError, "returned no routed_experts"):
            collect_routes([output], source_gpu_rank=0)

    def test_rejects_duplicate_top_k_experts_in_selected_layer(self) -> None:
        selected = np.asarray([[[2, 2], [1, 3]]])

        with self.assertRaisesRegex(CaptureError, "duplicate expert 2.*hidden layer 4"):
            validate_selected_routes(selected, num_experts=4, moe_layer_ids=[4, 7])

    def test_capture_rows_round_trip_through_artifact(self) -> None:
        routed = np.arange(5 * 4 * 2).reshape(5, 4, 2) % 8
        completion = SimpleNamespace(
            token_ids=[20, 21, 22],
            routed_experts=routed,
        )
        output = SimpleNamespace(
            request_id="request-a",
            prompt_token_ids=[10, 11, 12],
            outputs=[completion],
        )
        captured = collect_routes([output], source_gpu_rank=0)
        selected = captured.logical_expert_ids[:, [1, 3], :]
        placement = np.asarray([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1]])
        artifact = RoutingArtifact.create(
            request_ids=captured.request_ids,
            request_index=captured.request_index,
            sequence_position=captured.sequence_position,
            token_ids=captured.token_ids,
            phases=captured.phases,
            source_gpu_rank=captured.source_gpu_rank,
            logical_expert_ids=selected,
            moe_layer_ids=[1, 3],
            expert_to_gpu_rank=placement,
            gpu_rank_to_node=[0, 1],
            dispatch_payload_bytes=16,
            combine_payload_bytes=32,
            provenance={"source": "test"},
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "routes.npz"
            artifact.save(path)
            loaded = RoutingArtifact.load(path)

        self.assertEqual(loaded.request_ids, ("request-a",))
        self.assertEqual(
            loaded.phases,
            ("prefill", "prefill", "prefill", "decode", "decode"),
        )
        np.testing.assert_array_equal(loaded.token_ids, [10, 11, 12, 20, 21])
        np.testing.assert_array_equal(loaded.logical_expert_ids, selected)


if __name__ == "__main__":
    unittest.main()

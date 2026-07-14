"""Tests for exact vLLM routed-token handoff artifacts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from apps.ai.closed_loop.routing_artifact import (
    RoutingArtifact,
    RoutingArtifactError,
)


def make_artifact() -> RoutingArtifact:
    """Build a small artifact with unsorted rows and per-layer placement."""

    return RoutingArtifact.create(
        request_ids=["request-0", "request-1"],
        request_index=[0, 1, 0, 0],
        sequence_position=[0, 2, 2, 1],
        source_gpu_rank=[0, 2, 0, 0],
        token_ids=[10, 22, 12, 11],
        phases=["prefill", "decode", "prefill", "prefill"],
        logical_expert_ids=np.array(
            [
                [[0, 1], [2, 3]],
                [[1, 2], [0, 3]],
                [[2, 3], [0, 1]],
                [[0, 3], [1, 2]],
            ],
            dtype=np.int32,
        ),
        moe_layer_ids=[3, 7],
        expert_to_gpu_rank=[[1, 1, 2, 3], [3, 2, 1, 1]],
        gpu_rank_to_node=[0, 1, 1, 0],
        dispatch_payload_bytes=128,
        combine_payload_bytes=256,
        provenance={"source": "vllm", "revision": "abc123"},
        metadata={"model": "test-moe"},
    )


class RoutingArtifactRoundTripTest(unittest.TestCase):
    def test_rejects_duplicate_topk_experts(self) -> None:
        with self.assertRaisesRegex(RoutingArtifactError, "top-k choices"):
            RoutingArtifact.create(
                request_ids=["request"],
                request_index=[0],
                sequence_position=[0],
                source_gpu_rank=[0],
                logical_expert_ids=[[[1, 1]]],
                moe_layer_ids=[3],
                expert_to_gpu_rank=[0, 1],
                gpu_rank_to_node=[0, 1],
                dispatch_payload_bytes=16,
                combine_payload_bytes=16,
                provenance={"source": "unit-test"},
            )

    def test_round_trip_preserves_content_hash_and_metadata(self) -> None:
        artifact = make_artifact()
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "routing.npz"
            artifact.save(path)
            loaded = RoutingArtifact.load(path)

        self.assertEqual(loaded.sha256, artifact.sha256)
        self.assertEqual(loaded.request_ids, ("request-0", "request-1"))
        self.assertEqual(loaded.provenance, {"source": "vllm", "revision": "abc123"})
        self.assertEqual(loaded.metadata["user"], {"model": "test-moe"})
        self.assertEqual(loaded.phases, ("prefill", "decode", "prefill", "prefill"))
        np.testing.assert_array_equal(loaded.token_ids, [10, 22, 12, 11])
        self.assertFalse(loaded.logical_expert_ids.flags.writeable)

    def test_load_rejects_content_changed_without_new_hash(self) -> None:
        artifact = make_artifact()
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            original = artifact.save(directory / "original.npz")
            changed = directory / "changed.npz"
            with np.load(original, allow_pickle=False) as archive:
                content = {name: np.array(archive[name]) for name in archive.files}
            content["token_ids"][0] = 99
            with changed.open("wb") as output:
                np.savez_compressed(output, **content)

            with self.assertRaisesRegex(
                RoutingArtifactError, "SHA-256 verification failed"
            ):
                RoutingArtifact.load(changed)

    def test_load_rejects_pickle_arrays_and_unknown_fields(self) -> None:
        artifact = make_artifact()
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = artifact.save(Path(temporary_directory) / "routing.npz")
            with np.load(path, allow_pickle=False) as archive:
                content = {name: np.array(archive[name]) for name in archive.files}
            content["unexpected"] = np.array([1], dtype=np.int32)
            invalid_path = Path(temporary_directory) / "invalid.npz"
            with invalid_path.open("wb") as output:
                np.savez_compressed(output, **content)

            with self.assertRaisesRegex(RoutingArtifactError, "unknown arrays"):
                RoutingArtifact.load(invalid_path)


class RoutingArtifactSelectionTest(unittest.TestCase):
    def test_uses_stable_request_index_across_vllm_generated_ids(self) -> None:
        artifact = make_artifact()
        batch = artifact.select_step(
            {
                "total_num_scheduled_tokens": 2,
                "requests": [
                    {
                        "request_id": "0-fresh-replay-suffix",
                        "request_index": 0,
                        "phase": "prefill",
                        "num_computed_tokens_before": 0,
                        "num_scheduled_tokens": 2,
                    }
                ],
            }
        )

        np.testing.assert_array_equal(batch.sequence_position, [0, 1])
        np.testing.assert_array_equal(batch.token_ids, [10, 11])

    def test_selects_exact_positions_in_manifest_order_without_inflation(self) -> None:
        artifact = make_artifact()
        manifest = {
            "total_num_scheduled_tokens": 3,
            "requests": [
                {
                    "request_id": "request-1",
                    "phase": "decode",
                    "num_computed_tokens_before": 2,
                    "num_scheduled_tokens": 1,
                },
                {
                    "request_id": "request-0",
                    "phase": "prefill",
                    "num_computed_tokens_before": 1,
                    "num_scheduled_tokens": 2,
                },
            ],
        }

        batch = artifact.select_step(manifest)

        self.assertEqual(batch.token_count, 3)
        np.testing.assert_array_equal(batch.row_indices, [1, 3, 2])
        np.testing.assert_array_equal(batch.sequence_position, [2, 1, 2])
        np.testing.assert_array_equal(batch.token_ids, [22, 11, 12])
        self.assertEqual(batch.phases, ("decode", "prefill", "prefill"))

    def test_rejects_missing_token_instead_of_synthesizing_one(self) -> None:
        artifact = make_artifact()
        manifest = {
            "total_num_scheduled_tokens": 2,
            "requests": [
                {
                    "request_id": "request-1",
                    "phase": "decode",
                    "num_computed_tokens_before": 2,
                    "num_scheduled_tokens": 2,
                }
            ],
        }

        with self.assertRaisesRegex(RoutingArtifactError, "sequence position 3"):
            artifact.select_step(manifest)

    def test_rejects_declared_total_that_differs_from_request_counts(self) -> None:
        artifact = make_artifact()
        manifest = {
            "total_num_scheduled_tokens": 4,
            "requests": [
                {
                    "request_id": "request-0",
                    "phase": "prefill",
                    "num_computed_tokens_before": 0,
                    "num_scheduled_tokens": 3,
                }
            ],
        }

        with self.assertRaisesRegex(RoutingArtifactError, "does not equal the sum"):
            artifact.select_step(manifest)


class RoutingArtifactFlowTest(unittest.TestCase):
    def test_deduplicates_by_destination_rank_and_omits_local_node(self) -> None:
        artifact = RoutingArtifact.create(
            request_ids=["request"],
            request_index=[0],
            sequence_position=[0],
            source_gpu_rank=[0],
            logical_expert_ids=[[[0, 1, 2, 3]]],
            moe_layer_ids=[5],
            expert_to_gpu_rank=[1, 1, 2, 3],
            gpu_rank_to_node=[0, 1, 1, 0],
            dispatch_payload_bytes=100,
            combine_payload_bytes=200,
            provenance={"source": "unit-test"},
        )
        batch = artifact.select_step(
            {
                "total_num_scheduled_tokens": 1,
                "requests": [
                    {
                        "request_id": "request",
                        "num_computed_tokens_before": 0,
                        "num_scheduled_tokens": 1,
                    }
                ],
            }
        )

        flows = artifact.build_node_flows(batch)
        accounting = artifact.route_accounting(batch)

        self.assertEqual(
            accounting,
            {
                "total_expert_assignments": 4,
                "local_expert_assignments": 1,
                "remote_expert_assignments": 3,
                "total_destination_copies": 3,
                "local_destination_copies": 1,
                "remote_destination_copies": 2,
            },
        )

        self.assertEqual(
            [flow.to_dict() for flow in flows],
            [
                {
                    "layer_id": 5,
                    "phase": "dispatch",
                    "src_node": 0,
                    "dst_node": 1,
                    "src_gpu_rank": 0,
                    "dst_gpu_rank": 1,
                    "byte_count": 100,
                    "token_copies": 1,
                    "expert_assignments": 2,
                },
                {
                    "layer_id": 5,
                    "phase": "dispatch",
                    "src_node": 0,
                    "dst_node": 1,
                    "src_gpu_rank": 0,
                    "dst_gpu_rank": 2,
                    "byte_count": 100,
                    "token_copies": 1,
                    "expert_assignments": 1,
                },
                {
                    "layer_id": 5,
                    "phase": "combine",
                    "src_node": 1,
                    "dst_node": 0,
                    "src_gpu_rank": 1,
                    "dst_gpu_rank": 0,
                    "byte_count": 200,
                    "token_copies": 1,
                    "expert_assignments": 2,
                },
                {
                    "layer_id": 5,
                    "phase": "combine",
                    "src_node": 1,
                    "dst_node": 0,
                    "src_gpu_rank": 2,
                    "dst_gpu_rank": 0,
                    "byte_count": 200,
                    "token_copies": 1,
                    "expert_assignments": 1,
                },
            ],
        )

    def test_preserves_distinct_remote_gpu_destinations_on_same_node(self) -> None:
        artifact = RoutingArtifact.create(
            request_ids=["request"],
            request_index=[0],
            sequence_position=[0],
            source_gpu_rank=[0],
            logical_expert_ids=[[[0, 1]]],
            moe_layer_ids=[5],
            expert_to_gpu_rank=[1, 2],
            gpu_rank_to_node=[0, 1, 1],
            dispatch_payload_bytes=100,
            combine_payload_bytes=200,
            provenance={"source": "unit-test"},
        )
        batch = artifact.select_step(
            {
                "total_num_scheduled_tokens": 1,
                "requests": [
                    {
                        "request_id": "request",
                        "num_computed_tokens_before": 0,
                        "num_scheduled_tokens": 1,
                    }
                ],
            }
        )

        flows = artifact.build_node_flows(batch)

        self.assertEqual(
            [
                (
                    flow.phase,
                    flow.src_gpu_rank,
                    flow.dst_gpu_rank,
                    flow.src_node,
                    flow.dst_node,
                )
                for flow in flows
            ],
            [
                ("dispatch", 0, 1, 0, 1),
                ("dispatch", 0, 2, 0, 1),
                ("combine", 1, 0, 1, 0),
                ("combine", 2, 0, 1, 0),
            ],
        )

    def test_rejects_conflicting_payloads_for_deduplicated_rank(self) -> None:
        artifact = RoutingArtifact.create(
            request_ids=["request"],
            request_index=[0],
            sequence_position=[0],
            source_gpu_rank=[0],
            logical_expert_ids=[[[0, 1]]],
            moe_layer_ids=[5],
            expert_to_gpu_rank=[1, 1],
            gpu_rank_to_node=[0, 1],
            dispatch_payload_bytes=[[[100, 101]]],
            combine_payload_bytes=200,
            provenance={"source": "unit-test"},
        )
        batch = artifact.select_step(
            {
                "total_num_scheduled_tokens": 1,
                "requests": [
                    {
                        "request_id": "request",
                        "num_computed_tokens_before": 0,
                        "num_scheduled_tokens": 1,
                    }
                ],
            }
        )

        with self.assertRaisesRegex(RoutingArtifactError, "identical payload"):
            artifact.build_node_flows(batch)


class RoutingArtifactValidationTest(unittest.TestCase):
    def test_rejects_duplicate_token_identity(self) -> None:
        with self.assertRaisesRegex(RoutingArtifactError, "unique token rows"):
            RoutingArtifact.create(
                request_ids=["request"],
                request_index=[0, 0],
                sequence_position=[1, 1],
                source_gpu_rank=[0, 0],
                logical_expert_ids=[[[0]], [[0]]],
                moe_layer_ids=[1],
                expert_to_gpu_rank=[0],
                gpu_rank_to_node=[0],
                dispatch_payload_bytes=16,
                combine_payload_bytes=16,
                provenance={},
            )

    def test_metadata_copy_cannot_mutate_artifact(self) -> None:
        artifact = make_artifact()
        metadata = artifact.metadata
        metadata["provenance"]["revision"] = "changed"

        self.assertEqual(artifact.provenance["revision"], "abc123")
        self.assertRegex(artifact.sha256, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()

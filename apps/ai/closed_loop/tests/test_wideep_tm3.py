"""Unit tests for deterministic WideEP GOAL generation."""

from __future__ import annotations

import unittest

from apps.ai.closed_loop.wideep_tm3 import (
    build_goal,
    build_wideep_flows,
    tokens_per_rank_from_manifest,
)


class WideEpGoalTest(unittest.TestCase):
    def test_generates_balanced_dispatch_and_combine(self) -> None:
        flows = build_wideep_flows(
            servers=4,
            gpus_per_server=2,
            layers=2,
            tokens_per_rank=1,
            hidden_size=16,
            top_k=2,
            target_nodes_per_token=1.0,
            seed=7,
        )

        dispatch = [flow for flow in flows if flow.phase == "dispatch"]
        combine = [flow for flow in flows if flow.phase == "combine"]
        self.assertTrue(dispatch)
        self.assertEqual(len(dispatch), len(combine))
        self.assertEqual(
            sum(flow.byte_count for flow in combine),
            2 * sum(flow.byte_count for flow in dispatch),
        )
        goal = build_goal(8, 2, flows)
        self.assertTrue(goal.startswith("num_ranks 8\n"))
        self.assertIn("send ", goal)
        self.assertIn("recv ", goal)

    def test_scheduler_tokens_have_fleet_floor(self) -> None:
        manifest = {"total_num_scheduled_tokens": 17}
        self.assertEqual(tokens_per_rank_from_manifest(manifest, 512, 1), 1)
        self.assertEqual(tokens_per_rank_from_manifest(manifest, 8, 1), 3)


if __name__ == "__main__":
    unittest.main()

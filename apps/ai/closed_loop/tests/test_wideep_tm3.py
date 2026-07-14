"""Unit tests for deterministic WideEP GOAL generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from apps.ai.closed_loop.wideep_tm3 import (
    build_goal,
    build_htsim_command,
    build_wideep_flows,
    parse_backend_counters,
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

    def test_rnic_command_normalizes_packet_and_buffer_sizes(self) -> None:
        args = SimpleNamespace(
            backend="rnic-cn",
            htsim_bin=Path("htsim_rnic"),
            topology=Path("wideep.topo"),
            linkspeed_bps=400_000_000_000,
            max_wire_packet_bytes=4096,
            data_header_bytes=64,
            shared_buffer_bytes=33_554_432,
            state_trace=False,
        )
        command = build_htsim_command(
            args,
            ranks=512,
            seed=7,
            binary_goal_path=Path("workload.bin"),
            completion_path=Path("completion.csv"),
            state_path=Path("state.csv"),
        )

        expected = [
            "htsim_rnic",
            "-goal",
            "workload.bin",
            "-completion_csv",
            "completion.csv",
            "-goal_rank_mapping",
            "gpu-rank",
            "-nodes",
            "512",
            "-linkspeed_bps",
            "400000000000",
            "-rnic_profile",
            "rnic-cn",
            "-rnic_max_wire_bytes",
            "4096",
            "-rnic_data_header_bytes",
            "64",
            "-topo",
            "wideep.topo",
            "-rnic_cn_prbs_seed",
            "7",
            "-rnic_cn_ns_tm3_buffer_bytes",
            "33554432",
        ]
        self.assertEqual(command, expected)

        args.state_trace = True
        traced_command = build_htsim_command(
            args,
            ranks=512,
            seed=7,
            binary_goal_path=Path("workload.bin"),
            completion_path=Path("completion.csv"),
            state_path=Path("state.csv"),
        )
        self.assertEqual(
            traced_command,
            [*expected, "-rnic_cn_state_trace_csv", "state.csv"],
        )

    def test_dcqcn_command_uses_backend_specific_flags(self) -> None:
        args = SimpleNamespace(
            backend="dcqcn",
            htsim_bin=Path("htsim_dcqcn_atlahs"),
            topology=Path("wideep.topo"),
            linkspeed_bps=400_000_000_000,
            max_wire_packet_bytes=4096,
            data_header_bytes=64,
            shared_buffer_bytes=33_554_432,
            state_trace=True,
        )
        command = build_htsim_command(
            args,
            ranks=512,
            seed=7,
            binary_goal_path=Path("workload.bin"),
            completion_path=Path("completion.csv"),
            state_path=Path("state.csv"),
        )

        self.assertEqual(
            command,
            [
                "htsim_dcqcn_atlahs",
                "-goal",
                "workload.bin",
                "-topology",
                "wideep.topo",
                "-completion_csv",
                "completion.csv",
                "-goal_rank_mapping",
                "gpu-rank",
                "-seed",
                "7",
                "-link_bps",
                "400000000000",
                "-max_wire_packet_bytes",
                "4096",
                "-data_header_bytes",
                "64",
                "-shared_buffer_bytes",
                "33554432",
                "-state_trace_csv",
                "state.csv",
            ],
        )

    def test_extracts_rnic_recovery_counters(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            log_path = Path(temporary_dir) / "htsim.log"
            log_path.write_text(
                "rnic_cn_late_data_packets=2 rnic_cn_selective_retransmissions=3\n",
                encoding="utf-8",
            )
            counters = parse_backend_counters(log_path, "rnic-cn")

        self.assertEqual(counters["rnic_cn_late_data_packets"], 2)
        self.assertEqual(counters["rnic_cn_selective_retransmissions"], 3)


if __name__ == "__main__":
    unittest.main()

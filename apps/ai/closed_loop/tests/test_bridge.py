"""Unit tests for the scheduler-to-simulator command contract."""

from __future__ import annotations

import csv
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from apps.ai.closed_loop.bridge import BlockingSimulatorBridge


class BlockingSimulatorBridgeTest(unittest.TestCase):
    def test_blocks_and_records_matching_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output_dir = Path(temporary_dir)
            fake = Path(__file__).with_name("fake_simulator.py")
            command = shlex.join([sys.executable, str(fake), "{manifest}", "{result}"])
            bridge = BlockingSimulatorBridge(command, output_dir, min_wall_time_s=0)

            result = bridge.run(
                {
                    "total_num_scheduled_tokens": 4,
                    "requests": [{"request_id": "0"}],
                }
            )

            self.assertEqual(result.iteration, 0)
            self.assertEqual(result.simulated_time_us, 12.5)
            self.assertTrue(
                (output_dir / "iteration-00000/scheduler-step.json").is_file()
            )
            with (output_dir / "iterations.csv").open(
                newline="", encoding="utf-8"
            ) as csv_file:
                records = list(csv.DictReader(csv_file))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["scheduled_tokens"], "4")

    def test_allows_exact_empty_fabric_step_without_inventing_latency(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output_dir = Path(temporary_dir)
            fake = Path(__file__).with_name("fake_empty_simulator.py")
            command = shlex.join([sys.executable, str(fake), "{manifest}", "{result}"])
            bridge = BlockingSimulatorBridge(command, output_dir, min_wall_time_s=60)

            result = bridge.run(
                {
                    "total_num_scheduled_tokens": 1,
                    "requests": [{"request_id": "0"}],
                }
            )

            self.assertEqual(result.simulated_time_us, 0.0)
            with (output_dir / "iterations.csv").open(
                newline="", encoding="utf-8"
            ) as csv_file:
                record = next(csv.DictReader(csv_file))
            self.assertEqual(record["no_fabric_work"], "True")
            self.assertEqual(record["slowdown_vs_simulated"], "")


if __name__ == "__main__":
    unittest.main()

"""Tests for virtual-time TTFT/TTOT plotting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apps.ai.closed_loop.plot_metrics import aggregate_metrics, render_svg


class PlotMetricsTest(unittest.TestCase):
    def test_aggregates_backend_without_losing_latency_scope(self) -> None:
        rows = [
            {
                "request_id": "a",
                "backend": "dcqcn",
                "ttft_s": 0.001,
                "ttot_s": 0.003,
                "latency_basis": "htsim_virtual_time",
                "latency_scope": "network-only-routing-replay",
                "comparison_eligible": True,
            },
            {
                "request_id": "b",
                "backend": "dcqcn",
                "ttft_s": 0.003,
                "ttot_s": 0.005,
                "latency_basis": "htsim_virtual_time",
                "latency_scope": "network-only-routing-replay",
                "comparison_eligible": True,
            },
        ]

        aggregate = aggregate_metrics(rows, "backend")

        self.assertEqual(len(aggregate), 1)
        self.assertEqual(aggregate[0]["request_id"], "dcqcn")
        self.assertEqual(aggregate[0]["request_count"], 2)
        self.assertAlmostEqual(aggregate[0]["ttft_s"], 0.002)
        self.assertAlmostEqual(aggregate[0]["ttot_s"], 0.004)
        self.assertEqual(aggregate[0]["latency_scope"], "network-only-routing-replay")
        self.assertTrue(aggregate[0]["comparison_eligible"])

    def test_plot_labels_virtual_basis_and_scope(self) -> None:
        rows = [
            {
                "request_id": "dcqcn",
                "ttft_s": 0.001,
                "ttot_s": 0.002,
                "latency_basis": "htsim_virtual_time",
                "latency_scope": "network-only-routing-replay",
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "latency.svg"
            render_svg(rows, output)
            svg = output.read_text(encoding="utf-8")

        self.assertIn("htsim_virtual_time", svg)
        self.assertIn("network-only-routing-replay", svg)
        self.assertIn("milliseconds", svg)
        self.assertIn("TTFT", svg)
        self.assertIn("TTOT", svg)

    def test_rejects_mixed_latency_scopes(self) -> None:
        rows = [
            {
                "backend": "mixed",
                "ttft_s": 1.0,
                "ttot_s": 2.0,
                "latency_basis": "htsim_virtual_time",
                "latency_scope": scope,
                "comparison_eligible": True,
            }
            for scope in ("network-only-routing-replay", "full-model")
        ]
        with self.assertRaisesRegex(ValueError, "latency_scope"):
            aggregate_metrics(rows, "backend")

    def test_backend_comparison_requires_explicit_exploratory_override(self) -> None:
        rows = [
            {
                "backend": backend,
                "ttft_s": 0.001,
                "ttot_s": 0.002,
                "latency_basis": "htsim_virtual_time",
                "latency_scope": "scheduled-active-network-service-only-what-if",
                "comparison_eligible": False,
                "comparison_key_sha256": "a" * 64,
            }
            for backend in ("dcqcn", "rnic-cn")
        ]
        with self.assertRaisesRegex(ValueError, "scientifically ineligible"):
            aggregate_metrics(rows, "backend")

        aggregate = aggregate_metrics(
            rows, "backend", allow_exploratory_comparison=True
        )
        self.assertEqual(len(aggregate), 2)
        self.assertTrue(
            all(
                row["comparison_status"] == "exploratory-non-comparable"
                for row in aggregate
            )
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "exploratory.svg"
            render_svg(aggregate, output)
            svg = output.read_text(encoding="utf-8")
        self.assertIn("EXPLORATORY—NOT ELIGIBLE", svg)

    def test_exploratory_override_rejects_mismatched_run_contracts(self) -> None:
        rows = [
            {
                "backend": backend,
                "ttft_s": 0.001,
                "ttot_s": 0.002,
                "latency_basis": "htsim_virtual_time",
                "latency_scope": "scheduled-active-network-service-only-what-if",
                "comparison_eligible": False,
                "comparison_key_sha256": key * 64,
            }
            for backend, key in (("dcqcn", "a"), ("rnic-cn", "b"))
        ]

        with self.assertRaisesRegex(ValueError, "comparison_key_sha256"):
            aggregate_metrics(rows, "backend", allow_exploratory_comparison=True)


if __name__ == "__main__":
    unittest.main()

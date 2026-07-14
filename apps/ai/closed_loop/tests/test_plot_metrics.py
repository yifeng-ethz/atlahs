"""Unit tests for closed-loop latency plotting inputs."""

from __future__ import annotations

import unittest

from apps.ai.closed_loop.plot_metrics import aggregate_metrics


class PlotMetricsTest(unittest.TestCase):
    def test_aggregates_requests_by_backend(self) -> None:
        rows = [
            {"backend": "DCQCN", "ttft_s": 2.0, "ttot_s": 6.0},
            {"backend": "DCQCN", "ttft_s": 4.0, "ttot_s": 8.0},
            {"backend": "RNIC-CN", "ttft_s": 12.0, "ttot_s": 20.0},
        ]

        self.assertEqual(
            aggregate_metrics(rows, "backend"),
            [
                {
                    "request_id": "DCQCN",
                    "request_count": 2,
                    "ttft_s": 3.0,
                    "ttot_s": 7.0,
                },
                {
                    "request_id": "RNIC-CN",
                    "request_count": 1,
                    "ttft_s": 12.0,
                    "ttot_s": 20.0,
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()

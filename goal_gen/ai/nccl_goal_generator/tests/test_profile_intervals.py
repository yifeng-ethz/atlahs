import sqlite3
import sys
import unittest
from pathlib import Path


GENERATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATOR_ROOT))

from generator_modules.profile_intervals import (  # noqa: E402
    apply_cuda_profiler_intervals,
    get_cuda_profiler_intervals,
)


def serialized_id(pid: int, tid: int = 1) -> int:
    return (pid * 0x1000000) + tid


class CudaProfilerIntervalsTest(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.cursor = self.connection.cursor()
        self.cursor.execute(
            "CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
        )

    def tearDown(self):
        self.connection.close()

    def create_runtime_table(self, process_column: str = "globalTid"):
        self.cursor.execute(
            f"""
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                start INTEGER NOT NULL,
                end INTEGER NOT NULL,
                {process_column} INTEGER NOT NULL,
                nameId INTEGER NOT NULL
            )
            """
        )

    def insert_string(self, string_id: int, value: str):
        self.cursor.execute(
            "INSERT INTO StringIds (id, value) VALUES (?, ?)",
            (string_id, value),
        )

    def insert_runtime_event(
        self,
        start: int,
        end: int,
        process_id: int,
        name_id: int,
    ):
        self.cursor.execute(
            """
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME
                (start, end, globalTid, nameId)
            VALUES (?, ?, ?, ?)
            """,
            (start, end, process_id, name_id),
        )

    def test_missing_runtime_table_returns_no_intervals(self):
        self.assertEqual(get_cuda_profiler_intervals(self.cursor), {})

    def test_extracts_versioned_runtime_api_interval(self):
        self.create_runtime_table()
        self.insert_string(1, "cudaProfilerStart_v11000")
        self.insert_string(2, "cudaProfilerStop_v11000")
        self.insert_string(3, "cudaLaunchKernel_v7000")
        pid = 123
        self.insert_runtime_event(50, 60, serialized_id(pid), 3)
        self.insert_runtime_event(100, 110, serialized_id(pid), 1)
        self.insert_runtime_event(500, 510, serialized_id(pid), 2)

        self.assertEqual(
            get_cuda_profiler_intervals(self.cursor),
            {"123": {"start_raw": 100, "end_raw": 510}},
        )

    def test_supports_global_pid_schema(self):
        self.create_runtime_table("globalPid")
        self.insert_string(1, "cuProfilerStart")
        self.insert_string(2, "cuProfilerStop")
        pid = 456
        self.cursor.execute(
            """
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME
                (start, end, globalPid, nameId)
            VALUES (?, ?, ?, ?), (?, ?, ?, ?)
            """,
            (
                200,
                210,
                serialized_id(pid, 0),
                1,
                600,
                610,
                serialized_id(pid, 0),
                2,
            ),
        )

        self.assertEqual(
            get_cuda_profiler_intervals(self.cursor),
            {"456": {"start_raw": 200, "end_raw": 610}},
        )

    def test_ignores_incomplete_interval(self):
        self.create_runtime_table()
        self.insert_string(1, "cudaProfilerStart")
        self.insert_runtime_event(100, 110, serialized_id(123), 1)

        self.assertEqual(get_cuda_profiler_intervals(self.cursor), {})

    def test_applies_slack_without_overwriting_nvtx_boundary(self):
        self.create_runtime_table()
        self.insert_string(1, "cudaProfilerStart")
        self.insert_string(2, "cudaProfilerStop")
        pid = 123
        self.insert_runtime_event(100, 110, serialized_id(pid), 1)
        self.insert_runtime_event(500, 510, serialized_id(pid), 2)
        profile_intervals = {
            7: {
                "start_raw": 90,
                "start": 80,
            }
        }

        updated = apply_cuda_profiler_intervals(
            self.cursor,
            profile_intervals,
            {str(pid): 7},
            start_slack_ns=10,
            end_slack_ns=20,
        )

        self.assertEqual(updated, 1)
        self.assertEqual(
            profile_intervals[7],
            {
                "start_raw": 90,
                "start": 80,
                "end_raw": 510,
                "end": 530,
            },
        )


if __name__ == "__main__":
    unittest.main()

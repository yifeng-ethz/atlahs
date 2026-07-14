import json
import sys
import tempfile
import unittest
from pathlib import Path


GENERATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATOR_ROOT))

from generator_modules.rank_mapping import load_rank_mapping  # noqa: E402


def worker_mapping(global_rank: int, pid: int) -> dict:
    return {
        "schema_version": 1,
        "profile_session": "test-session",
        "hostname": "node0",
        "pid": pid,
        "global_rank": global_rank,
        "local_rank": global_rank,
        "node_rank": 0,
        "dp_rank": 0,
        "pp_rank": 0,
        "tp_rank": global_rank,
        "dcp_rank": None,
        "ep_rank": None,
        "device": {
            "local_index": global_rank,
            "cuda_visible_devices": None,
        },
    }


class RankMappingTest(unittest.TestCase):
    def write_mapping(self, directory: Path, mapping: dict):
        path = directory / (
            f"rank_{mapping['global_rank']}_pid_{mapping['pid']}.json"
        )
        path.write_text(json.dumps(mapping))

    def test_loads_workers_in_global_rank_order(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            trace_dir = Path(temporary_dir)
            mapping_dir = trace_dir / "rank-map"
            mapping_dir.mkdir()
            self.write_mapping(mapping_dir, worker_mapping(1, 201))
            self.write_mapping(mapping_dir, worker_mapping(0, 200))

            mapping = load_rank_mapping(str(trace_dir))

        self.assertEqual(mapping["schema_version"], 1)
        self.assertEqual(
            [worker["global_rank"] for worker in mapping["workers"]],
            [0, 1],
        )

    def test_rejects_unknown_schema_version(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            trace_dir = Path(temporary_dir)
            mapping_dir = trace_dir / "rank-map"
            mapping_dir.mkdir()
            mapping = worker_mapping(0, 200)
            mapping["schema_version"] = 2
            self.write_mapping(mapping_dir, mapping)

            with self.assertRaisesRegex(ValueError, "Unsupported rank mapping"):
                load_rank_mapping(str(trace_dir))


if __name__ == "__main__":
    unittest.main()

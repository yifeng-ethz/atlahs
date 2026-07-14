import json
from pathlib import Path
from typing import Any, Dict, List


RANK_MAPPING_SCHEMA_VERSION = 1
_REQUIRED_FIELDS = {
    "schema_version",
    "profile_session",
    "hostname",
    "pid",
    "global_rank",
    "local_rank",
    "node_rank",
    "dp_rank",
    "pp_rank",
    "tp_rank",
    "dcp_rank",
    "ep_rank",
    "device",
}


def _load_worker_mapping(path: Path) -> Dict[str, Any]:
    with path.open() as mapping_file:
        mapping = json.load(mapping_file)
    if not isinstance(mapping, dict):
        raise ValueError(f"Rank mapping must be a JSON object: {path}")
    if mapping.get("schema_version") != RANK_MAPPING_SCHEMA_VERSION:
        raise ValueError(f"Unsupported rank mapping schema in {path}")

    missing_fields = _REQUIRED_FIELDS.difference(mapping)
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise ValueError(f"Rank mapping {path} is missing: {missing}")
    return mapping


def load_rank_mapping(trace_dir: str) -> Dict[str, Any]:
    """Load and deterministically order per-worker rank mapping sidecars."""
    mapping_dir = Path(trace_dir) / "rank-map"
    workers: List[Dict[str, Any]] = []
    if mapping_dir.is_dir():
        for path in mapping_dir.glob("rank_*_pid_*.json"):
            workers.append(_load_worker_mapping(path))

    workers.sort(key=lambda worker: (worker["global_rank"], worker["pid"]))
    return {
        "schema_version": RANK_MAPPING_SCHEMA_VERSION,
        "workers": workers,
    }

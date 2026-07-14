"""Bridge-contract simulator for an exact no-fabric-work scheduler step."""

from __future__ import annotations

import json
import sys
from pathlib import Path


manifest_path = Path(sys.argv[1])
result_path = Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
result_path.write_text(
    json.dumps(
        {
            "schema": "atlahs-closed-loop-result-v1",
            "status": "completed",
            "iteration": manifest["iteration"],
            "simulated_time_us": 0.0,
            "flow_count": 0,
            "no_fabric_work": True,
            "completion_validation": {"status": "not-run-no-fabric-work"},
        }
    )
    + "\n",
    encoding="utf-8",
)

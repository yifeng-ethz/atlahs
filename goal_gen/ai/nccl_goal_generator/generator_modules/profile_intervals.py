from collections import defaultdict
from typing import Dict, List, Mapping, MutableMapping, Set, Tuple


_SERIALIZED_ID_BASE = 0x1000000
_RUNTIME_TABLE = "CUPTI_ACTIVITY_KIND_RUNTIME"


def _table_columns(cursor, table_name: str) -> Set[str]:
    cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ? LIMIT 1",
        (table_name,),
    )
    if cursor.fetchone() is None:
        return set()

    escaped_table_name = table_name.replace('"', '""')
    cursor.execute(f'PRAGMA table_info("{escaped_table_name}")')
    return {row[1] for row in cursor.fetchall()}


def _serialized_id_to_pid(global_id: int) -> str:
    pid = (int(global_id) // _SERIALIZED_ID_BASE) % _SERIALIZED_ID_BASE
    return str(pid)


def _profiler_event_kind(name: str) -> str:
    if name.startswith(("cudaProfilerStart", "cuProfilerStart")):
        return "start"
    if name.startswith(("cudaProfilerStop", "cuProfilerStop")):
        return "stop"
    return ""


def get_cuda_profiler_intervals(cursor) -> Dict[str, Dict[str, int]]:
    """Return the first complete CUDA profiler interval for each process."""
    runtime_columns = _table_columns(cursor, _RUNTIME_TABLE)
    string_columns = _table_columns(cursor, "StringIds")
    if not {"start", "end", "nameId"}.issubset(runtime_columns):
        return {}
    if not {"id", "value"}.issubset(string_columns):
        return {}

    if "globalTid" in runtime_columns:
        process_column = "globalTid"
    elif "globalPid" in runtime_columns:
        process_column = "globalPid"
    else:
        return {}

    cursor.execute(
        f"""
        SELECT runtime.start, runtime.end, runtime.{process_column}, strings.value
        FROM {_RUNTIME_TABLE} AS runtime
        JOIN StringIds AS strings ON strings.id = runtime.nameId
        WHERE strings.value LIKE 'cudaProfilerStart%'
           OR strings.value LIKE 'cudaProfilerStop%'
           OR strings.value LIKE 'cuProfilerStart%'
           OR strings.value LIKE 'cuProfilerStop%'
        ORDER BY runtime.start
        """
    )

    events_by_pid: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    for start, end, global_id, name in cursor.fetchall():
        kind = _profiler_event_kind(name)
        if not kind or global_id is None:
            continue
        pid = _serialized_id_to_pid(global_id)
        events_by_pid[pid].append((int(start), int(end), kind))

    intervals = {}
    for pid, events in events_by_pid.items():
        pending_start = None
        for start, end, kind in events:
            if kind == "start" and pending_start is None:
                pending_start = start
            elif kind == "stop" and pending_start is not None:
                intervals[pid] = {
                    "start_raw": pending_start,
                    "end_raw": end,
                }
                break

    return intervals


def apply_cuda_profiler_intervals(
    cursor,
    profile_intervals: MutableMapping[int, Dict[str, int]],
    pid_to_gpu_id: Mapping[str, int],
    start_slack_ns: int = 0,
    end_slack_ns: int = 0,
) -> int:
    """Fill missing profile boundaries without replacing legacy NVTX values."""
    updated_gpu_ids = set()
    for pid, runtime_interval in get_cuda_profiler_intervals(cursor).items():
        gpu_id = pid_to_gpu_id.get(pid)
        if gpu_id is None:
            continue

        interval = profile_intervals.setdefault(gpu_id, {})
        if "start" not in interval:
            start_raw = runtime_interval["start_raw"]
            interval.setdefault("start_raw", start_raw)
            interval["start"] = start_raw - start_slack_ns
            updated_gpu_ids.add(gpu_id)
        if "end" not in interval:
            end_raw = runtime_interval["end_raw"]
            interval.setdefault("end_raw", end_raw)
            interval["end"] = end_raw + end_slack_ns
            updated_gpu_ids.add(gpu_id)

    return len(updated_gpu_ids)

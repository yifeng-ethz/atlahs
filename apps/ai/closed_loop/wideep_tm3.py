"""Replay captured vLLM MoE logical routes on HTSim DCQCN or RNIC-CN.

One invocation selects precisely the token rows named by a vLLM scheduler
step, maps their captured expert choices to physical nodes, constructs a GOAL
DAG, and blocks until HTSim completes.  This module never synthesizes routes
from a token count: a contextual model forward and explicit placement are
required to create the routing artifact.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .routing_artifact import (
    NodeFlow,
    RoutingArtifact,
    RoutingArtifactError,
    RoutingBatch,
)


DEFAULT_NODES = 64
DEFAULT_GPUS_PER_NODE = 8
LINK_BPS = 400_000_000_000
MAX_WIRE_PACKET_BYTES = 4160
DATA_HEADER_BYTES = 64
SHARED_BUFFER_BYTES = 64 << 20
DCQCN_EGRESS_BUFFER_BYTES = 4 << 20
DCQCN_ECN_KMIN_BYTES = 65_536
DCQCN_ECN_KMAX_BYTES = 655_360
DCQCN_ECN_PMAX_PPM = 250_000
DCQCN_PFC_LOW_BYTES = 520_000
DCQCN_PFC_HIGH_BYTES = 720_000
DCQCN_MIN_RATE_BPS = 100_000_000
DCQCN_SILENT_RTO_US = 50_000
RNIC_CONTROL_DEADLINE_PS = 10_000_000
RNIC_MARGIN_PPM = 900_000
RNIC_CONTROL_WIRE_BYTES = 64
RNIC_RING_WINDOW_PS = 4_096_000
RNIC_RING_TICK_PS = 16_000
RNIC_RING_CAPACITY_BYTES = 1 << 20
RNIC_MAX_RETRANSMISSIONS = 8
DEEPEP_ALL2ALL_BACKENDS = {
    "deepep_high_throughput",
    "deepep_low_latency",
    "deepep_v2",
}


@dataclass(frozen=True)
class Flow:
    """One directed GPU-pair expert dispatch or combine aggregate."""

    tag: int
    connection_id: str
    layer: int
    phase: str
    src: int
    dst: int
    src_gpu_rank: int
    dst_gpu_rank: int
    byte_count: int
    token_copies: int
    expert_assignments: int


class GoalBuilder:
    """Construct a GOAL DAG while preserving per-node dependencies."""

    def __init__(self, ranks: int) -> None:
        self.ranks = ranks
        self.ops: dict[int, list[tuple[str, str]]] = {rank: [] for rank in range(ranks)}
        self.deps: dict[int, list[tuple[str, str]]] = {
            rank: [] for rank in range(ranks)
        }
        self.next_id = [1] * ranks

    def add(self, rank: int, operation: str, requires: Iterable[str] = ()) -> str:
        label = f"l{self.next_id[rank]}"
        self.next_id[rank] += 1
        self.ops[rank].append((label, operation))
        self.deps[rank].extend((label, dependency) for dependency in requires)
        return label

    def render(self) -> str:
        lines = [f"num_ranks {self.ranks}", ""]
        for rank in range(self.ranks):
            lines.append(f"rank {rank} {{")
            lines.extend(f"{label}: {operation}" for label, operation in self.ops[rank])
            lines.extend(
                f"{label} requires {dependency}"
                for label, dependency in self.deps[rank]
            )
            lines.extend(("}", ""))
        return "\n".join(lines)


def tag_node_flows(node_flows: Iterable[NodeFlow]) -> list[Flow]:
    """Assign GOAL tags while retaining a stable directed GPU queue pair."""

    return [
        Flow(
            tag=tag,
            connection_id=(
                f"gpu-{flow.src_gpu_rank:03d}-to-gpu-{flow.dst_gpu_rank:03d}"
                if flow.src_gpu_rank >= 0 and flow.dst_gpu_rank >= 0
                else f"node-{flow.src_node:03d}-to-node-{flow.dst_node:03d}"
            ),
            layer=flow.layer_id,
            phase=flow.phase,
            src=flow.src_node,
            dst=flow.dst_node,
            src_gpu_rank=flow.src_gpu_rank,
            dst_gpu_rank=flow.dst_gpu_rank,
            byte_count=flow.byte_count,
            token_copies=flow.token_copies,
            expert_assignments=flow.expert_assignments,
        )
        for tag, flow in enumerate(node_flows, start=1)
    ]


def build_goal(ranks: int, layer_ids: Iterable[int], flows: list[Flow]) -> str:
    """Build a layer-ordered network-only GOAL DAG.

    Dispatches in one layer may run in parallel. A combine on a rank waits
    for that rank's dispatch operations, and the following layer waits for the
    preceding combine operations. No synthetic ``calc`` operations are
    inserted: the result is deliberately network-only.
    """

    ordered_layers = list(layer_ids)
    if not ordered_layers or ordered_layers != sorted(set(ordered_layers)):
        raise ValueError("layer_ids must be non-empty, unique, and increasing")
    by_stage: dict[tuple[int, str], list[Flow]] = defaultdict(list)
    seen_tags: set[int] = set()
    gpu_to_node: dict[int, int] = {}
    for flow in flows:
        if not 0 <= flow.src < ranks or not 0 <= flow.dst < ranks:
            raise ValueError("flow endpoint is outside the GOAL rank domain")
        if flow.src == flow.dst:
            raise ValueError("same-node traffic must not become a fabric flow")
        if flow.layer not in ordered_layers:
            raise ValueError("flow references a layer absent from the artifact")
        if flow.phase not in {"dispatch", "combine"}:
            raise ValueError(f"unsupported routed-token phase {flow.phase!r}")
        if flow.byte_count <= 0:
            raise ValueError("flow byte count must be positive")
        if flow.tag <= 0 or flow.tag in seen_tags:
            raise ValueError("GOAL flow tags must be unique positive integers")
        seen_tags.add(flow.tag)
        for gpu_rank, node in (
            (flow.src_gpu_rank, flow.src),
            (flow.dst_gpu_rank, flow.dst),
        ):
            if gpu_rank < 0:
                raise ValueError("every fabric flow must retain its GPU queue pair")
            existing = gpu_to_node.setdefault(gpu_rank, node)
            if existing != node:
                raise ValueError("one GPU rank is mapped to multiple physical nodes")
        by_stage[(flow.layer, flow.phase)].append(flow)

    goal = GoalBuilder(ranks)
    previous: dict[int, list[str]] = {gpu_rank: [] for gpu_rank in gpu_to_node}
    for layer in ordered_layers:
        dispatch_ops: dict[int, list[str]] = defaultdict(list)
        for flow in by_stage[(layer, "dispatch")]:
            dispatch_ops[flow.src_gpu_rank].append(
                goal.add(
                    flow.src,
                    f"send {flow.byte_count}b to {flow.dst} tag {flow.tag}",
                    previous[flow.src_gpu_rank],
                )
            )
            dispatch_ops[flow.dst_gpu_rank].append(
                goal.add(
                    flow.dst,
                    f"recv {flow.byte_count}b from {flow.src} tag {flow.tag}",
                    previous[flow.dst_gpu_rank],
                )
            )

        after_dispatch = {
            gpu_rank: dispatch_ops.get(gpu_rank, dependencies)
            for gpu_rank, dependencies in previous.items()
        }
        combine_ops: dict[int, list[str]] = defaultdict(list)
        for flow in by_stage[(layer, "combine")]:
            combine_ops[flow.src_gpu_rank].append(
                goal.add(
                    flow.src,
                    f"send {flow.byte_count}b to {flow.dst} tag {flow.tag}",
                    after_dispatch[flow.src_gpu_rank],
                )
            )
            combine_ops[flow.dst_gpu_rank].append(
                goal.add(
                    flow.dst,
                    f"recv {flow.byte_count}b from {flow.src} tag {flow.tag}",
                    after_dispatch[flow.dst_gpu_rank],
                )
            )
        previous = {
            gpu_rank: combine_ops.get(gpu_rank, dependencies)
            for gpu_rank, dependencies in after_dispatch.items()
        }
    return goal.render()


def build_dcqcn_command(
    executable: Path,
    goal_binary: Path,
    completion_csv: Path,
    topology: Path,
    seed: int,
    state_trace_csv: Path | None = None,
) -> list[str]:
    """Return the canonical 400-Gbit/s ns-TM3/DCQCN command."""

    command = [
        str(executable),
        "-goal",
        str(goal_binary),
        "-topology",
        str(topology),
        "-completion_csv",
        str(completion_csv),
        "-goal_rank_mapping",
        "gpu-rank",
        "-seed",
        str(seed),
        "-link_bps",
        str(LINK_BPS),
        "-max_wire_packet_bytes",
        str(MAX_WIRE_PACKET_BYTES),
        "-data_header_bytes",
        str(DATA_HEADER_BYTES),
        "-shared_buffer_bytes",
        str(SHARED_BUFFER_BYTES),
        "-egress_buffer_bytes",
        str(DCQCN_EGRESS_BUFFER_BYTES),
        "-ecn_kmin_bytes",
        str(DCQCN_ECN_KMIN_BYTES),
        "-ecn_kmax_bytes",
        str(DCQCN_ECN_KMAX_BYTES),
        "-ecn_pmax_ppm",
        str(DCQCN_ECN_PMAX_PPM),
        "-pfc_low_bytes",
        str(DCQCN_PFC_LOW_BYTES),
        "-pfc_high_bytes",
        str(DCQCN_PFC_HIGH_BYTES),
        "-silent_rto_us",
        str(DCQCN_SILENT_RTO_US),
        "-dcqcn_min_rate_bps",
        str(DCQCN_MIN_RATE_BPS),
    ]
    if state_trace_csv is not None:
        command += ["-state_trace_csv", str(state_trace_csv)]
    return command


def build_rnic_cn_command(
    executable: Path,
    goal_binary: Path,
    completion_csv: Path,
    topology: Path,
    seed: int,
    nodes: int,
    state_trace_csv: Path | None = None,
) -> list[str]:
    """Return the canonical packet-level RNIC-CN command."""

    command = [
        str(executable),
        "-goal",
        str(goal_binary),
        "-completion_csv",
        str(completion_csv),
        "-goal_rank_mapping",
        "gpu-rank",
        "-nodes",
        str(nodes),
        "-linkspeed_bps",
        str(LINK_BPS),
        "-rnic_profile",
        "rnic-cn",
        "-rnic_max_wire_bytes",
        str(MAX_WIRE_PACKET_BYTES),
        "-rnic_data_header_bytes",
        str(DATA_HEADER_BYTES),
        "-topo",
        str(topology),
        "-rnic_cn_prbs_seed",
        str(seed),
        "-rnic_cn_control_deadline_ps",
        str(RNIC_CONTROL_DEADLINE_PS),
        "-rnic_cn_margin_ppm",
        str(RNIC_MARGIN_PPM),
        "-rnic_cn_control_wire_bytes",
        str(RNIC_CONTROL_WIRE_BYTES),
        "-rnic_cn_ring_window_ps",
        str(RNIC_RING_WINDOW_PS),
        "-rnic_cn_ring_tick_ps",
        str(RNIC_RING_TICK_PS),
        "-rnic_cn_ring_capacity_bytes",
        str(RNIC_RING_CAPACITY_BYTES),
        "-rnic_cn_max_retransmissions",
        str(RNIC_MAX_RETRANSMISSIONS),
        "-rnic_cn_ns_tm3_buffer_bytes",
        str(SHARED_BUFFER_BYTES),
    ]
    if state_trace_csv is not None:
        command += ["-rnic_cn_state_trace_csv", str(state_trace_csv)]
    return command


def run_checked(command: list[str], log_path: Path) -> float:
    """Run a command, capture its output, and return wall-clock seconds."""

    start_ns = time.monotonic_ns()
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = (time.monotonic_ns() - start_ns) / 1e9
    if completed.returncode != 0:
        raise RuntimeError(
            f"command exited with {completed.returncode}; see {log_path}"
        )
    return elapsed


def parse_simulated_time_us(log_path: Path, completion_path: Path) -> float:
    """Return exact flow completion time after checking GOAL's ns floor."""

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Maximum finishing time at host \d+: (\d+)", log_text)
    maximum_ps = 0
    with completion_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            maximum_ps = max(maximum_ps, int(row["completion_time_ps"]))
    if maximum_ps <= 0:
        raise RuntimeError("HTSim produced no positive completion timestamp")
    if match is None:
        raise RuntimeError("HTSim log has no maximum GOAL finishing time")
    # LogGOPSim prints integer nanoseconds, whereas the completion CSV retains
    # exact picoseconds. With zero-duration model compute, they may differ only
    # by the sub-nanosecond truncation.
    log_finish_ns = int(match.group(1))
    if log_finish_ns != maximum_ps // 1000:
        raise RuntimeError(
            "GOAL finish time is not the nanosecond floor of exact flow completion"
        )
    return maximum_ps / 1e6


def _manifest_fields(log_text: str, prefix: str) -> dict[str, str]:
    """Collect key/value fields from a simulator's audit manifest."""

    fields: dict[str, str] = {}
    payloads = re.findall(rf"\[{re.escape(prefix)} manifest\] ([^\n]+)", log_text)
    if not payloads:
        raise RuntimeError(f"HTSim log has no {prefix} manifest")
    for payload in payloads:
        for key, value in re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", payload):
            previous = fields.setdefault(key, value)
            if previous != value:
                raise RuntimeError(
                    f"HTSim manifest changes {key!r}: {previous!r} -> {value!r}"
                )
    return fields


def _require_manifest_fields(
    fields: dict[str, str], expected: dict[str, int | str]
) -> None:
    for key, value in expected.items():
        if fields.get(key) != str(value):
            raise RuntimeError(
                f"HTSim manifest field {key!r} is {fields.get(key)!r}; "
                f"expected {str(value)!r}"
            )


def _require_nonnegative_counters(
    fields: dict[str, str], names: Iterable[str]
) -> dict[str, int]:
    """Require named simulator counters and parse them as non-negative integers."""

    counters: dict[str, int] = {}
    for name in names:
        value = fields.get(name)
        if value is None or re.fullmatch(r"[0-9]+", value) is None:
            raise RuntimeError(
                f"HTSim manifest counter {name!r} is missing or non-numeric"
            )
        counters[name] = int(value)
    return counters


def validate_completion(
    flows: list[Flow],
    completion_path: Path,
    log_path: Path,
    backend: str,
    *,
    nodes: int,
    seed: int,
    topology: Path,
) -> dict[str, Any]:
    """Prove that HTSim completed exactly the generated flow multiset."""

    if backend not in {"dcqcn", "rnic-cn"}:
        raise RuntimeError(f"unsupported completion backend {backend!r}")
    expected_profile = "dcqcn" if backend == "dcqcn" else "rnic-cn"
    expected = Counter(
        (flow.src, flow.dst, flow.tag, flow.byte_count) for flow in flows
    )
    actual: Counter[tuple[int, int, int, int]] = Counter()
    maximum_completion_ps = 0
    with completion_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {
            "profile",
            "flow_id",
            "source",
            "destination",
            "tag",
            "payload_bytes",
            "start_time_ps",
            "completion_time_ps",
            "fct_ps",
        }
        if reader.fieldnames is None or set(reader.fieldnames) != required:
            raise RuntimeError("HTSim completion CSV does not have the exact schema")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise RuntimeError("HTSim completion CSV has duplicate headers")
        flow_ids: set[int] = set()
        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise RuntimeError(
                    f"completion row {row_number} has missing or extra columns"
                )
            if row["profile"] != expected_profile:
                raise RuntimeError(
                    f"completion row {row_number} has profile {row['profile']!r}; "
                    f"expected {expected_profile!r}"
                )
            try:
                key = (
                    int(row["source"]),
                    int(row["destination"]),
                    int(row["tag"]),
                    int(row["payload_bytes"]),
                )
                flow_id = int(row["flow_id"])
                start_ps = int(row["start_time_ps"])
                completion_ps = int(row["completion_time_ps"])
                fct_ps = int(row["fct_ps"])
            except ValueError as error:
                raise RuntimeError(
                    f"completion row {row_number} contains a non-integer field"
                ) from error
            if flow_id < 0 or flow_id in flow_ids:
                raise RuntimeError(
                    f"completion row {row_number} has a duplicate/invalid flow_id"
                )
            flow_ids.add(flow_id)
            if start_ps < 0 or completion_ps <= start_ps:
                raise RuntimeError(
                    f"completion row {row_number} has invalid timestamps"
                )
            if fct_ps != completion_ps - start_ps:
                raise RuntimeError(
                    f"completion row {row_number} has an inconsistent FCT"
                )
            actual[key] += 1
            maximum_completion_ps = max(maximum_completion_ps, completion_ps)

    if actual != expected:
        missing = list((expected - actual).elements())[:5]
        unexpected = list((actual - expected).elements())[:5]
        raise RuntimeError(
            "HTSim completion rows do not match generated GOAL flows; "
            f"missing={missing}, unexpected={unexpected}"
        )

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    manifest_prefix = "DCQCN" if backend == "dcqcn" else "RNIC"
    fields = _manifest_fields(log_text, manifest_prefix)
    _require_manifest_fields(
        fields,
        {
            "profile": expected_profile,
            "resolved_rank_mapping": "gpu-rank",
            "physical_nodes": nodes,
            "endpoint_link_bps": LINK_BPS,
            "max_wire_packet_bytes": MAX_WIRE_PACKET_BYTES,
            "data_header_bytes": DATA_HEADER_BYTES,
            "shared_buffer_bytes": SHARED_BUFFER_BYTES,
        },
    )
    topology_field = fields.get("topology")
    if topology_field is None or Path(topology_field).resolve() != topology.resolve():
        raise RuntimeError("HTSim manifest topology does not match the command")
    if backend == "dcqcn":
        _require_manifest_fields(
            fields,
            {
                "switch": "ns-tm3",
                "routing": "flow-hashed-ecmp",
                "transport": "rocev2-dcqcn",
                "recovery": "go-back-n",
                "pfc": "data-priority-only",
                "ecn": "ns-tm3-egress-selection-red",
                "ecmp_seed": seed,
                "egress_buffer_bytes": DCQCN_EGRESS_BUFFER_BYTES,
                "ecn_kmin_bytes": DCQCN_ECN_KMIN_BYTES,
                "ecn_kmax_bytes": DCQCN_ECN_KMAX_BYTES,
                "ecn_pmax_ppm": DCQCN_ECN_PMAX_PPM,
                "pfc_low_bytes": DCQCN_PFC_LOW_BYTES,
                "pfc_high_bytes": DCQCN_PFC_HIGH_BYTES,
                "dcqcn_min_rate_bps": DCQCN_MIN_RATE_BPS,
                "silent_loss_rto_ps": DCQCN_SILENT_RTO_US * 1_000_000,
            },
        )
        audit_counters = _require_nonnegative_counters(
            fields,
            (
                "silent_rtos",
                "ecn_marked_packets",
                "pfc_pause_frames",
                "pfc_resume_frames",
                "ns_tm3_dropped_packets",
                "ns_tm3_shared_pool_dropped_packets",
                "ns_tm3_egress_domain_dropped_packets",
            ),
        )
    else:
        _require_manifest_fields(
            fields,
            {
                "fabric": "ns-tm3-clos",
                "traffic": "packetized",
                "control": "in-band-collective",
                "pacer": "prbs",
                "rb": "ring-cam",
                "recovery": "deterministic-gap-nack-retransmission",
                "pfc": "off",
                "ecn": "off",
                "global_seed": seed,
                "control_deadline_ps": RNIC_CONTROL_DEADLINE_PS,
                "margin_ppm": RNIC_MARGIN_PPM,
                "control_wire_bytes": RNIC_CONTROL_WIRE_BYTES,
                "ring_window_ps": RNIC_RING_WINDOW_PS,
                "ring_tick_ps": RNIC_RING_TICK_PS,
                "ring_capacity_wire_bytes": RNIC_RING_CAPACITY_BYTES,
            },
        )
        retry_value = fields.get(
            "maximum_retransmissions", fields.get("maximum_repair_retries")
        )
        if retry_value != str(RNIC_MAX_RETRANSMISSIONS):
            raise RuntimeError("HTSim manifest has an unexpected RNIC retry limit")
        audit_counters = _require_nonnegative_counters(
            fields,
            (
                "rnic_cn_late_data_packets",
                "rnic_cn_gap_nacks_dispatched",
                "rnic_cn_gap_nacks_received",
                "rnic_cn_deterministic_retransmissions",
                "rnic_cn_deterministic_retransmission_wire_bytes",
                "rnic_cn_duplicate_gap_nacks_ignored",
                "rnic_cn_duplicate_data_packets_ignored",
                "rnic_cn_maximum_retry_attempt_observed",
            ),
        )

    if fields.get("physical_quiescence") != "verified":
        raise RuntimeError("HTSim did not report physical_quiescence=verified")
    if backend == "dcqcn" and fields.get("completed_flows") != str(len(flows)):
        raise RuntimeError("DCQCN manifest completed-flow count does not match GOAL")
    match = re.search(r"Maximum finishing time at host \d+: (\d+)", log_text)
    if match is None:
        raise RuntimeError("HTSim log has no maximum GOAL finishing time")
    goal_finish_ns = int(match.group(1))
    if goal_finish_ns != maximum_completion_ps // 1000:
        raise RuntimeError(
            "GOAL finish time is not the nanosecond floor of exact flow completion"
        )

    counters: dict[str, int | str] = {
        key: int(value) if value.isdigit() else value for key, value in fields.items()
    }
    return {
        "profile": expected_profile,
        "completed_flow_count": sum(actual.values()),
        "maximum_completion_time_ps": maximum_completion_ps,
        "goal_finish_time_ns": goal_finish_ns,
        "physical_quiescence": "verified",
        "audit_counters": audit_counters,
        "simulator_manifest": counters,
    }


def write_flow_manifest(path: Path, flows: list[Flow]) -> None:
    """Write the route-to-HTSim flow mapping for auditability."""

    fieldnames = [
        "tag",
        "connection_id",
        "layer",
        "phase",
        "src_node",
        "dst_node",
        "src_gpu_rank",
        "dst_gpu_rank",
        "bytes",
        "token_copies",
        "expert_assignments",
    ]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for flow in flows:
            writer.writerow(
                {
                    "tag": flow.tag,
                    "connection_id": flow.connection_id,
                    "layer": flow.layer,
                    "phase": flow.phase,
                    "src_node": flow.src,
                    "dst_node": flow.dst,
                    "src_gpu_rank": flow.src_gpu_rank,
                    "dst_gpu_rank": flow.dst_gpu_rank,
                    "bytes": flow.byte_count,
                    "token_copies": flow.token_copies,
                    "expert_assignments": flow.expert_assignments,
                }
            )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    """Return immutable provenance for one input or generated artifact."""

    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": file_sha256(resolved),
    }


def backend_contract(backend: str) -> dict[str, Any]:
    """Return every explicitly pinned backend parameter and known caveat."""

    if backend == "dcqcn":
        return {
            "profile": "dcqcn",
            "completion_point": "sender-receives-final-ack",
            "egress_buffer_bytes": DCQCN_EGRESS_BUFFER_BYTES,
            "ecn_kmin_bytes": DCQCN_ECN_KMIN_BYTES,
            "ecn_kmax_bytes": DCQCN_ECN_KMAX_BYTES,
            "ecn_pmax_ppm": DCQCN_ECN_PMAX_PPM,
            "pfc_low_bytes": DCQCN_PFC_LOW_BYTES,
            "pfc_high_bytes": DCQCN_PFC_HIGH_BYTES,
            "silent_rto_us": DCQCN_SILENT_RTO_US,
            "minimum_rate_bps": DCQCN_MIN_RATE_BPS,
        }
    if backend == "rnic-cn":
        return {
            "profile": "rnic-cn",
            "completion_point": "receiver-final-data-delivery",
            "control_deadline_ps": RNIC_CONTROL_DEADLINE_PS,
            "margin_ppm": RNIC_MARGIN_PPM,
            "control_wire_bytes": RNIC_CONTROL_WIRE_BYTES,
            "ring_window_ps": RNIC_RING_WINDOW_PS,
            "ring_tick_ps": RNIC_RING_TICK_PS,
            "ring_capacity_bytes": RNIC_RING_CAPACITY_BYTES,
            "maximum_retransmissions": RNIC_MAX_RETRANSMISSIONS,
            "retransmission_rto": (
                "compiled-default; CLI does not expose a pin in this binary contract"
            ),
        }
    raise ValueError(f"unknown backend {backend!r}")


def validate_trace_contract(
    manifest: dict[str, Any],
    trace_path: Path,
    artifact: RoutingArtifact,
    *,
    nodes: int,
    gpus_per_node: int,
) -> str:
    """Fail closed on provenance, hash, and physical-rank mismatches."""

    trace = manifest.get("routing_trace")
    if not isinstance(trace, dict) or trace.get("mode") != "trace-replay":
        raise RoutingArtifactError("scheduler manifest requires trace-replay routing")
    if Path(str(trace.get("path", ""))).expanduser().resolve() != trace_path:
        raise RoutingArtifactError("manifest and command reference different traces")
    disk_sha256 = file_sha256(trace_path)
    if trace.get("sha256") != disk_sha256:
        raise RoutingArtifactError("routing trace file SHA-256 does not match manifest")
    if artifact.provenance.get("source") != "actual-vllm-accelerator-capture":
        raise RoutingArtifactError(
            "closed-loop replay requires an actual vLLM accelerator capture"
        )
    source_ownership = artifact.provenance.get("source_ownership")
    if (
        not isinstance(source_ownership, dict)
        or source_ownership.get("mode") != "declared-single-source"
    ):
        raise RoutingArtifactError(
            "this replay supports only explicitly declared single-source ownership"
        )
    declared_source = source_ownership.get("source_gpu_rank")
    if (
        isinstance(declared_source, bool)
        or not isinstance(declared_source, int)
        or source_ownership.get("scope") != "all-token-rows"
        or np.any(artifact.source_gpu_rank != declared_source)
    ):
        raise RoutingArtifactError(
            "declared single-source ownership does not match every artifact row"
        )
    placement = artifact.provenance.get("placement")
    if (
        not isinstance(placement, dict)
        or placement.get("semantics")
        != "declared-unsharded-non-replicated-static-what-if"
    ):
        raise RoutingArtifactError(
            "this replay supports only the declared static non-replicated placement"
        )
    communication_backend = artifact.provenance.get("communication_backend")
    if (
        not isinstance(communication_backend, dict)
        or communication_backend.get("all2all_backend") not in DEEPEP_ALL2ALL_BACKENDS
        or communication_backend.get("origin")
        != "configured-during-capture-not-observed-descriptors"
        or communication_backend.get("traffic_projection")
        != "deepep-one-copy-per-destination-gpu-what-if"
    ):
        raise RoutingArtifactError(
            "routing trace must record an explicit DeepEP capture backend and "
            "label the per-destination traffic projection as a what-if"
        )
    application_payload = artifact.provenance.get("application_payload")
    if (
        not isinstance(application_payload, dict)
        or application_payload.get("origin") != "declared-cli-not-captured"
    ):
        raise RoutingArtifactError(
            "application payload bytes must be explicitly labeled as declared, "
            "not captured from the communication backend"
        )
    if artifact.token_ids is None or artifact.phases is None:
        raise RoutingArtifactError(
            "closed-loop replay requires captured token IDs and prefill/decode phases"
        )

    rank_to_node = artifact.gpu_rank_to_node.astype(np.int64, copy=False)
    if rank_to_node.size != nodes * gpus_per_node:
        raise RoutingArtifactError(
            f"routing artifact has {rank_to_node.size} GPU ranks; expected "
            f"{nodes} nodes x {gpus_per_node} GPUs"
        )
    if np.any(rank_to_node < 0) or np.any(rank_to_node >= nodes):
        raise RoutingArtifactError(
            "GPU-to-node map is outside the physical node domain"
        )
    counts = np.bincount(rank_to_node, minlength=nodes)
    if not np.all(counts == gpus_per_node):
        raise RoutingArtifactError(
            "GPU-to-node map must assign exactly the configured GPUs to every node"
        )
    return disk_sha256


def validate_scheduled_token_content(
    manifest: dict[str, Any], batch: RoutingBatch
) -> None:
    """Prove that scheduler content matches the artifact rows, not just shape."""

    if batch.token_ids is None:
        raise RoutingArtifactError("selected routing rows have no captured token IDs")
    declared: list[int] = []
    for request in manifest.get("requests", []):
        values = request.get("token_ids") if isinstance(request, dict) else None
        scheduled = (
            request.get("num_scheduled_tokens") if isinstance(request, dict) else None
        )
        if (
            not isinstance(values, list)
            or len(values) != scheduled
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in values
            )
        ):
            raise RoutingArtifactError(
                "every scheduler request must declare exact scheduled token_ids"
            )
        declared.extend(values)
    captured = [int(value) for value in batch.token_ids]
    if declared != captured:
        raise RoutingArtifactError(
            "scheduler token_ids do not match the selected contextual capture rows"
        )


def assert_artifacts_unchanged(
    paths: dict[str, Path], records: dict[str, dict[str, Any]]
) -> None:
    """Reject a run if an executable or immutable input changed after hashing."""

    for name, path in paths.items():
        after = artifact_record(path)
        if after != records[name]:
            raise RuntimeError(
                f"input artifact {name!r} changed while the scheduler step ran"
            )


def execute(args: argparse.Namespace) -> dict[str, Any]:
    """Replay one blocking routed-token step on the selected HTSim backend."""

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    iteration = int(manifest["iteration"])
    work_dir = args.result.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.routing_trace.expanduser().resolve()
    htsim_bin = args.htsim_bin.expanduser().resolve()
    txt2bin = args.txt2bin.expanduser().resolve()
    topology = args.topology.expanduser().resolve()
    artifact = RoutingArtifact.load(trace_path)
    trace_file_sha256 = validate_trace_contract(
        manifest,
        trace_path,
        artifact,
        nodes=args.nodes,
        gpus_per_node=args.gpus_per_node,
    )
    batch = artifact.select_step(manifest)
    validate_scheduled_token_content(manifest, batch)

    input_paths = {
        "htsim_executable": htsim_bin,
        "txt2bin_executable": txt2bin,
        "topology": topology,
        "routing_npz": trace_path,
    }
    input_records = {name: artifact_record(path) for name, path in input_paths.items()}
    if input_records["routing_npz"]["sha256"] != trace_file_sha256:
        raise RuntimeError("routing artifact changed before execution began")

    overall_start_ns = time.monotonic_ns()
    generation_start_ns = time.monotonic_ns()
    flows = tag_node_flows(artifact.build_node_flows(batch))
    route_accounting = artifact.route_accounting(batch)
    layer_ids = [int(value) for value in artifact.moe_layer_ids]
    goal_text = build_goal(args.nodes, layer_ids, flows)
    goal_path = work_dir / "workload.goal"
    goal_path.write_text(goal_text, encoding="utf-8")
    flow_manifest_path = work_dir / "flow-manifest.csv"
    write_flow_manifest(flow_manifest_path, flows)
    generation_wall_time_s = (time.monotonic_ns() - generation_start_ns) / 1e9

    binary_goal_path = work_dir / "workload.bin"
    txt2bin_log_path = work_dir / "txt2bin.log"
    completion_path = work_dir / "htsim-completion.csv"
    state_path = work_dir / "htsim-state.csv" if args.state_trace else None
    htsim_log_path = work_dir / "htsim.log"
    seed = args.seed + iteration
    backend_label = (
        "HTSim ns-TM3 RoCEv2/DCQCN" if args.backend == "dcqcn" else "HTSim RNIC-CN"
    )
    txt2bin_command: list[str] = []
    command: list[str] = []
    txt2bin_wall_time_s = 0.0
    htsim_wall_time_s = 0.0
    no_fabric_work = not flows
    generated_artifacts: dict[str, dict[str, Any]] = {
        "goal_text": artifact_record(goal_path),
        "flow_manifest": artifact_record(flow_manifest_path),
    }
    if no_fabric_work:
        state_path = None
        completion_validation: dict[str, Any] = {
            "status": "not-run-no-fabric-work",
            "profile": args.backend,
            "completed_flow_count": 0,
            "maximum_completion_time_ps": 0,
            "goal_finish_time_ns": 0,
            "physical_quiescence": "not-applicable-no-fabric-work",
            "audit_counters": {},
            "simulator_manifest": {},
        }
        simulated_time_us = 0.0
    else:
        txt2bin_command = [
            str(txt2bin),
            "-i",
            str(goal_path),
            "-o",
            str(binary_goal_path),
        ]
        txt2bin_wall_time_s = run_checked(txt2bin_command, txt2bin_log_path)
        if args.backend == "dcqcn":
            command = build_dcqcn_command(
                htsim_bin,
                binary_goal_path,
                completion_path,
                topology,
                seed,
                state_path,
            )
        else:
            command = build_rnic_cn_command(
                htsim_bin,
                binary_goal_path,
                completion_path,
                topology,
                seed,
                args.nodes,
                state_path,
            )
        (work_dir / "htsim-command.json").write_text(
            json.dumps(command, indent=2) + "\n", encoding="utf-8"
        )
        htsim_wall_time_s = run_checked(command, htsim_log_path)
        completion_validation = validate_completion(
            flows,
            completion_path,
            htsim_log_path,
            args.backend,
            nodes=args.nodes,
            seed=seed,
            topology=topology,
        )
        simulated_time_us = (
            int(completion_validation["maximum_completion_time_ps"]) / 1e6
        )
        generated_artifacts.update(
            {
                "goal_binary": artifact_record(binary_goal_path),
                "completion_csv": artifact_record(completion_path),
                "htsim_log": artifact_record(htsim_log_path),
                "txt2bin_log": artifact_record(txt2bin_log_path),
            }
        )
        if state_path is not None:
            generated_artifacts["state_trace"] = artifact_record(state_path)

    assert_artifacts_unchanged(input_paths, input_records)
    total_wall_time_s = (time.monotonic_ns() - overall_start_ns) / 1e9

    dispatch_bytes = sum(flow.byte_count for flow in flows if flow.phase == "dispatch")
    combine_bytes = sum(flow.byte_count for flow in flows if flow.phase == "combine")
    dispatch_token_copies = sum(
        flow.token_copies for flow in flows if flow.phase == "dispatch"
    )
    combine_token_copies = sum(
        flow.token_copies for flow in flows if flow.phase == "combine"
    )
    emitted_remote_assignments = sum(
        flow.expert_assignments for flow in flows if flow.phase == "dispatch"
    )
    if emitted_remote_assignments != route_accounting["remote_expert_assignments"]:
        raise RuntimeError("remote expert assignment accounting does not reconcile")
    if (
        dispatch_token_copies != route_accounting["remote_destination_copies"]
        or combine_token_copies != route_accounting["remote_destination_copies"]
    ):
        raise RuntimeError("remote destination-copy accounting does not reconcile")
    source_counts = Counter(int(value) for value in batch.source_gpu_rank)
    artifact_source_counts = Counter(int(value) for value in artifact.source_gpu_rank)
    source_node_counts = Counter(
        int(artifact.gpu_rank_to_node[gpu_rank]) for gpu_rank in batch.source_gpu_rank
    )
    comparison_reasons = [
        "capture-origin-is-content-bound-but-self-asserted",
        "application-payload-bytes-are-declared-not-captured",
        "transport-completion-endpoints-are-not-normalized",
        "goal-sends-create-fresh-finite-flows-without-persistent-membership-reuse",
        "gpu-queue-pair-label-is-not-consumed-as-htsim-transport-identity",
        "source-gpu-ownership-is-declared-not-observed-per-worker",
        "expert-placement-is-a-static-unreplicated-what-if",
        "network-only-replay-omits-model-compute-attention-and-local-traffic",
        "replay-scheduler-batching-is-not-the-original-capture-batching",
        "deepep-peer-descriptors-and-exact-bytes-are-not-captured",
    ]
    if artifact.provenance.get("test_fixture") is True:
        comparison_reasons.append("routing-artifact-is-an-explicit-test-fixture")
    if not artifact.provenance.get("model_revision"):
        comparison_reasons.append("model-revision-is-not-pinned")
    if args.backend == "rnic-cn":
        comparison_reasons.append("rnic-retransmission-rto-is-a-compiled-default")
    nonzero_counters = {
        name: value
        for name, value in completion_validation["audit_counters"].items()
        if value != 0
    }
    if nonzero_counters:
        comparison_reasons.append("simulator-audit-counters-contain-nonzero-events")
    artifact_paths = {**input_records, **generated_artifacts}
    provenance = artifact.provenance
    source_ownership = provenance.get("source_ownership")
    source_ownership_mode = (
        source_ownership.get("mode")
        if isinstance(source_ownership, dict)
        else "unspecified"
    )
    placement = provenance.get("placement")
    placement_semantics = (
        placement.get("semantics") if isinstance(placement, dict) else "unspecified"
    )
    application_payload = provenance.get("application_payload")
    payload_origin = (
        application_payload.get("origin")
        if isinstance(application_payload, dict)
        else "unspecified"
    )
    communication_backend = provenance.get("communication_backend")
    capture_all2all_backend = (
        communication_backend.get("all2all_backend")
        if isinstance(communication_backend, dict)
        else "unspecified"
    )
    result: dict[str, Any] = {
        "schema": "atlahs-closed-loop-result-v1",
        "status": "completed",
        "iteration": iteration,
        "backend": backend_label,
        "backend_id": args.backend,
        "latency_basis": "htsim_virtual_time",
        "latency_scope": "scheduled-active-network-service-only-what-if",
        "no_fabric_work": no_fabric_work,
        "simulated_time_us": simulated_time_us,
        "total_wall_time_s": total_wall_time_s,
        "generation_wall_time_s": generation_wall_time_s,
        "txt2bin_wall_time_s": txt2bin_wall_time_s,
        "htsim_wall_time_s": htsim_wall_time_s,
        "slowdown_vs_simulated": (
            total_wall_time_s / (simulated_time_us / 1e6)
            if simulated_time_us > 0
            else None
        ),
        "scheduled_token_rows": batch.token_count,
        "manifest_scheduled_tokens": int(manifest["total_num_scheduled_tokens"]),
        "token_inflation_factor": 1.0,
        "nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "gpu_ranks": int(artifact.gpu_rank_to_node.size),
        "moe_layer_ids": layer_ids,
        "flow_count": len(flows),
        "dispatch_application_bytes": dispatch_bytes,
        "combine_application_bytes": combine_bytes,
        "remote_application_bytes": dispatch_bytes + combine_bytes,
        "dispatch_token_copies": dispatch_token_copies,
        "combine_token_copies": combine_token_copies,
        "route_accounting": route_accounting,
        "remote_routed_expert_assignments": emitted_remote_assignments,
        "routing_artifact": {
            "path": str(trace_path),
            "file_sha256": trace_file_sha256,
            "content_sha256": artifact.sha256,
            "provenance": provenance,
        },
        "traffic_scope": {
            "logical_routes": (
                "explicit-test-fixture-not-observed-model-traffic"
                if provenance.get("test_fixture") is True
                else "artifact-asserted-vllm-contextual-model-forward"
            ),
            "source_ownership": source_ownership_mode,
            "placement_semantics": placement_semantics,
            "application_payload_origin": payload_origin,
            "capture_all2all_backend": capture_all2all_backend,
            "all2all_backend_evidence": "configured-not-observed-per-peer",
            "active_source_gpu_ranks": {
                str(key): value for key, value in sorted(source_counts.items())
            },
            "artifact_source_gpu_ranks": {
                str(key): value for key, value in sorted(artifact_source_counts.items())
            },
            "active_source_nodes": {
                str(key): value for key, value in sorted(source_node_counts.items())
            },
            "step_distributed_fleet_traffic_evidenced": (
                len(source_counts) == int(artifact.gpu_rank_to_node.size)
            ),
            "artifact_distributed_fleet_traffic_evidenced": (
                len(artifact_source_counts) == int(artifact.gpu_rank_to_node.size)
            ),
            "aggregation": "per-layer-phase-directed-gpu-queue-pair",
            "dependency_model": "per-gpu-local-causal-dispatch-combine",
            "local_same-node_traffic": "omitted-as-local-compute",
        },
        "transport_flow_semantics": {
            "htsim": "one-finite-flow-per-goal-send",
            "connection_id": ("advisory-directed-gpu-pair-label-not-consumed-by-htsim"),
            "persistent_membership_reuse": False,
        },
        "comparison_eligibility": {
            "eligible": False,
            "status": "exploratory-non-comparable",
            "reasons": comparison_reasons,
        },
        "completion_validation": completion_validation,
        "network_contract": {
            "link_bps": LINK_BPS,
            "max_wire_packet_bytes": MAX_WIRE_PACKET_BYTES,
            "data_header_bytes": DATA_HEADER_BYTES,
            "application_payload_bytes_per_full_packet": (
                MAX_WIRE_PACKET_BYTES - DATA_HEADER_BYTES
            ),
            "shared_buffer_bytes": SHARED_BUFFER_BYTES,
            "topology_physical_nodes": args.nodes,
            "gpus_per_physical_node": args.gpus_per_node,
        },
        "backend_contract": backend_contract(args.backend),
        "commands": {
            "cwd": str(Path.cwd().resolve()),
            "txt2bin_argv": txt2bin_command,
            "htsim_argv": command,
            "seed_policy": "base-plus-iteration",
            "base_seed": args.seed,
            "iteration_seed": seed,
            "htsim_revision": args.htsim_revision,
        },
        "artifacts": artifact_paths,
    }
    args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for one simulator invocation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--htsim-bin", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, required=True)
    parser.add_argument("--routing-trace", type=Path, required=True)
    parser.add_argument("--backend", choices=("dcqcn", "rnic-cn"), required=True)
    parser.add_argument(
        "--topology",
        type=Path,
        default=Path(__file__).parent / "presets/clos_64_400g.topo",
    )
    parser.add_argument("--nodes", type=int, default=DEFAULT_NODES)
    parser.add_argument("--gpus-per-node", type=int, default=DEFAULT_GPUS_PER_NODE)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--htsim-revision",
        default="unreported-binary-sha256-is-authoritative",
        help="source revision label recorded alongside the executable SHA-256",
    )
    parser.add_argument("--state-trace", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run one closed-loop step and print its summary."""

    result = execute(parse_args())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

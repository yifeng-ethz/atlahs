"""DeepSeek-V3 WideEP scheduler-step replay on HTSim TM3/DCQCN.

One invocation materializes a complete MoE forward communication DAG for the
scheduler iteration, converts it to binary GOAL, runs HTSim synchronously, and
writes the result required by :mod:`apps.ai.closed_loop.bridge`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_SERVERS = 64
DEFAULT_GPUS_PER_SERVER = 8
DEFAULT_LAYERS = 61
DEFAULT_HIDDEN_SIZE = 7168
DEFAULT_TOP_K = 9
DEFAULT_TARGET_NODES_PER_TOKEN = 2.5
DEFAULT_LINK_SPEED_BPS = 400_000_000_000
DEFAULT_MAX_WIRE_PACKET_BYTES = 4096
DEFAULT_DATA_HEADER_BYTES = 64
DEFAULT_SHARED_BUFFER_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class Flow:
    """One aggregated expert dispatch or combine transfer."""

    tag: int
    layer: int
    phase: str
    src: int
    dst: int
    byte_count: int
    token_copies: int


class GoalBuilder:
    """Construct a GOAL DAG while preserving per-rank dependencies."""

    def __init__(self, ranks: int) -> None:
        self.ranks = ranks
        self.ops: dict[int, list[tuple[str, str]]] = {rank: [] for rank in range(ranks)}
        self.deps: dict[int, list[tuple[str, str]]] = {
            rank: [] for rank in range(ranks)
        }
        self.next_id = [1] * ranks

    def add(self, rank: int, operation: str, requires: list[str] | None = None) -> str:
        label = f"l{self.next_id[rank]}"
        self.next_id[rank] += 1
        self.ops[rank].append((label, operation))
        for dependency in requires or []:
            self.deps[rank].append((label, dependency))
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


def stable_mix(*values: int) -> int:
    """Return a stable 64-bit integer mix for deterministic routing."""

    value = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1
    for item in values:
        value ^= item + 0x9E3779B97F4A7C15 + ((value << 6) & mask) + (value >> 2)
        value &= mask
    return value


def sample_target_nodes(
    rng: random.Random,
    source_node: int,
    server_count: int,
    target_nodes_per_token: float,
) -> list[int]:
    """Sample DeepEP-style node-limited destinations without replacement."""

    candidates = [node for node in range(server_count) if node != source_node]
    expected = min(max(0.0, target_nodes_per_token), float(len(candidates)))
    count = int(math.floor(expected))
    if rng.random() < expected - count:
        count += 1
    return rng.sample(candidates, count)


def build_wideep_flows(
    *,
    servers: int,
    gpus_per_server: int,
    layers: int,
    tokens_per_rank: int,
    hidden_size: int,
    top_k: int,
    target_nodes_per_token: float,
    seed: int,
) -> list[Flow]:
    """Build aggregated dispatch/combine traffic for a WideEP deployment."""

    flows: list[Flow] = []
    tag = 1
    tokens_per_server = tokens_per_rank * gpus_per_server
    for layer in range(layers):
        pair_tokens: Counter[tuple[int, int]] = Counter()
        for source_node in range(servers):
            rng = random.Random(
                stable_mix(seed, layer, source_node, top_k, tokens_per_server)
            )
            for _ in range(tokens_per_server):
                for destination_node in sample_target_nodes(
                    rng,
                    source_node,
                    servers,
                    target_nodes_per_token,
                ):
                    pair_tokens[(source_node, destination_node)] += 1

        for (source_node, destination_node), token_count in sorted(pair_tokens.items()):
            base_count, remainder = divmod(token_count, gpus_per_server)
            for rail in range(gpus_per_server):
                rail_tokens = base_count + (1 if rail < remainder else 0)
                if rail_tokens == 0:
                    continue
                source_rank = source_node * gpus_per_server + rail
                destination_rank = destination_node * gpus_per_server + rail
                dispatch_bytes = rail_tokens * hidden_size
                flows.append(
                    Flow(
                        tag=tag,
                        layer=layer,
                        phase="dispatch",
                        src=source_rank,
                        dst=destination_rank,
                        byte_count=dispatch_bytes,
                        token_copies=rail_tokens,
                    )
                )
                tag += 1
                flows.append(
                    Flow(
                        tag=tag,
                        layer=layer,
                        phase="combine",
                        src=destination_rank,
                        dst=source_rank,
                        byte_count=dispatch_bytes * 2,
                        token_copies=rail_tokens,
                    )
                )
                tag += 1
    return flows


def build_goal(ranks: int, layers: int, flows: list[Flow]) -> str:
    """Create a model-layer-ordered GOAL DAG for HTSim replay."""

    by_stage: dict[tuple[int, str], list[Flow]] = defaultdict(list)
    for flow in flows:
        by_stage[(flow.layer, flow.phase)].append(flow)

    goal = GoalBuilder(ranks)
    previous = [goal.add(rank, "calc 1000") for rank in range(ranks)]
    for layer in range(layers):
        ready = [goal.add(rank, "calc 1000", [previous[rank]]) for rank in range(ranks)]
        dispatch_recvs: dict[int, list[str]] = defaultdict(list)
        dispatch_sends: dict[int, list[str]] = defaultdict(list)
        for flow in by_stage[(layer, "dispatch")]:
            send = goal.add(
                flow.src,
                f"send {flow.byte_count}b to {flow.dst} tag {flow.tag}",
                [ready[flow.src]],
            )
            recv = goal.add(
                flow.dst,
                f"recv {flow.byte_count}b from {flow.src} tag {flow.tag}",
                [ready[flow.dst]],
            )
            dispatch_sends[flow.src].append(send)
            dispatch_recvs[flow.dst].append(recv)

        expert_done = []
        for rank in range(ranks):
            dependencies = [
                ready[rank],
                *dispatch_sends.get(rank, []),
                *dispatch_recvs.get(rank, []),
            ]
            expert_done.append(goal.add(rank, "calc 8000", dependencies))

        combine_recvs: dict[int, list[str]] = defaultdict(list)
        for flow in by_stage[(layer, "combine")]:
            goal.add(
                flow.src,
                f"send {flow.byte_count}b to {flow.dst} tag {flow.tag}",
                [expert_done[flow.src]],
            )
            recv = goal.add(
                flow.dst,
                f"recv {flow.byte_count}b from {flow.src} tag {flow.tag}",
                [expert_done[flow.dst]],
            )
            combine_recvs[flow.dst].append(recv)
        previous = [
            goal.add(
                rank,
                "calc 1000",
                [expert_done[rank], *combine_recvs.get(rank, [])],
            )
            for rank in range(ranks)
        ]
    return goal.render()


def tokens_per_rank_from_manifest(
    manifest: dict[str, Any], ranks: int, minimum: int
) -> int:
    """Scale the fleet workload from tokens scheduled by vLLM."""

    scheduled = int(manifest.get("total_num_scheduled_tokens", 0))
    if scheduled <= 0:
        raise ValueError("scheduler step contains no scheduled tokens")
    return max(minimum, math.ceil(scheduled / ranks))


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
    """Read HTSim's virtual finish time, falling back to flow completion CSV."""

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Maximum finishing time at host \d+: (\d+)", log_text)
    if match:
        # LogGOPSim prints this field in nanoseconds (and divides by 1e9 in
        # the parenthesized seconds value).
        return int(match.group(1)) / 1e3

    maximum_ps = 0
    with completion_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            maximum_ps = max(maximum_ps, int(row["completion_time_ps"]))
    if maximum_ps <= 0:
        raise RuntimeError("HTSim produced no positive completion timestamp")
    return maximum_ps / 1e6


def parse_backend_counters(log_path: Path, backend: str) -> dict[str, int]:
    """Extract transport-specific completion counters from the HTSim log."""

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if backend == "rnic-cn":
        names = (
            "rnic_cn_late_data_packets",
            "rnic_cn_gap_nacks_dispatched",
            "rnic_cn_gap_nacks_received",
            "rnic_cn_selective_retransmissions",
            "rnic_cn_selective_retransmission_wire_bytes",
            "rnic_cn_duplicate_gap_nacks_ignored",
            "rnic_cn_duplicate_data_packets_ignored",
            "rnic_cn_maximum_retry_attempt_observed",
        )
    else:
        names = (
            "completed_flows",
            "silent_rtos",
            "ecn_marked_packets",
            "pfc_pause_frames",
            "pfc_resume_frames",
            "ns_tm3_dropped_packets",
        )
    counters: dict[str, int] = {}
    for name in names:
        matches = re.findall(rf"\b{re.escape(name)}=(\d+)", log_text)
        if matches:
            counters[name] = int(matches[-1])
    return counters


def build_htsim_command(
    args: argparse.Namespace,
    *,
    ranks: int,
    seed: int,
    binary_goal_path: Path,
    completion_path: Path,
    state_path: Path,
) -> list[str]:
    """Build a normalized DCQCN or RNIC-CN HTSim invocation."""

    max_wire_packet_bytes = str(args.max_wire_packet_bytes)
    data_header_bytes = str(args.data_header_bytes)
    if args.backend == "dcqcn":
        command = [
            str(args.htsim_bin),
            "-goal",
            str(binary_goal_path),
            "-topology",
            str(args.topology),
            "-completion_csv",
            str(completion_path),
            "-goal_rank_mapping",
            "gpu-rank",
            "-seed",
            str(seed),
            "-link_bps",
            str(args.linkspeed_bps),
            "-max_wire_packet_bytes",
            max_wire_packet_bytes,
            "-data_header_bytes",
            data_header_bytes,
            "-shared_buffer_bytes",
            str(args.shared_buffer_bytes),
        ]
        if args.state_trace:
            command.extend(("-state_trace_csv", str(state_path)))
        return command

    if args.backend != "rnic-cn":
        raise ValueError(f"unsupported HTSim backend: {args.backend}")

    command = [
        str(args.htsim_bin),
        "-goal",
        str(binary_goal_path),
        "-completion_csv",
        str(completion_path),
        "-goal_rank_mapping",
        "gpu-rank",
        "-nodes",
        str(ranks),
        "-linkspeed_bps",
        str(args.linkspeed_bps),
        "-rnic_profile",
        "rnic-cn",
        "-rnic_max_wire_bytes",
        max_wire_packet_bytes,
        "-rnic_data_header_bytes",
        data_header_bytes,
        "-topo",
        str(args.topology),
        "-rnic_cn_prbs_seed",
        str(seed),
        "-rnic_cn_ns_tm3_buffer_bytes",
        str(args.shared_buffer_bytes),
    ]
    if args.state_trace:
        command.extend(("-rnic_cn_state_trace_csv", str(state_path)))
    return command


def write_flow_manifest(path: Path, flows: list[Flow]) -> None:
    """Write the workload-to-HTSim flow mapping for auditability."""

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "tag",
                "layer",
                "phase",
                "src",
                "dst",
                "bytes",
                "token_copies",
            ],
        )
        writer.writeheader()
        for flow in flows:
            writer.writerow(
                {
                    "tag": flow.tag,
                    "layer": flow.layer,
                    "phase": flow.phase,
                    "src": flow.src,
                    "dst": flow.dst,
                    "bytes": flow.byte_count,
                    "token_copies": flow.token_copies,
                }
            )


def execute(args: argparse.Namespace) -> dict[str, Any]:
    """Generate and execute one blocking WideEP TM3/DCQCN step."""

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    iteration = int(manifest["iteration"])
    work_dir = args.result.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    ranks = args.servers * args.gpus_per_server
    tokens_per_rank = tokens_per_rank_from_manifest(
        manifest, ranks, args.minimum_tokens_per_rank
    )

    overall_start_ns = time.monotonic_ns()
    generation_start_ns = time.monotonic_ns()
    flows = build_wideep_flows(
        servers=args.servers,
        gpus_per_server=args.gpus_per_server,
        layers=args.layers,
        tokens_per_rank=tokens_per_rank,
        hidden_size=args.hidden_size,
        top_k=args.top_k,
        target_nodes_per_token=args.target_nodes_per_token,
        seed=args.seed + iteration,
    )
    goal_text = build_goal(ranks, args.layers, flows)
    goal_path = work_dir / "workload.goal"
    goal_path.write_text(goal_text, encoding="utf-8")
    write_flow_manifest(work_dir / "flow-manifest.csv", flows)
    generation_wall_time_s = (time.monotonic_ns() - generation_start_ns) / 1e9

    binary_goal_path = work_dir / "workload.bin"
    txt2bin_wall_time_s = run_checked(
        [
            str(args.txt2bin),
            "-i",
            str(goal_path),
            "-o",
            str(binary_goal_path),
        ],
        work_dir / "txt2bin.log",
    )
    completion_path = work_dir / "htsim-completion.csv"
    state_path = work_dir / "htsim-state.csv"
    htsim_log_path = work_dir / "htsim.log"
    htsim_command = build_htsim_command(
        args,
        ranks=ranks,
        seed=args.seed + iteration,
        binary_goal_path=binary_goal_path,
        completion_path=completion_path,
        state_path=state_path,
    )
    (work_dir / "htsim-command.json").write_text(
        json.dumps(htsim_command, indent=2) + "\n", encoding="utf-8"
    )
    htsim_wall_time_s = run_checked(htsim_command, htsim_log_path)
    simulated_time_us = parse_simulated_time_us(htsim_log_path, completion_path)
    backend_counters = parse_backend_counters(htsim_log_path, args.backend)
    total_wall_time_s = (time.monotonic_ns() - overall_start_ns) / 1e9

    result = {
        "schema": "atlahs-closed-loop-result-v1",
        "status": "completed",
        "iteration": iteration,
        "backend": f"HTSim ns-TM3 {args.backend}",
        "transport": args.backend,
        "simulated_time_us": simulated_time_us,
        "total_wall_time_s": total_wall_time_s,
        "generation_wall_time_s": generation_wall_time_s,
        "txt2bin_wall_time_s": txt2bin_wall_time_s,
        "htsim_wall_time_s": htsim_wall_time_s,
        "slowdown_vs_simulated": total_wall_time_s / (simulated_time_us / 1e6),
        "servers": args.servers,
        "gpus_per_server": args.gpus_per_server,
        "ranks": ranks,
        "layers": args.layers,
        "tokens_per_rank": tokens_per_rank,
        "hidden_size": args.hidden_size,
        "top_k": args.top_k,
        "target_nodes_per_token": args.target_nodes_per_token,
        "linkspeed_bps": args.linkspeed_bps,
        "max_wire_packet_bytes": args.max_wire_packet_bytes,
        "data_header_bytes": args.data_header_bytes,
        "max_data_payload_bytes": (args.max_wire_packet_bytes - args.data_header_bytes),
        "shared_buffer_bytes": args.shared_buffer_bytes,
        "state_trace_enabled": args.state_trace,
        "flow_count": len(flows),
        "backend_counters": backend_counters,
        "topology": str(args.topology.resolve()),
        "workload_goal": str(goal_path.resolve()),
        "workload_binary": str(binary_goal_path.resolve()),
        "completion_csv": str(completion_path.resolve()),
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
    parser.add_argument("--backend", choices=("dcqcn", "rnic-cn"), default="dcqcn")
    parser.add_argument(
        "--topology",
        type=Path,
        default=Path(__file__).parent / "presets/leaf_spine_512_400g.topo",
    )
    parser.add_argument("--servers", type=int, default=DEFAULT_SERVERS)
    parser.add_argument("--gpus-per-server", type=int, default=DEFAULT_GPUS_PER_SERVER)
    parser.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--target-nodes-per-token",
        type=float,
        default=DEFAULT_TARGET_NODES_PER_TOKEN,
    )
    parser.add_argument("--minimum-tokens-per-rank", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--linkspeed-bps", type=int, default=DEFAULT_LINK_SPEED_BPS)
    parser.add_argument(
        "--max-wire-packet-bytes",
        type=int,
        default=DEFAULT_MAX_WIRE_PACKET_BYTES,
    )
    parser.add_argument(
        "--data-header-bytes", type=int, default=DEFAULT_DATA_HEADER_BYTES
    )
    parser.add_argument(
        "--shared-buffer-bytes", type=int, default=DEFAULT_SHARED_BUFFER_BYTES
    )
    parser.add_argument("--state-trace", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run one closed-loop step and print its summary."""

    result = execute(parse_args())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

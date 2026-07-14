"""Tests for exact routed-token GOAL generation and transport presets."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from apps.ai.closed_loop.routing_artifact import NodeFlow, RoutingArtifact
from apps.ai.closed_loop.wideep_tm3 import (
    DATA_HEADER_BYTES,
    DCQCN_ECN_KMAX_BYTES,
    DCQCN_ECN_KMIN_BYTES,
    DCQCN_ECN_PMAX_PPM,
    DCQCN_EGRESS_BUFFER_BYTES,
    DCQCN_MIN_RATE_BPS,
    DCQCN_PFC_HIGH_BYTES,
    DCQCN_PFC_LOW_BYTES,
    DCQCN_SILENT_RTO_US,
    LINK_BPS,
    MAX_WIRE_PACKET_BYTES,
    RNIC_CONTROL_DEADLINE_PS,
    RNIC_CONTROL_WIRE_BYTES,
    RNIC_MARGIN_PPM,
    RNIC_MAX_RETRANSMISSIONS,
    RNIC_RING_CAPACITY_BYTES,
    RNIC_RING_TICK_PS,
    RNIC_RING_WINDOW_PS,
    SHARED_BUFFER_BYTES,
    artifact_record,
    assert_artifacts_unchanged,
    build_dcqcn_command,
    build_goal,
    build_rnic_cn_command,
    file_sha256,
    parse_simulated_time_us,
    tag_node_flows,
    validate_completion,
    validate_scheduled_token_content,
    validate_trace_contract,
)


def make_artifact(
    *,
    source: str = "actual-vllm-accelerator-capture",
    all2all_backend: str = "deepep_high_throughput",
) -> RoutingArtifact:
    """Create a compact four-node/two-GPU fixture."""

    return RoutingArtifact.create(
        request_ids=["0"],
        request_index=[0],
        sequence_position=[0],
        source_gpu_rank=[0],
        logical_expert_ids=np.asarray([[[0, 2], [1, 3]]]),
        moe_layer_ids=[3, 7],
        expert_to_gpu_rank=[
            [2, 3, 4, 5],
            [2, 3, 6, 7],
        ],
        gpu_rank_to_node=[0, 0, 1, 1, 2, 2, 3, 3],
        dispatch_payload_bytes=16,
        combine_payload_bytes=32,
        token_ids=[17],
        phases=["prefill"],
        provenance={
            "source": source,
            "source_ownership": {
                "mode": "declared-single-source",
                "source_gpu_rank": 0,
                "scope": "all-token-rows",
            },
            "placement": {
                "semantics": ("declared-unsharded-non-replicated-static-what-if")
            },
            "communication_backend": {
                "all2all_backend": all2all_backend,
                "origin": "configured-during-capture-not-observed-descriptors",
                "traffic_projection": ("deepep-one-copy-per-destination-gpu-what-if"),
            },
            "application_payload": {"origin": "declared-cli-not-captured"},
        },
    )


def make_flow() -> list:
    """Return one tagged dispatch with full GPU queue-pair identity."""

    return tag_node_flows([NodeFlow(3, "dispatch", 0, 1, 128, 1, 1, 0, 2)])


def write_completion_fixture(
    directory: Path,
    *,
    backend: str,
    flows: list,
    seed: int = 9,
    completion_ps: int = 1500,
) -> tuple[Path, Path, Path]:
    """Write a strict completion CSV and matching HTSim audit log."""

    completion = directory / "completion.csv"
    topology = directory / "clos.topo"
    topology.write_text("fixture\n", encoding="utf-8")
    with completion.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "profile",
            "flow_id",
            "source",
            "destination",
            "tag",
            "payload_bytes",
            "start_time_ps",
            "completion_time_ps",
            "fct_ps",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for flow_id, flow in enumerate(flows, start=2):
            writer.writerow(
                {
                    "profile": "dcqcn" if backend == "dcqcn" else "rnic-cn",
                    "flow_id": flow_id,
                    "source": flow.src,
                    "destination": flow.dst,
                    "tag": flow.tag,
                    "payload_bytes": flow.byte_count,
                    "start_time_ps": 0,
                    "completion_time_ps": completion_ps,
                    "fct_ps": completion_ps,
                }
            )

    common = (
        f"profile={'dcqcn' if backend == 'dcqcn' else 'rnic-cn'} "
        f"resolved_rank_mapping=gpu-rank physical_nodes=4 "
        f"endpoint_link_bps={LINK_BPS} "
        f"max_wire_packet_bytes={MAX_WIRE_PACKET_BYTES} "
        f"data_header_bytes={DATA_HEADER_BYTES} "
        f"shared_buffer_bytes={SHARED_BUFFER_BYTES} "
        f"topology={topology.resolve()}"
    )
    if backend == "dcqcn":
        details = (
            "switch=ns-tm3 routing=flow-hashed-ecmp "
            "transport=rocev2-dcqcn recovery=go-back-n "
            "pfc=data-priority-only ecn=ns-tm3-egress-selection-red "
            f"ecmp_seed={seed} egress_buffer_bytes={DCQCN_EGRESS_BUFFER_BYTES} "
            f"ecn_kmin_bytes={DCQCN_ECN_KMIN_BYTES} "
            f"ecn_kmax_bytes={DCQCN_ECN_KMAX_BYTES} "
            f"ecn_pmax_ppm={DCQCN_ECN_PMAX_PPM} "
            f"pfc_low_bytes={DCQCN_PFC_LOW_BYTES} "
            f"pfc_high_bytes={DCQCN_PFC_HIGH_BYTES} "
            f"dcqcn_min_rate_bps={DCQCN_MIN_RATE_BPS} "
            f"silent_loss_rto_ps={DCQCN_SILENT_RTO_US * 1_000_000}"
        )
        final = (
            f"completed_flows={len(flows)} silent_rtos=0 ecn_marked_packets=0 "
            "pfc_pause_frames=0 pfc_resume_frames=0 "
            "ns_tm3_dropped_packets=0 ns_tm3_shared_pool_dropped_packets=0 "
            "ns_tm3_egress_domain_dropped_packets=0 "
            "physical_quiescence=verified"
        )
        prefix = "DCQCN"
    else:
        details = (
            "fabric=ns-tm3-clos traffic=packetized control=in-band-collective "
            "pacer=prbs rb=ring-cam "
            "recovery=deterministic-gap-nack-retransmission pfc=off ecn=off "
            f"global_seed={seed} "
            f"control_deadline_ps={RNIC_CONTROL_DEADLINE_PS} "
            f"margin_ppm={RNIC_MARGIN_PPM} "
            f"control_wire_bytes={RNIC_CONTROL_WIRE_BYTES} "
            f"ring_window_ps={RNIC_RING_WINDOW_PS} "
            f"ring_tick_ps={RNIC_RING_TICK_PS} "
            f"ring_capacity_wire_bytes={RNIC_RING_CAPACITY_BYTES} "
            f"maximum_retransmissions={RNIC_MAX_RETRANSMISSIONS}"
        )
        final = (
            "rnic_cn_late_data_packets=0 rnic_cn_gap_nacks_dispatched=0 "
            "rnic_cn_gap_nacks_received=0 "
            "rnic_cn_deterministic_retransmissions=0 "
            "rnic_cn_deterministic_retransmission_wire_bytes=0 "
            "rnic_cn_duplicate_gap_nacks_ignored=0 "
            "rnic_cn_duplicate_data_packets_ignored=0 "
            "rnic_cn_maximum_retry_attempt_observed=0 "
            "physical_quiescence=verified"
        )
        prefix = "RNIC"
    log = directory / "htsim.log"
    log.write_text(
        f"[{prefix} manifest] {common}\n"
        f"[{prefix} manifest] {details}\n"
        f"Maximum finishing time at host 1: {completion_ps // 1000}\n"
        f"[{prefix} manifest] {final}\n",
        encoding="utf-8",
    )
    return completion, log, topology


class WideEpGoalTest(unittest.TestCase):
    def test_input_artifact_hashes_are_checked_after_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input"
            path.write_text("before", encoding="utf-8")
            paths = {"input": path}
            records = {"input": artifact_record(path)}
            assert_artifacts_unchanged(paths, records)
            path.write_text("after", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "changed while"):
                assert_artifacts_unchanged(paths, records)

    def test_builds_exact_sparse_layer_dag(self) -> None:
        node_flows = [
            NodeFlow(3, "dispatch", 0, 1, 16, 1, 1, 0, 2),
            NodeFlow(3, "combine", 1, 0, 32, 1, 1, 2, 0),
            NodeFlow(7, "dispatch", 0, 3, 16, 1, 1, 0, 6),
            NodeFlow(7, "combine", 3, 0, 32, 1, 1, 6, 0),
        ]
        flows = tag_node_flows(node_flows)
        goal = build_goal(4, [3, 7], flows)

        self.assertTrue(goal.startswith("num_ranks 4\n"))
        self.assertEqual(goal.count("send "), 4)
        self.assertEqual(goal.count("recv "), 4)
        self.assertIn("send 16b to 1 tag 1", goal)
        self.assertIn("send 32b to 0 tag 2", goal)
        self.assertNotIn("calc 1000", goal)
        self.assertNotIn("calc 8000", goal)
        self.assertEqual(flows[0].connection_id, "gpu-000-to-gpu-002")

    def test_rejects_same_node_fabric_flow(self) -> None:
        flow = NodeFlow(3, "dispatch", 0, 0, 16, 1, 1)
        with self.assertRaisesRegex(ValueError, "same-node"):
            build_goal(4, [3], tag_node_flows([flow]))

    def test_goal_uses_per_gpu_not_node_wide_dependencies(self) -> None:
        flows = tag_node_flows(
            [
                NodeFlow(3, "dispatch", 0, 1, 16, 1, 1, 0, 2),
                NodeFlow(3, "dispatch", 0, 1, 16, 1, 1, 1, 3),
                NodeFlow(3, "combine", 1, 0, 16, 1, 1, 2, 0),
                NodeFlow(3, "combine", 1, 0, 16, 1, 1, 3, 1),
                NodeFlow(7, "dispatch", 0, 1, 16, 1, 1, 0, 2),
                NodeFlow(7, "combine", 1, 0, 16, 1, 1, 2, 0),
            ]
        )

        goal = build_goal(2, [3, 7], flows)
        rank_zero = goal.split("rank 0 {", 1)[1].split("}", 1)[0]

        self.assertIn("l3 requires l1", rank_zero)
        self.assertNotIn("l3 requires l2", rank_zero)
        self.assertIn("l5 requires l3", rank_zero)
        self.assertNotIn("calc ", goal)

    def test_goal_rejects_unknown_phase_zero_bytes_and_duplicate_tag(self) -> None:
        base = make_flow()[0]
        with self.assertRaisesRegex(ValueError, "unsupported.*phase"):
            build_goal(
                2,
                [3],
                [base.__class__(**{**base.__dict__, "phase": "shuffle"})],
            )
        with self.assertRaisesRegex(ValueError, "byte count"):
            build_goal(
                2,
                [3],
                [base.__class__(**{**base.__dict__, "byte_count": 0})],
            )
        with self.assertRaisesRegex(ValueError, "tags"):
            build_goal(2, [3], [base, base])

    def test_transport_commands_pin_canonical_contract(self) -> None:
        common = {
            "executable": Path("sim"),
            "goal_binary": Path("workload.bin"),
            "completion_csv": Path("completion.csv"),
            "topology": Path("clos.topo"),
            "seed": 9,
        }
        dcqcn = build_dcqcn_command(**common, state_trace_csv=Path("state.csv"))
        self.assertEqual(
            dcqcn[dcqcn.index("-max_wire_packet_bytes") + 1],
            str(MAX_WIRE_PACKET_BYTES),
        )
        self.assertEqual(
            dcqcn[dcqcn.index("-data_header_bytes") + 1],
            str(DATA_HEADER_BYTES),
        )
        self.assertEqual(
            dcqcn[dcqcn.index("-shared_buffer_bytes") + 1],
            str(SHARED_BUFFER_BYTES),
        )
        self.assertIn("-egress_buffer_bytes", dcqcn)
        self.assertIn("-state_trace_csv", dcqcn)

        rnic = build_rnic_cn_command(
            **common, nodes=64, state_trace_csv=Path("state.csv")
        )
        self.assertEqual(rnic[rnic.index("-nodes") + 1], "64")
        self.assertEqual(rnic[rnic.index("-rnic_profile") + 1], "rnic-cn")
        self.assertEqual(
            rnic[rnic.index("-rnic_max_wire_bytes") + 1],
            str(MAX_WIRE_PACKET_BYTES),
        )
        self.assertEqual(
            rnic[rnic.index("-rnic_cn_ns_tm3_buffer_bytes") + 1],
            str(SHARED_BUFFER_BYTES),
        )
        self.assertIn("-rnic_cn_max_retransmissions", rnic)
        self.assertIn("-rnic_cn_state_trace_csv", rnic)

    def test_validates_actual_trace_hash_and_physical_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "routes.npz"
            artifact = make_artifact()
            artifact.save(path)
            manifest = {
                "routing_trace": {
                    "mode": "trace-replay",
                    "path": str(path),
                    "sha256": file_sha256(path),
                }
            }
            self.assertEqual(
                validate_trace_contract(
                    manifest,
                    path.resolve(),
                    RoutingArtifact.load(path),
                    nodes=4,
                    gpus_per_node=2,
                ),
                file_sha256(path),
            )

    def test_rejects_nonactual_or_tampered_trace_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "routes.npz"
            make_artifact(source="synthetic-calibrated").save(path)
            manifest = {
                "routing_trace": {
                    "mode": "trace-replay",
                    "path": str(path),
                    "sha256": file_sha256(path),
                }
            }
            with self.assertRaisesRegex(ValueError, "actual vLLM"):
                validate_trace_contract(
                    manifest,
                    path.resolve(),
                    RoutingArtifact.load(path),
                    nodes=4,
                    gpus_per_node=2,
                )
            manifest["routing_trace"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_trace_contract(
                    manifest,
                    path.resolve(),
                    RoutingArtifact.load(path),
                    nodes=4,
                    gpus_per_node=2,
                )

    def test_rejects_implicit_non_deepep_capture_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "routes.npz"
            make_artifact(all2all_backend="allgather_reducescatter").save(path)
            manifest = {
                "routing_trace": {
                    "mode": "trace-replay",
                    "path": str(path),
                    "sha256": file_sha256(path),
                }
            }
            with self.assertRaisesRegex(ValueError, "explicit DeepEP"):
                validate_trace_contract(
                    manifest,
                    path.resolve(),
                    RoutingArtifact.load(path),
                    nodes=4,
                    gpus_per_node=2,
                )

    def test_declared_single_source_must_match_every_artifact_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "routes.npz"
            RoutingArtifact.create(
                request_ids=["0"],
                request_index=[0, 0],
                sequence_position=[0, 1],
                token_ids=[17, 18],
                phases=["prefill", "prefill"],
                source_gpu_rank=[0, 1],
                logical_expert_ids=np.asarray(
                    [
                        [[0, 2], [1, 3]],
                        [[1, 3], [0, 2]],
                    ]
                ),
                moe_layer_ids=[3, 7],
                expert_to_gpu_rank=[
                    [2, 3, 4, 5],
                    [2, 3, 6, 7],
                ],
                gpu_rank_to_node=[0, 0, 1, 1, 2, 2, 3, 3],
                dispatch_payload_bytes=16,
                combine_payload_bytes=32,
                provenance=make_artifact().provenance,
            ).save(path)
            manifest = {
                "routing_trace": {
                    "mode": "trace-replay",
                    "path": str(path),
                    "sha256": file_sha256(path),
                }
            }
            with self.assertRaisesRegex(ValueError, "does not match every"):
                validate_trace_contract(
                    manifest,
                    path.resolve(),
                    RoutingArtifact.load(path),
                    nodes=4,
                    gpus_per_node=2,
                )

    def test_scheduler_token_content_must_match_selected_contextual_row(self) -> None:
        artifact = make_artifact()
        manifest = {
            "total_num_scheduled_tokens": 1,
            "requests": [
                {
                    "request_id": "0",
                    "request_index": 0,
                    "phase": "prefill",
                    "num_computed_tokens_before": 0,
                    "num_scheduled_tokens": 1,
                    "token_ids": [17],
                }
            ],
        }
        batch = artifact.select_step(manifest)
        validate_scheduled_token_content(manifest, batch)

        manifest["requests"][0]["token_ids"] = [18]
        with self.assertRaisesRegex(ValueError, "contextual capture"):
            validate_scheduled_token_content(manifest, batch)

    def test_command_is_json_serializable_for_audit_log(self) -> None:
        command = build_dcqcn_command(
            Path("sim"),
            Path("workload.bin"),
            Path("completion.csv"),
            Path("clos.topo"),
            1,
        )
        self.assertIsInstance(json.dumps(command), str)

    def test_validates_exact_completion_for_both_backends(self) -> None:
        flows = make_flow()
        for backend in ("dcqcn", "rnic-cn"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                completion, log, topology = write_completion_fixture(
                    Path(temp), backend=backend, flows=flows
                )
                result = validate_completion(
                    flows,
                    completion,
                    log,
                    backend,
                    nodes=4,
                    seed=9,
                    topology=topology,
                )
                self.assertEqual(result["completed_flow_count"], 1)
                self.assertEqual(result["maximum_completion_time_ps"], 1500)
                self.assertEqual(result["goal_finish_time_ns"], 1)
                self.assertEqual(result["physical_quiescence"], "verified")

    def test_completion_rejects_missing_duplicate_and_wrong_profile(self) -> None:
        flows = make_flow()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            completion, log, topology = write_completion_fixture(
                directory, backend="dcqcn", flows=flows
            )
            rows = completion.read_text(encoding="utf-8").splitlines()
            completion.write_text(rows[0] + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "do not match"):
                validate_completion(
                    flows,
                    completion,
                    log,
                    "dcqcn",
                    nodes=4,
                    seed=9,
                    topology=topology,
                )

            completion.write_text("\n".join([*rows, rows[1]]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "flow_id"):
                validate_completion(
                    flows,
                    completion,
                    log,
                    "dcqcn",
                    nodes=4,
                    seed=9,
                    topology=topology,
                )

            wrong = rows[1].replace("dcqcn", "rnic-cn", 1)
            completion.write_text("\n".join([rows[0], wrong]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "profile"):
                validate_completion(
                    flows,
                    completion,
                    log,
                    "dcqcn",
                    nodes=4,
                    seed=9,
                    topology=topology,
                )

    def test_completion_rejects_nonquiescent_or_wrong_manifest_contract(self) -> None:
        flows = make_flow()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            completion, log, topology = write_completion_fixture(
                directory, backend="rnic-cn", flows=flows
            )
            text = log.read_text(encoding="utf-8")
            log.write_text(
                text.replace("physical_quiescence=verified", "physical_quiescence=no"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "quiescence"):
                validate_completion(
                    flows,
                    completion,
                    log,
                    "rnic-cn",
                    nodes=4,
                    seed=9,
                    topology=topology,
                )
            log.write_text(
                text.replace(f"global_seed={9}", "global_seed=10"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "global_seed"):
                validate_completion(
                    flows,
                    completion,
                    log,
                    "rnic-cn",
                    nodes=4,
                    seed=9,
                    topology=topology,
                )

    def test_simulated_time_uses_exact_ps_and_ns_floor(self) -> None:
        flows = make_flow()
        with tempfile.TemporaryDirectory() as temp:
            completion, log, _ = write_completion_fixture(
                Path(temp), backend="dcqcn", flows=flows, completion_ps=2000
            )
            self.assertEqual(parse_simulated_time_us(log, completion), 0.002)
            log.write_text(
                log.read_text(encoding="utf-8").replace(
                    "Maximum finishing time at host 1: 2",
                    "Maximum finishing time at host 1: 3",
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "nanosecond floor"):
                parse_simulated_time_us(log, completion)


if __name__ == "__main__":
    unittest.main()

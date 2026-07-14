"""Compact routed-token artifacts shared by vLLM and ATLAHS."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt


SCHEMA = "atlahs.routed-token-traffic"
SCHEMA_VERSION = 1
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_ARRAY_DTYPES = {
    "request_index": np.dtype(np.int32),
    "sequence_position": np.dtype(np.int64),
    "source_gpu_rank": np.dtype(np.int32),
    "logical_expert_ids": np.dtype(np.int32),
    "moe_layer_ids": np.dtype(np.int32),
    "expert_to_gpu_rank": np.dtype(np.int32),
    "gpu_rank_to_node": np.dtype(np.int32),
    "dispatch_payload_bytes": np.dtype(np.uint32),
    "combine_payload_bytes": np.dtype(np.uint32),
    "token_ids": np.dtype(np.int64),
    "phase_codes": np.dtype(np.uint8),
}
_REQUIRED_ARRAYS = frozenset(
    {
        "request_index",
        "sequence_position",
        "source_gpu_rank",
        "logical_expert_ids",
        "moe_layer_ids",
        "expert_to_gpu_rank",
        "gpu_rank_to_node",
        "dispatch_payload_bytes",
        "combine_payload_bytes",
    }
)
_OPTIONAL_ARRAYS = frozenset({"token_ids", "phase_codes"})


class RoutingArtifactError(ValueError):
    """Raised when a routing artifact or scheduler selection is invalid."""


@dataclass(frozen=True)
class RoutingBatch:
    """Exact artifact rows selected for one scheduler iteration."""

    row_indices: npt.NDArray[np.int64]
    request_index: npt.NDArray[np.int32]
    sequence_position: npt.NDArray[np.int64]
    source_gpu_rank: npt.NDArray[np.int32]
    logical_expert_ids: npt.NDArray[np.int32]
    dispatch_payload_bytes: npt.NDArray[np.uint32]
    combine_payload_bytes: npt.NDArray[np.uint32]
    token_ids: npt.NDArray[np.int64] | None = None
    phases: tuple[str, ...] | None = None

    @property
    def token_count(self) -> int:
        """Return the number of selected logical tokens."""

        return int(self.row_indices.size)


@dataclass(frozen=True)
class NodeFlow:
    """One exact GPU-pair dispatch or combine transfer aggregate."""

    layer_id: int
    phase: str
    src_node: int
    dst_node: int
    byte_count: int
    token_copies: int
    expert_assignments: int
    src_gpu_rank: int = -1
    dst_gpu_rank: int = -1

    def to_dict(self) -> dict[str, int | str]:
        """Return a JSON-serializable flow record."""

        return {
            "layer_id": self.layer_id,
            "phase": self.phase,
            "src_node": self.src_node,
            "dst_node": self.dst_node,
            "src_gpu_rank": self.src_gpu_rank,
            "dst_gpu_rank": self.dst_gpu_rank,
            "byte_count": self.byte_count,
            "token_copies": self.token_copies,
            "expert_assignments": self.expert_assignments,
        }


@dataclass(frozen=True)
class RoutingArtifact:
    """Validated routing decisions captured from a model forward pass."""

    request_index: npt.NDArray[np.int32]
    sequence_position: npt.NDArray[np.int64]
    source_gpu_rank: npt.NDArray[np.int32]
    logical_expert_ids: npt.NDArray[np.int32]
    moe_layer_ids: npt.NDArray[np.int32]
    expert_to_gpu_rank: npt.NDArray[np.int32]
    gpu_rank_to_node: npt.NDArray[np.int32]
    dispatch_payload_bytes: npt.NDArray[np.uint32]
    combine_payload_bytes: npt.NDArray[np.uint32]
    _metadata: dict[str, Any]
    token_ids: npt.NDArray[np.int64] | None = None
    _phase_codes: npt.NDArray[np.uint8] | None = None

    def __post_init__(self) -> None:
        copied_metadata = json.loads(_canonical_json(self._metadata))
        object.__setattr__(self, "_metadata", copied_metadata)
        for _, array in self._array_items():
            array.setflags(write=False)
        _validate(self)

    @classmethod
    def create(
        cls,
        *,
        request_ids: Sequence[str],
        request_index: Any,
        sequence_position: Any,
        source_gpu_rank: Any,
        logical_expert_ids: Any,
        moe_layer_ids: Any,
        expert_to_gpu_rank: Any,
        gpu_rank_to_node: Any,
        dispatch_payload_bytes: Any,
        combine_payload_bytes: Any,
        provenance: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
        token_ids: Any | None = None,
        phases: Sequence[str] | None = None,
    ) -> RoutingArtifact:
        """Create and validate an artifact from routed-token arrays.

        Payload byte counts may be scalars or arrays with the same
        ``[tokens, layers, top_k]`` shape as ``logical_expert_ids``. A 1-D
        expert placement is broadcast across layers; a 2-D placement records
        a distinct logical-expert mapping for every MoE layer.
        """

        experts = _integer_array("logical_expert_ids", logical_expert_ids, np.int32)
        if experts.ndim != 3:
            raise RoutingArtifactError(
                "logical_expert_ids must have shape [tokens, layers, top_k]"
            )
        row_count, layer_count, _ = experts.shape
        if row_count == 0 or layer_count == 0 or experts.shape[2] == 0:
            raise RoutingArtifactError(
                "routing artifacts require at least one token, layer, and expert"
            )

        placement = _integer_array("expert_to_gpu_rank", expert_to_gpu_rank, np.int32)
        if placement.ndim == 1:
            placement = np.broadcast_to(placement, (layer_count, placement.size)).copy()
        elif placement.ndim != 2 or placement.shape[0] != layer_count:
            raise RoutingArtifactError(
                "expert_to_gpu_rank must have shape [experts] or [layers, experts]"
            )

        phase_codes: npt.NDArray[np.uint8] | None = None
        phase_labels: list[str] | None = None
        if phases is not None:
            if isinstance(phases, (str, bytes)) or len(phases) != row_count:
                raise RoutingArtifactError("phases must contain one label per token")
            phase_labels = []
            label_to_code: dict[str, int] = {}
            codes = []
            for phase in phases:
                if not isinstance(phase, str) or not phase:
                    raise RoutingArtifactError("phase labels must be non-empty strings")
                if phase not in label_to_code:
                    if len(phase_labels) == 256:
                        raise RoutingArtifactError(
                            "at most 256 phase labels are supported"
                        )
                    label_to_code[phase] = len(phase_labels)
                    phase_labels.append(phase)
                codes.append(label_to_code[phase])
            phase_codes = np.asarray(codes, dtype=np.uint8)

        request_ids_list = list(request_ids)
        base_metadata: dict[str, Any] = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "request_ids": request_ids_list,
            "provenance": dict(provenance),
            "payload_semantics": {
                "dispatch": "bytes_per_token_destination_gpu_rank",
                "combine": "bytes_per_token_destination_gpu_rank",
                "deduplication": "one_activation_per_token_destination_gpu_rank",
            },
            "user": dict(metadata or {}),
        }
        if phase_labels is not None:
            base_metadata["phase_labels"] = phase_labels
        _canonical_json(base_metadata)

        arrays: dict[str, npt.NDArray[Any]] = {
            "request_index": _integer_array("request_index", request_index, np.int32),
            "sequence_position": _integer_array(
                "sequence_position", sequence_position, np.int64
            ),
            "source_gpu_rank": _integer_array(
                "source_gpu_rank", source_gpu_rank, np.int32
            ),
            "logical_expert_ids": experts,
            "moe_layer_ids": _integer_array("moe_layer_ids", moe_layer_ids, np.int32),
            "expert_to_gpu_rank": placement,
            "gpu_rank_to_node": _integer_array(
                "gpu_rank_to_node", gpu_rank_to_node, np.int32
            ),
            "dispatch_payload_bytes": _payload_array(
                "dispatch_payload_bytes", dispatch_payload_bytes, experts.shape
            ),
            "combine_payload_bytes": _payload_array(
                "combine_payload_bytes", combine_payload_bytes, experts.shape
            ),
        }
        if token_ids is not None:
            arrays["token_ids"] = _integer_array("token_ids", token_ids, np.int64)
        if phase_codes is not None:
            arrays["phase_codes"] = phase_codes

        digest = _content_sha256(base_metadata, arrays.items())
        artifact_metadata = {**base_metadata, "content_sha256": digest}
        return cls(
            request_index=arrays["request_index"],
            sequence_position=arrays["sequence_position"],
            source_gpu_rank=arrays["source_gpu_rank"],
            logical_expert_ids=arrays["logical_expert_ids"],
            moe_layer_ids=arrays["moe_layer_ids"],
            expert_to_gpu_rank=arrays["expert_to_gpu_rank"],
            gpu_rank_to_node=arrays["gpu_rank_to_node"],
            dispatch_payload_bytes=arrays["dispatch_payload_bytes"],
            combine_payload_bytes=arrays["combine_payload_bytes"],
            _metadata=artifact_metadata,
            token_ids=arrays.get("token_ids"),
            _phase_codes=arrays.get("phase_codes"),
        )

    @classmethod
    def load(cls, path: str | Path) -> RoutingArtifact:
        """Load an NPZ artifact, rejecting unknown or corrupted content."""

        artifact_path = Path(path)
        try:
            with np.load(artifact_path, allow_pickle=False) as archive:
                names = set(archive.files)
                if "metadata_json" not in names:
                    raise RoutingArtifactError("artifact is missing metadata_json")
                array_names = names - {"metadata_json"}
                if not _REQUIRED_ARRAYS.issubset(array_names):
                    missing = sorted(_REQUIRED_ARRAYS - array_names)
                    raise RoutingArtifactError(
                        f"artifact is missing arrays: {', '.join(missing)}"
                    )
                unknown = array_names - _REQUIRED_ARRAYS - _OPTIONAL_ARRAYS
                if unknown:
                    raise RoutingArtifactError(
                        "artifact contains unknown arrays: "
                        f"{', '.join(sorted(unknown))}"
                    )

                encoded_metadata = archive["metadata_json"]
                if encoded_metadata.dtype != np.uint8 or encoded_metadata.ndim != 1:
                    raise RoutingArtifactError("metadata_json must be a uint8 vector")
                try:
                    metadata = json.loads(encoded_metadata.tobytes().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise RoutingArtifactError(
                        "metadata_json is not valid UTF-8 JSON"
                    ) from error
                arrays = {
                    name: np.array(archive[name], copy=True) for name in array_names
                }
        except (OSError, ValueError) as error:
            if isinstance(error, RoutingArtifactError):
                raise
            raise RoutingArtifactError(
                f"cannot read routing artifact: {error}"
            ) from error

        return cls(
            request_index=arrays["request_index"],
            sequence_position=arrays["sequence_position"],
            source_gpu_rank=arrays["source_gpu_rank"],
            logical_expert_ids=arrays["logical_expert_ids"],
            moe_layer_ids=arrays["moe_layer_ids"],
            expert_to_gpu_rank=arrays["expert_to_gpu_rank"],
            gpu_rank_to_node=arrays["gpu_rank_to_node"],
            dispatch_payload_bytes=arrays["dispatch_payload_bytes"],
            combine_payload_bytes=arrays["combine_payload_bytes"],
            _metadata=metadata,
            token_ids=arrays.get("token_ids"),
            _phase_codes=arrays.get("phase_codes"),
        )

    def save(self, path: str | Path) -> Path:
        """Atomically write the artifact as a compressed, pickle-free NPZ."""

        artifact_path = Path(path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_bytes = _canonical_json(self._metadata).encode("utf-8")
        payload = dict(self._array_items())
        payload["metadata_json"] = np.frombuffer(metadata_bytes, dtype=np.uint8)

        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{artifact_path.name}.",
            suffix=".tmp",
            dir=artifact_path.parent,
        )
        try:
            with os.fdopen(file_descriptor, "wb") as output:
                np.savez_compressed(output, **payload)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_name, artifact_path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        return artifact_path

    @property
    def sha256(self) -> str:
        """Return the canonical content SHA-256 embedded in the artifact."""

        return str(self._metadata["content_sha256"])

    @property
    def metadata(self) -> dict[str, Any]:
        """Return an isolated copy of artifact metadata."""

        return json.loads(_canonical_json(self._metadata))

    @property
    def provenance(self) -> dict[str, Any]:
        """Return an isolated copy of capture provenance."""

        return json.loads(_canonical_json(self._metadata["provenance"]))

    @property
    def request_ids(self) -> tuple[str, ...]:
        """Return the request-index dictionary."""

        return tuple(self._metadata["request_ids"])

    @property
    def phases(self) -> tuple[str, ...] | None:
        """Decode optional per-token phase labels."""

        if self._phase_codes is None:
            return None
        labels = self._metadata["phase_labels"]
        return tuple(labels[int(code)] for code in self._phase_codes)

    def select_step(self, manifest: Mapping[str, Any]) -> RoutingBatch:
        """Select exactly the logical tokens scheduled by a vLLM step."""

        if not isinstance(manifest, Mapping):
            raise RoutingArtifactError("scheduler manifest must be a mapping")
        requests = manifest.get("requests")
        if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes)):
            raise RoutingArtifactError("scheduler manifest must contain requests")
        if not requests:
            raise RoutingArtifactError("scheduler manifest must contain requests")

        row_lookup = {
            (int(request_index), int(position)): row
            for row, (request_index, position) in enumerate(
                zip(self.request_index, self.sequence_position)
            )
        }
        request_lookup = {
            request_id: index for index, request_id in enumerate(self.request_ids)
        }
        selected: list[int] = []
        expected_phases: list[str | None] = []
        seen_requests: set[str] = set()
        seen_request_indices: set[int] = set()
        for request in requests:
            if not isinstance(request, Mapping):
                raise RoutingArtifactError("every scheduler request must be a mapping")
            request_id = request.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                raise RoutingArtifactError("request_id must be a non-empty string")
            if request_id in seen_requests:
                raise RoutingArtifactError(
                    f"scheduler request {request_id!r} appears more than once"
                )
            seen_requests.add(request_id)
            if "request_index" in request:
                request_index = _manifest_integer(request, "request_index", minimum=0)
                if request_index >= len(self.request_ids):
                    raise RoutingArtifactError(
                        f"request_index {request_index} is outside the routing "
                        "artifact request dictionary"
                    )
            else:
                # Capture and replay runs receive different vLLM-generated
                # request-ID suffixes. Direct consumers may join by an
                # identical captured ID; the executor supplies the stable
                # input-order request_index for cross-run replay.
                if request_id not in request_lookup:
                    raise RoutingArtifactError(
                        f"routing artifact does not contain request {request_id!r}; "
                        "supply its stable request_index for cross-run replay"
                    )
                request_index = request_lookup[request_id]
            if request_index in seen_request_indices:
                raise RoutingArtifactError(
                    f"artifact request_index {request_index} appears more than once"
                )
            seen_request_indices.add(request_index)
            start = _manifest_integer(request, "num_computed_tokens_before", minimum=0)
            count = _manifest_integer(request, "num_scheduled_tokens", minimum=1)
            phase = request.get("phase")
            if phase is not None and (not isinstance(phase, str) or not phase):
                raise RoutingArtifactError("request phase must be a non-empty string")
            for position in range(start, start + count):
                row = row_lookup.get((request_index, position))
                if row is None:
                    raise RoutingArtifactError(
                        "routing artifact is missing token "
                        f"{request_id!r} (artifact request_index {request_index}) "
                        f"at sequence position {position}"
                    )
                selected.append(row)
                expected_phases.append(phase)

        declared_total = _manifest_integer(
            manifest, "total_num_scheduled_tokens", minimum=1
        )
        if declared_total != len(selected):
            raise RoutingArtifactError(
                "scheduler total_num_scheduled_tokens does not equal the sum of "
                "request token counts"
            )

        row_indices = np.asarray(selected, dtype=np.int64)
        phases = self.phases
        selected_phases = (
            tuple(phases[index] for index in selected) if phases is not None else None
        )
        if selected_phases is not None:
            for actual, expected in zip(selected_phases, expected_phases):
                if expected is not None and actual != expected:
                    raise RoutingArtifactError(
                        f"captured phase {actual!r} does not match scheduler phase "
                        f"{expected!r}"
                    )
        return RoutingBatch(
            row_indices=row_indices,
            request_index=self.request_index[row_indices],
            sequence_position=self.sequence_position[row_indices],
            source_gpu_rank=self.source_gpu_rank[row_indices],
            logical_expert_ids=self.logical_expert_ids[row_indices],
            dispatch_payload_bytes=self.dispatch_payload_bytes[row_indices],
            combine_payload_bytes=self.combine_payload_bytes[row_indices],
            token_ids=(
                self.token_ids[row_indices] if self.token_ids is not None else None
            ),
            phases=selected_phases,
        )

    def build_node_flows(self, batch: RoutingBatch) -> list[NodeFlow]:
        """Aggregate exact remote traffic for a selected routing batch."""

        return build_node_flows(self, batch)

    def route_accounting(self, batch: RoutingBatch) -> dict[str, int]:
        """Count all, local, and remote assignments and destination copies."""

        _validate_batch_dimensions(self, batch)
        total_assignments = 0
        local_assignments = 0
        total_copies = 0
        local_copies = 0
        for row in range(batch.token_count):
            source_rank = int(batch.source_gpu_rank[row])
            source_node = int(self.gpu_rank_to_node[source_rank])
            for layer_index in range(self.moe_layer_ids.size):
                destination_ranks = []
                for expert_id_value in batch.logical_expert_ids[row, layer_index]:
                    expert_id = int(expert_id_value)
                    destination_rank = int(
                        self.expert_to_gpu_rank[layer_index, expert_id]
                    )
                    destination_ranks.append(destination_rank)
                    total_assignments += 1
                    if int(self.gpu_rank_to_node[destination_rank]) == source_node:
                        local_assignments += 1
                unique_destinations = set(destination_ranks)
                total_copies += len(unique_destinations)
                local_copies += sum(
                    int(self.gpu_rank_to_node[destination]) == source_node
                    for destination in unique_destinations
                )

        expected_total = (
            batch.token_count
            * int(self.moe_layer_ids.size)
            * int(batch.logical_expert_ids.shape[2])
        )
        if total_assignments != expected_total:
            raise RoutingArtifactError(
                "route accounting does not equal tokens x MoE layers x top-k"
            )
        return {
            "total_expert_assignments": total_assignments,
            "local_expert_assignments": local_assignments,
            "remote_expert_assignments": total_assignments - local_assignments,
            "total_destination_copies": total_copies,
            "local_destination_copies": local_copies,
            "remote_destination_copies": total_copies - local_copies,
        }

    def _array_items(self) -> list[tuple[str, npt.NDArray[Any]]]:
        arrays: list[tuple[str, npt.NDArray[Any]]] = [
            ("request_index", self.request_index),
            ("sequence_position", self.sequence_position),
            ("source_gpu_rank", self.source_gpu_rank),
            ("logical_expert_ids", self.logical_expert_ids),
            ("moe_layer_ids", self.moe_layer_ids),
            ("expert_to_gpu_rank", self.expert_to_gpu_rank),
            ("gpu_rank_to_node", self.gpu_rank_to_node),
            ("dispatch_payload_bytes", self.dispatch_payload_bytes),
            ("combine_payload_bytes", self.combine_payload_bytes),
        ]
        if self.token_ids is not None:
            arrays.append(("token_ids", self.token_ids))
        if self._phase_codes is not None:
            arrays.append(("phase_codes", self._phase_codes))
        return arrays


def build_node_flows(artifact: RoutingArtifact, batch: RoutingBatch) -> list[NodeFlow]:
    """Aggregate remote routed-token traffic with DeepEP rank deduplication."""

    _validate_batch_dimensions(artifact, batch)
    aggregates: dict[tuple[int, str, int, int], list[int]] = {}
    for row in range(batch.token_count):
        source_gpu_rank = int(batch.source_gpu_rank[row])
        if source_gpu_rank < 0 or source_gpu_rank >= artifact.gpu_rank_to_node.size:
            raise RoutingArtifactError(
                "routing batch contains an invalid source GPU rank"
            )
        source_node = int(artifact.gpu_rank_to_node[source_gpu_rank])
        for layer_index, layer_id_value in enumerate(artifact.moe_layer_ids):
            destinations: dict[int, list[int]] = {}
            for slot, expert_id_value in enumerate(
                batch.logical_expert_ids[row, layer_index]
            ):
                expert_id = int(expert_id_value)
                if expert_id < 0 or expert_id >= artifact.expert_to_gpu_rank.shape[1]:
                    raise RoutingArtifactError(
                        "routing batch contains an invalid logical expert ID"
                    )
                destination_gpu_rank = int(
                    artifact.expert_to_gpu_rank[layer_index, expert_id]
                )
                destinations.setdefault(destination_gpu_rank, []).append(slot)

            for destination_gpu_rank, slots in destinations.items():
                destination_node = int(artifact.gpu_rank_to_node[destination_gpu_rank])
                if destination_node == source_node:
                    continue
                dispatch_values = {
                    int(batch.dispatch_payload_bytes[row, layer_index, slot])
                    for slot in slots
                }
                combine_values = {
                    int(batch.combine_payload_bytes[row, layer_index, slot])
                    for slot in slots
                }
                if len(dispatch_values) != 1 or len(combine_values) != 1:
                    raise RoutingArtifactError(
                        "assignments deduplicated to one destination GPU rank must "
                        "have identical payload byte counts"
                    )
                layer_id = int(layer_id_value)
                _add_flow(
                    aggregates,
                    (
                        layer_id,
                        "dispatch",
                        source_gpu_rank,
                        destination_gpu_rank,
                    ),
                    dispatch_values.pop(),
                    len(slots),
                )
                _add_flow(
                    aggregates,
                    (
                        layer_id,
                        "combine",
                        destination_gpu_rank,
                        source_gpu_rank,
                    ),
                    combine_values.pop(),
                    len(slots),
                )

    phase_order = {"dispatch": 0, "combine": 1}
    return [
        NodeFlow(
            layer_id=key[0],
            phase=key[1],
            src_node=int(artifact.gpu_rank_to_node[key[2]]),
            dst_node=int(artifact.gpu_rank_to_node[key[3]]),
            byte_count=value[0],
            token_copies=value[1],
            expert_assignments=value[2],
            src_gpu_rank=key[2],
            dst_gpu_rank=key[3],
        )
        for key, value in sorted(
            aggregates.items(),
            key=lambda item: (
                item[0][0],
                phase_order[item[0][1]],
                item[0][2],
                item[0][3],
            ),
        )
    ]


def _validate_batch_dimensions(artifact: RoutingArtifact, batch: RoutingBatch) -> None:
    """Validate the common dimensions used by accounting and flow emission."""

    expected_shape = batch.logical_expert_ids.shape
    if (
        len(expected_shape) != 3
        or expected_shape[0] != batch.token_count
        or expected_shape[1:] != artifact.logical_expert_ids.shape[1:]
        or batch.source_gpu_rank.shape != (batch.token_count,)
    ):
        raise RoutingArtifactError("routing batch does not match artifact dimensions")
    for name, payload in (
        ("dispatch", batch.dispatch_payload_bytes),
        ("combine", batch.combine_payload_bytes),
    ):
        if payload.shape != expected_shape:
            raise RoutingArtifactError(
                f"{name} payload shape does not match routing assignments"
            )


def _add_flow(
    aggregates: dict[tuple[int, str, int, int], list[int]],
    key: tuple[int, str, int, int],
    byte_count: int,
    expert_assignments: int,
) -> None:
    aggregate = aggregates.setdefault(key, [0, 0, 0])
    aggregate[0] += byte_count
    aggregate[1] += 1
    aggregate[2] += expert_assignments


def _validate(artifact: RoutingArtifact) -> None:
    arrays = dict(artifact._array_items())
    for name, array in arrays.items():
        if not isinstance(array, np.ndarray):
            raise RoutingArtifactError(f"{name} must be a NumPy array")
        if array.dtype != _ARRAY_DTYPES[name]:
            raise RoutingArtifactError(
                f"{name} must have dtype {_ARRAY_DTYPES[name]}, got {array.dtype}"
            )

    metadata = artifact._metadata
    if not isinstance(metadata, dict):
        raise RoutingArtifactError("artifact metadata must be a JSON object")
    required_metadata = {
        "schema",
        "schema_version",
        "request_ids",
        "provenance",
        "payload_semantics",
        "user",
        "content_sha256",
    }
    allowed_metadata = required_metadata | {"phase_labels"}
    if set(metadata) - allowed_metadata or not required_metadata.issubset(metadata):
        raise RoutingArtifactError("artifact metadata fields do not match schema v1")
    if (
        metadata["schema"] != SCHEMA
        or isinstance(metadata["schema_version"], bool)
        or metadata["schema_version"] != SCHEMA_VERSION
    ):
        raise RoutingArtifactError("unsupported routing artifact schema")
    request_ids = metadata["request_ids"]
    if (
        not isinstance(request_ids, list)
        or not request_ids
        or any(not isinstance(value, str) or not value for value in request_ids)
        or len(set(request_ids)) != len(request_ids)
    ):
        raise RoutingArtifactError("request_ids must be unique non-empty strings")
    if not isinstance(metadata["provenance"], dict):
        raise RoutingArtifactError("provenance must be a JSON object")
    if not isinstance(metadata["user"], dict):
        raise RoutingArtifactError("user metadata must be a JSON object")
    expected_semantics = {
        "dispatch": "bytes_per_token_destination_gpu_rank",
        "combine": "bytes_per_token_destination_gpu_rank",
        "deduplication": "one_activation_per_token_destination_gpu_rank",
    }
    if metadata["payload_semantics"] != expected_semantics:
        raise RoutingArtifactError("unsupported payload semantics")

    digest = metadata["content_sha256"]
    if not isinstance(digest, str) or _SHA256_PATTERN.fullmatch(digest) is None:
        raise RoutingArtifactError("content_sha256 is not a SHA-256 hex digest")
    unhashed_metadata = dict(metadata)
    del unhashed_metadata["content_sha256"]
    actual_digest = _content_sha256(unhashed_metadata, artifact._array_items())
    if actual_digest != digest:
        raise RoutingArtifactError("routing artifact SHA-256 verification failed")

    rows = artifact.request_index.size
    shape = artifact.logical_expert_ids.shape
    if rows == 0 or artifact.request_index.ndim != 1:
        raise RoutingArtifactError("request_index must be a non-empty vector")
    for name, array in (
        ("sequence_position", artifact.sequence_position),
        ("source_gpu_rank", artifact.source_gpu_rank),
    ):
        if array.shape != (rows,):
            raise RoutingArtifactError(f"{name} must contain one value per token")
    if len(shape) != 3 or shape[0] != rows or shape[1] == 0 or shape[2] == 0:
        raise RoutingArtifactError(
            "logical_expert_ids must have shape [tokens, layers, top_k]"
        )
    if artifact.moe_layer_ids.shape != (shape[1],):
        raise RoutingArtifactError("moe_layer_ids must contain one ID per layer")
    if artifact.expert_to_gpu_rank.ndim != 2 or (
        artifact.expert_to_gpu_rank.shape[0] != shape[1]
    ):
        raise RoutingArtifactError(
            "expert_to_gpu_rank must have shape [layers, experts]"
        )
    if artifact.expert_to_gpu_rank.shape[1] == 0:
        raise RoutingArtifactError("expert placement cannot be empty")
    if artifact.gpu_rank_to_node.ndim != 1 or artifact.gpu_rank_to_node.size == 0:
        raise RoutingArtifactError("gpu_rank_to_node must be a non-empty vector")
    for name, payload in (
        ("dispatch_payload_bytes", artifact.dispatch_payload_bytes),
        ("combine_payload_bytes", artifact.combine_payload_bytes),
    ):
        if payload.shape != shape or np.any(payload == 0):
            raise RoutingArtifactError(
                f"{name} must be positive with the routing assignment shape"
            )
    if artifact.token_ids is not None and (
        artifact.token_ids.shape != (rows,) or np.any(artifact.token_ids < 0)
    ):
        raise RoutingArtifactError("token_ids must be non-negative with one per row")

    if artifact._phase_codes is None:
        if "phase_labels" in metadata:
            raise RoutingArtifactError("phase_labels require phase_codes")
    else:
        labels = metadata.get("phase_labels")
        if (
            artifact._phase_codes.shape != (rows,)
            or not isinstance(labels, list)
            or not labels
            or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)
            or int(artifact._phase_codes.max()) >= len(labels)
        ):
            raise RoutingArtifactError("phase labels and codes are inconsistent")

    if np.any(artifact.request_index < 0) or np.any(
        artifact.request_index >= len(request_ids)
    ):
        raise RoutingArtifactError("request_index contains an unknown request")
    if np.any(artifact.sequence_position < 0):
        raise RoutingArtifactError("sequence_position cannot be negative")
    if np.any(artifact.source_gpu_rank < 0) or np.any(
        artifact.source_gpu_rank >= artifact.gpu_rank_to_node.size
    ):
        raise RoutingArtifactError("source_gpu_rank contains an unknown GPU rank")
    if np.any(artifact.gpu_rank_to_node < 0):
        raise RoutingArtifactError("gpu_rank_to_node cannot contain negative nodes")
    if np.any(artifact.expert_to_gpu_rank < 0) or np.any(
        artifact.expert_to_gpu_rank >= artifact.gpu_rank_to_node.size
    ):
        raise RoutingArtifactError("expert placement contains an unknown GPU rank")
    if np.any(artifact.logical_expert_ids < 0) or np.any(
        artifact.logical_expert_ids >= artifact.expert_to_gpu_rank.shape[1]
    ):
        raise RoutingArtifactError("logical_expert_ids contains an unknown expert")
    if shape[2] > 1 and np.any(
        np.diff(np.sort(artifact.logical_expert_ids, axis=2), axis=2) == 0
    ):
        raise RoutingArtifactError(
            "logical_expert_ids top-k choices must be unique per token and layer"
        )
    if np.any(artifact.moe_layer_ids < 0) or np.any(
        np.diff(artifact.moe_layer_ids.astype(np.int64)) <= 0
    ):
        raise RoutingArtifactError("moe_layer_ids must be non-negative and increasing")

    identities = np.rec.fromarrays(
        [artifact.request_index, artifact.sequence_position],
        names=("request", "position"),
    )
    if np.unique(identities).size != rows:
        raise RoutingArtifactError(
            "request_index and sequence_position must identify unique token rows"
        )


def _integer_array(name: str, value: Any, dtype: Any) -> npt.NDArray[Any]:
    array = np.asarray(value)
    target = np.dtype(dtype)
    if not np.issubdtype(array.dtype, np.integer) or np.issubdtype(
        array.dtype, np.bool_
    ):
        raise RoutingArtifactError(f"{name} must contain integers")
    if array.size:
        limits = np.iinfo(target)
        minimum = int(array.min())
        maximum = int(array.max())
        if minimum < limits.min or maximum > limits.max:
            raise RoutingArtifactError(f"{name} does not fit dtype {target}")
    return np.ascontiguousarray(array, dtype=target)


def _payload_array(
    name: str, value: Any, shape: tuple[int, int, int]
) -> npt.NDArray[np.uint32]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        limits = np.iinfo(np.uint32)
        if value <= 0 or value > limits.max:
            raise RoutingArtifactError(f"{name} scalar must fit positive uint32")
        return np.full(shape, value, dtype=np.uint32)
    payload = _integer_array(name, value, np.uint32)
    if payload.shape != shape:
        raise RoutingArtifactError(f"{name} must be scalar or have shape {shape}")
    return payload


def _manifest_integer(mapping: Mapping[str, Any], name: str, *, minimum: int) -> int:
    value = mapping.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise RoutingArtifactError(f"scheduler field {name} must be an integer")
    result = int(value)
    if result < minimum:
        raise RoutingArtifactError(f"scheduler field {name} must be at least {minimum}")
    return result


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise RoutingArtifactError(
            f"metadata is not JSON serializable: {error}"
        ) from error


def _content_sha256(
    metadata: Mapping[str, Any],
    arrays: Any,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"ATLAHS_ROUTING_ARTIFACT\0")
    digest.update(_canonical_json(metadata).encode("utf-8"))
    for name, array in sorted(arrays, key=lambda item: item[0]):
        contiguous = np.ascontiguousarray(array)
        digest.update(b"\0")
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(",".join(str(size) for size in contiguous.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


__all__ = [
    "NodeFlow",
    "RoutingArtifact",
    "RoutingArtifactError",
    "RoutingBatch",
    "build_node_flows",
]

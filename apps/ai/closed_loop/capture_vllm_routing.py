"""Capture real vLLM MoE routes for replay by ATLAHS.

This command runs a model forward pass on accelerators.  It is deliberately
separate from the no-hardware closed-loop executor: a token ID alone does not
determine its experts because routing depends on contextual hidden states.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


SOURCE_OWNERSHIP = "declared-single-source"
PLACEMENT_SEMANTICS = "declared-unsharded-non-replicated-static-what-if"
DEEPEP_ALL2ALL_BACKENDS = (
    "deepep_high_throughput",
    "deepep_low_latency",
    "deepep_v2",
)


class CaptureError(RuntimeError):
    """Raised when an exact routing artifact cannot be produced."""


@dataclass(frozen=True)
class CapturedRoutes:
    """Per-token routing rows returned by the public vLLM API."""

    request_ids: list[str]
    request_index: np.ndarray
    sequence_position: np.ndarray
    token_ids: np.ndarray
    phases: list[str]
    source_gpu_rank: np.ndarray
    logical_expert_ids: np.ndarray


@dataclass(frozen=True)
class Placement:
    """Static logical-expert placement used to resolve destinations."""

    expert_to_gpu_rank: np.ndarray
    gpu_rank_to_node: np.ndarray
    provenance: dict[str, Any]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def parse_int_list(value: str, *, name: str) -> list[int]:
    """Parse a nonempty comma-separated integer list."""

    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise CaptureError(f"{name} must be a comma-separated integer list") from error
    if not values:
        raise CaptureError(f"{name} must not be empty")
    return values


def _num_experts(config: Any) -> int:
    for name in ("num_experts", "n_routed_experts", "num_local_experts"):
        value = getattr(config, name, None)
        if value is not None:
            count = int(value)
            if count > 0:
                return count
    raise CaptureError(
        "the model config has no routed experts; use an MoE model, not a dense model"
    )


def resolve_moe_layer_ids(config: Any, explicit: str | None) -> tuple[list[int], str]:
    """Resolve hidden-layer IDs that actually contain routed experts.

    The automatic cases use unambiguous Hugging Face layout metadata.  An
    explicit list is required when a model family does not expose such data.
    """

    num_layers = int(getattr(config, "num_hidden_layers", 0))
    if num_layers <= 0:
        raise CaptureError("model config has no positive num_hidden_layers")

    if explicit is not None:
        layer_ids = parse_int_list(explicit, name="--moe-layer-ids")
        if len(set(layer_ids)) != len(layer_ids):
            raise CaptureError("--moe-layer-ids contains duplicate layer IDs")
        if layer_ids != sorted(layer_ids):
            raise CaptureError("--moe-layer-ids must be sorted")
        if layer_ids[0] < 0 or layer_ids[-1] >= num_layers:
            raise CaptureError(
                f"--moe-layer-ids must be in [0, {num_layers}), got {layer_ids}"
            )
        return layer_ids, "explicit"

    _num_experts(config)
    mlp_layer_types = getattr(config, "mlp_layer_types", None)
    if mlp_layer_types is not None:
        if len(mlp_layer_types) != num_layers:
            raise CaptureError(
                "mlp_layer_types length does not match num_hidden_layers; pass "
                "--moe-layer-ids explicitly"
            )
        normalized = [str(value).lower() for value in mlp_layer_types]
        sparse = {"sparse", "moe", "routed", "experts"}
        dense = {"dense", "mlp"}
        unknown = sorted(set(normalized) - sparse - dense)
        if unknown:
            raise CaptureError(
                f"unknown mlp_layer_types values {unknown}; pass "
                "--moe-layer-ids explicitly"
            )
        result = [index for index, value in enumerate(normalized) if value in sparse]
        if not result:
            raise CaptureError("mlp_layer_types describes no MoE layers")
        return result, "config.mlp_layer_types"

    frequency = getattr(config, "moe_layer_freq", None)
    if isinstance(frequency, (list, tuple)):
        if len(frequency) != num_layers:
            raise CaptureError(
                "moe_layer_freq length does not match num_hidden_layers; pass "
                "--moe-layer-ids explicitly"
            )
        result = [index for index, enabled in enumerate(frequency) if enabled]
        if not result:
            raise CaptureError("moe_layer_freq describes no MoE layers")
        return result, "config.moe_layer_freq"

    first_dense = getattr(config, "first_k_dense_replace", None)
    if first_dense is not None and (frequency is None or int(frequency) == 1):
        result = list(range(int(first_dense), num_layers))
        if not result:
            raise CaptureError("first_k_dense_replace leaves no MoE layers")
        return result, "config.first_k_dense_replace"

    sparse_step = getattr(config, "decoder_sparse_step", None)
    if sparse_step is not None:
        step = int(sparse_step)
        if step <= 0:
            raise CaptureError("decoder_sparse_step must be positive")
        dense_layers = set(getattr(config, "mlp_only_layers", []) or [])
        result = [
            index
            for index in range(num_layers)
            if index not in dense_layers and (index + 1) % step == 0
        ]
        if not result:
            raise CaptureError("decoder_sparse_step describes no MoE layers")
        return result, "config.decoder_sparse_step"

    architectures = set(getattr(config, "architectures", []) or [])
    all_moe_architectures = {
        "MixtralForCausalLM",
        "Qwen3MoeForCausalLM",
    }
    if architectures & all_moe_architectures:
        return list(range(num_layers)), "known-all-moe-architecture"

    raise CaptureError(
        "cannot derive the model's MoE layer layout without guessing; pass "
        "--moe-layer-ids explicitly"
    )


def linear_no_eplb_placement(num_experts: int, gpu_ranks: Sequence[int]) -> np.ndarray:
    """Match vLLM's default contiguous expert placement with EPLB disabled."""

    if num_experts <= 0:
        raise CaptureError("num_experts must be positive")
    if not gpu_ranks:
        raise CaptureError("the no-EPLB GPU rank list must not be empty")
    if min(gpu_ranks) < 0 or len(set(gpu_ranks)) != len(gpu_ranks):
        raise CaptureError("no-EPLB GPU ranks must be unique and nonnegative")

    base, remainder = divmod(num_experts, len(gpu_ranks))
    placement: list[int] = []
    for index, gpu_rank in enumerate(gpu_ranks):
        count = base + int(index < remainder)
        placement.extend([gpu_rank] * count)
    return np.asarray(placement, dtype=np.int64)


def _normalize_expert_placement(
    value: Any, *, moe_layer_ids: Sequence[int], num_experts: int
) -> np.ndarray:
    if isinstance(value, dict):
        missing = [layer for layer in moe_layer_ids if str(layer) not in value]
        if missing:
            raise CaptureError(
                f"placement is missing expert maps for MoE layers {missing}"
            )
        value = [value[str(layer)] for layer in moe_layer_ids]

    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise CaptureError("expert-to-GPU placement is not rectangular") from error
    if not np.issubdtype(array.dtype, np.integer):
        raise CaptureError("expert-to-GPU placement must contain only integers")
    array = array.astype(np.int64, copy=False)
    if array.ndim == 1:
        if array.shape != (num_experts,):
            raise CaptureError(
                "one-dimensional expert placement must have "
                f"{num_experts} entries, got {array.shape}"
            )
        array = np.broadcast_to(array, (len(moe_layer_ids), num_experts)).copy()
    elif array.shape != (len(moe_layer_ids), num_experts):
        raise CaptureError(
            "per-layer expert placement must have shape "
            f"({len(moe_layer_ids)}, {num_experts}), got {array.shape}"
        )
    if array.size == 0 or int(array.min()) < 0:
        raise CaptureError("expert-to-GPU placement contains a negative rank")
    return array


def _normalize_gpu_rank_to_node(value: Any, used_ranks: set[int]) -> np.ndarray:
    if isinstance(value, dict):
        converted = {int(key): int(node) for key, node in value.items()}
        if not converted:
            raise CaptureError("gpu_rank_to_node must not be empty")
        if set(converted) != set(range(max(converted) + 1)):
            raise CaptureError(
                "gpu_rank_to_node object keys must densely cover ranks 0..max"
            )
        value = [converted[index] for index in range(max(converted) + 1)]
    array = np.asarray(value)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise CaptureError("gpu_rank_to_node must be a one-dimensional integer map")
    array = array.astype(np.int64, copy=False)
    if array.size == 0 or int(array.min()) < 0:
        raise CaptureError("gpu_rank_to_node must contain nonnegative node IDs")
    missing = sorted(rank for rank in used_ranks if rank >= array.size)
    if missing:
        raise CaptureError(f"gpu_rank_to_node does not cover GPU ranks {missing}")
    return array


def load_placement(
    args: argparse.Namespace,
    *,
    num_experts: int,
    moe_layer_ids: Sequence[int],
) -> Placement:
    """Load an explicit placement or construct the declared no-EPLB mapping."""

    if args.placement is not None:
        try:
            document = json.loads(args.placement.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            message = f"cannot read placement {args.placement}: {error}"
            raise CaptureError(message) from error
        if not isinstance(document, dict):
            raise CaptureError("placement JSON must be an object")
        raw_experts = document.get("expert_to_gpu_rank", document.get("expert_to_gpu"))
        if raw_experts is None:
            raise CaptureError(
                "placement JSON needs expert_to_gpu_rank or expert_to_gpu"
            )
        expert_to_gpu = _normalize_expert_placement(
            raw_experts,
            moe_layer_ids=moe_layer_ids,
            num_experts=num_experts,
        )
        rank_to_node_value = document.get("gpu_rank_to_node")
        placement_provenance = {
            "mode": "explicit-static",
            "path": str(args.placement.resolve()),
            "placement_epoch": document.get("placement_epoch"),
        }
    else:
        gpu_ranks = parse_int_list(
            args.no_eplb_linear_placement,
            name="--no-eplb-linear-placement",
        )
        if len(gpu_ranks) != args.tensor_parallel_size:
            raise CaptureError(
                "--no-eplb-linear-placement must list exactly "
                f"--tensor-parallel-size={args.tensor_parallel_size} GPU ranks"
            )
        if args.source_gpu_rank not in gpu_ranks:
            raise CaptureError(
                "--source-gpu-rank must be listed in --no-eplb-linear-placement"
            )
        one_layer = linear_no_eplb_placement(num_experts, gpu_ranks)
        expert_to_gpu = np.broadcast_to(
            one_layer, (len(moe_layer_ids), num_experts)
        ).copy()
        rank_to_node_value = None
        placement_provenance = {
            "mode": "vllm-linear-no-eplb",
            "gpu_ranks": gpu_ranks,
        }

    used_ranks = set(int(rank) for rank in np.unique(expert_to_gpu))
    used_ranks.add(args.source_gpu_rank)
    if args.gpu_rank_to_node is not None:
        rank_to_node_value = parse_int_list(
            args.gpu_rank_to_node, name="--gpu-rank-to-node"
        )
    if rank_to_node_value is None:
        if args.gpus_per_node is None:
            raise CaptureError(
                "provide gpu_rank_to_node in the placement JSON, "
                "--gpu-rank-to-node, or --gpus-per-node"
            )
        rank_to_node_value = [
            rank // args.gpus_per_node for rank in range(max(used_ranks) + 1)
        ]
    rank_to_node = _normalize_gpu_rank_to_node(rank_to_node_value, used_ranks)
    placement_provenance["gpu_rank_to_node"] = rank_to_node.tolist()
    return Placement(expert_to_gpu, rank_to_node, placement_provenance)


def collect_routes(outputs: Sequence[Any], *, source_gpu_rank: int) -> CapturedRoutes:
    """Convert CompletionOutput routing tensors into exact token rows."""

    request_ids: list[str] = []
    request_indices: list[int] = []
    sequence_positions: list[int] = []
    token_ids: list[int] = []
    phases: list[str] = []
    route_arrays: list[np.ndarray] = []

    for request_index, output in enumerate(outputs):
        request_id = str(output.request_id)
        if request_id in request_ids:
            raise CaptureError(f"vLLM returned duplicate request ID {request_id!r}")
        request_ids.append(request_id)
        completions = list(output.outputs)
        if len(completions) != 1:
            raise CaptureError(
                "routing capture requires exactly one completion per request"
            )
        completion = completions[0]
        if completion.routed_experts is None:
            raise CaptureError(
                f"request {output.request_id!r} returned no routed_experts; "
                "verify that the model is MoE and "
                "enable_return_routed_experts is supported"
            )
        routes = np.asarray(completion.routed_experts)
        if routes.ndim != 3:
            raise CaptureError(
                "routed_experts must have shape [tokens, layers, top_k], got "
                f"{routes.shape}"
            )

        prompt_ids = list(output.prompt_token_ids or [])
        generated_ids = list(completion.token_ids)
        processed_ids = prompt_ids + generated_ids[:-1]
        if routes.shape[0] != len(processed_ids):
            raise CaptureError(
                f"request {output.request_id!r} has {routes.shape[0]} routing "
                f"rows but {len(processed_ids)} processed token IDs"
            )

        route_arrays.append(routes)
        for position, token_id in enumerate(processed_ids):
            request_indices.append(request_index)
            sequence_positions.append(position)
            token_ids.append(int(token_id))
            phases.append("prefill" if position < len(prompt_ids) else "decode")

    if not route_arrays:
        raise CaptureError("vLLM returned no request outputs")
    logical_expert_ids = np.concatenate(route_arrays, axis=0).astype(
        np.int64, copy=False
    )
    row_count = logical_expert_ids.shape[0]
    return CapturedRoutes(
        request_ids=request_ids,
        request_index=np.asarray(request_indices, dtype=np.int64),
        sequence_position=np.asarray(sequence_positions, dtype=np.int64),
        token_ids=np.asarray(token_ids, dtype=np.int64),
        phases=phases,
        source_gpu_rank=np.full(row_count, source_gpu_rank, dtype=np.int64),
        logical_expert_ids=logical_expert_ids,
    )


def validate_selected_routes(
    selected: np.ndarray, *, num_experts: int, moe_layer_ids: Sequence[int]
) -> None:
    """Reject invalid or non-MoE route rows before artifact creation."""

    if selected.ndim != 3 or selected.shape[1] != len(moe_layer_ids):
        raise CaptureError(
            "selected routes must have shape [tokens, MoE layers, top-k]"
        )
    if selected.size == 0:
        raise CaptureError("capture contains no routed expert assignments")
    minimum = int(selected.min())
    maximum = int(selected.max())
    if minimum < 0 or maximum >= num_experts:
        raise CaptureError(
            f"captured expert IDs must be in [0, {num_experts}), got "
            f"[{minimum}, {maximum}]"
        )
    if selected.shape[2] <= 1:
        return

    sorted_experts = np.sort(selected, axis=2)
    duplicate_locations = np.argwhere(np.diff(sorted_experts, axis=2) == 0)
    if duplicate_locations.size == 0:
        return
    row, layer_index, slot = (int(value) for value in duplicate_locations[0])
    expert_id = int(sorted_experts[row, layer_index, slot])
    layer_id = int(moe_layer_ids[layer_index])
    raise CaptureError(
        "captured top-k contains duplicate expert "
        f"{expert_id} at token row {row}, hidden layer {layer_id}; this can "
        "indicate that a dense layer was selected as an MoE layer"
    )


def load_prompts(args: argparse.Namespace) -> list[str]:
    if args.prompt is not None:
        return list(args.prompt)
    try:
        text = args.prompts_file.read_text(encoding="utf-8")
    except OSError as error:
        raise CaptureError(f"cannot read prompts file: {error}") from error
    if args.prompts_file.suffix.lower() == ".json":
        try:
            prompts = json.loads(text)
        except json.JSONDecodeError as error:
            raise CaptureError(f"invalid prompts JSON: {error}") from error
        if not isinstance(prompts, list) or not all(
            isinstance(prompt, str) for prompt in prompts
        ):
            raise CaptureError("prompts JSON must be a list of strings")
    else:
        prompts = [line for line in text.splitlines() if line]
    if not prompts:
        raise CaptureError("at least one nonempty prompt is required")
    return prompts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Placement JSON accepts expert_to_gpu_rank as either [experts], "
            "[moe_layers, experts], or an object keyed by hidden-layer ID. "
            "It should also contain gpu_rank_to_node unless a CLI topology "
            "mapping is supplied. Dynamic EPLB replicas are not inferred by "
            "CompletionOutput and are intentionally unsupported."
        ),
    )
    parser.add_argument("--model", required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", action="append")
    prompts.add_argument("--prompts-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-new-tokens",
        type=_positive_int,
        default=1,
        help=(
            "sampled tokens; routes cover the prompt and all but the last "
            "sampled token, so use at least 2 to capture decode"
        ),
    )
    parser.add_argument("--max-model-len", type=_positive_int)
    parser.add_argument("--tensor-parallel-size", type=_positive_int, default=1)
    parser.add_argument(
        "--all2all-backend",
        required=True,
        choices=DEEPEP_ALL2ALL_BACKENDS,
        help=(
            "explicit DeepEP backend used during route capture; logical routes "
            "still do not expose physical per-peer descriptors"
        ),
    )
    parser.add_argument(
        "--source-gpu-rank",
        type=_nonnegative_int,
        required=True,
        help=(
            "explicit origin rank for every captured row; CompletionOutput "
            "does not report a physical source rank"
        ),
    )
    parser.add_argument(
        "--moe-layer-ids",
        help="sorted hidden-layer IDs; omit only when config metadata is exact",
    )
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument(
        "--placement",
        type=Path,
        help="explicit static expert-to-GPU placement JSON",
    )
    placement.add_argument(
        "--no-eplb-linear-placement",
        metavar="GPU_RANKS",
        help=(
            "comma-separated ranks using vLLM's contiguous linear placement; "
            "declares that EPLB is disabled"
        ),
    )
    parser.add_argument(
        "--gpu-rank-to-node",
        help="comma-separated node IDs indexed by global GPU rank",
    )
    parser.add_argument(
        "--gpus-per-node",
        type=_positive_int,
        help="derive node as global_gpu_rank // gpus_per_node",
    )
    parser.add_argument(
        "--dispatch-payload-bytes",
        type=_positive_int,
        required=True,
        help="application payload per token-to-destination-GPU dispatch",
    )
    parser.add_argument(
        "--combine-payload-bytes",
        type=_positive_int,
        required=True,
        help="application payload per destination-GPU-to-token combine",
    )
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization")
    parser.add_argument("--revision")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--show-progress", action="store_true")
    return parser


def run_capture(args: argparse.Namespace) -> Path:
    """Run real inference and write a route artifact for ATLAHS."""

    prompts = load_prompts(args)
    print(
        "capture_vllm_routing runs real model forwards on accelerators; "
        "it is not the no-hardware traffic generator.",
        file=sys.stderr,
    )

    try:
        import vllm
        from vllm import LLM, SamplingParams
    except ImportError as error:
        raise CaptureError(
            "vLLM is not importable; install the checked-out vLLM submodule "
            "in an accelerator environment"
        ) from error

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "enable_return_routed_experts": True,
        "enable_expert_parallel": True,
        "enable_eplb": False,
        "all2all_backend": args.all2all_backend,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "trust_remote_code": args.trust_remote_code,
        "enforce_eager": args.enforce_eager,
    }
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len
    if args.quantization is not None:
        llm_kwargs["quantization"] = args.quantization
    if args.revision is not None:
        llm_kwargs["revision"] = args.revision

    llm = LLM(**llm_kwargs)
    config = llm.model_config.hf_text_config
    num_experts = _num_experts(config)
    moe_layer_ids, layer_id_source = resolve_moe_layer_ids(config, args.moe_layer_ids)
    placement = load_placement(
        args,
        num_experts=num_experts,
        moe_layer_ids=moe_layer_ids,
    )

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        ignore_eos=args.ignore_eos,
    )
    outputs = llm.generate(prompts, sampling, use_tqdm=args.show_progress)
    captured = collect_routes(outputs, source_gpu_rank=args.source_gpu_rank)
    num_hidden_layers = int(config.num_hidden_layers)
    if captured.logical_expert_ids.shape[1] != num_hidden_layers:
        raise CaptureError(
            "routed_experts layer axis does not match model config: "
            f"{captured.logical_expert_ids.shape[1]} != {num_hidden_layers}"
        )
    selected = captured.logical_expert_ids[:, moe_layer_ids, :]
    validate_selected_routes(
        selected, num_experts=num_experts, moe_layer_ids=moe_layer_ids
    )

    try:
        from apps.ai.closed_loop.routing_artifact import (
            RoutingArtifact,
            RoutingArtifactError,
        )
    except ImportError as error:
        raise CaptureError(
            "routing_artifact module is unavailable; the capture needs "
            "RoutingArtifact.create(...).save(path)"
        ) from error

    timestamp = datetime.now(timezone.utc).isoformat()
    placement_provenance = {
        **placement.provenance,
        "semantics": PLACEMENT_SEMANTICS,
    }
    provenance = {
        "source": "actual-vllm-accelerator-capture",
        "model": args.model,
        "model_revision": args.revision,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "captured_at": timestamp,
        "command": shlex.join(sys.argv),
        "source_ownership": {
            "mode": SOURCE_OWNERSHIP,
            "source_gpu_rank": args.source_gpu_rank,
            "scope": "all-token-rows",
        },
        "placement": placement_provenance,
        "communication_backend": {
            "all2all_backend": args.all2all_backend,
            "origin": "configured-during-capture-not-observed-descriptors",
            "traffic_projection": "deepep-one-copy-per-destination-gpu-what-if",
        },
        "application_payload": {
            "origin": "declared-cli-not-captured",
            "dispatch_bytes_per_token_destination_gpu_rank": (
                args.dispatch_payload_bytes
            ),
            "combine_bytes_per_token_destination_gpu_rank": (
                args.combine_payload_bytes
            ),
        },
    }
    metadata = {
        "num_experts": num_experts,
        "num_hidden_layers": num_hidden_layers,
        "top_k": int(selected.shape[2]),
        "prompt_token_counts": [
            len(output.prompt_token_ids or []) for output in outputs
        ],
        "generated_token_counts": [
            len(output.outputs[0].token_ids) for output in outputs
        ],
        "moe_layer_id_source": layer_id_source,
        "tensor_parallel_size": args.tensor_parallel_size,
        "expert_parallel": True,
        "eplb": False,
        "all2all_backend": args.all2all_backend,
        "source_ownership": SOURCE_OWNERSHIP,
        "placement_semantics": PLACEMENT_SEMANTICS,
        "source_gpu_rank_semantics": (
            "explicit origin assigned to every row; the public CompletionOutput "
            "does not expose a per-row physical source rank"
        ),
    }
    try:
        artifact = RoutingArtifact.create(
            request_ids=captured.request_ids,
            request_index=captured.request_index,
            sequence_position=captured.sequence_position,
            token_ids=captured.token_ids,
            phases=captured.phases,
            source_gpu_rank=captured.source_gpu_rank,
            logical_expert_ids=selected,
            moe_layer_ids=np.asarray(moe_layer_ids, dtype=np.int64),
            expert_to_gpu_rank=placement.expert_to_gpu_rank,
            gpu_rank_to_node=placement.gpu_rank_to_node,
            dispatch_payload_bytes=args.dispatch_payload_bytes,
            combine_payload_bytes=args.combine_payload_bytes,
            provenance=provenance,
            metadata=metadata,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        artifact.save(args.output)
    except (OSError, RoutingArtifactError) as error:
        raise CaptureError(f"cannot write routing artifact: {error}") from error
    print(
        json.dumps(
            {
                "artifact": str(args.output.resolve()),
                "requests": len(outputs),
                "token_rows": int(selected.shape[0]),
                "moe_layers": int(selected.shape[1]),
                "top_k": int(selected.shape[2]),
                "source": provenance["source"],
                "source_ownership": SOURCE_OWNERSHIP,
                "placement_semantics": PLACEMENT_SEMANTICS,
                "all2all_backend": args.all2all_backend,
                "payload_origin": "declared-cli-not-captured",
            },
            sort_keys=True,
        )
    )
    return args.output


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_capture(args)
    except CaptureError as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()

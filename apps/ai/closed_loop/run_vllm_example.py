"""Run vLLM's scheduler with the blocking ATLAHS/HTSim executor."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .routing_artifact import RoutingArtifact, RoutingArtifactError


@dataclass(frozen=True)
class ReplayWorkload:
    """Exact per-request token streams derived from a routing artifact."""

    prompt_token_ids: tuple[tuple[int, ...], ...]
    output_token_counts: tuple[int, ...]

    @property
    def prompt_lengths(self) -> tuple[int, ...]:
        """Return exact captured prompt lengths in request order."""

        return tuple(len(prompt) for prompt in self.prompt_token_ids)


def positive_int(value: str) -> int:
    """Parse a strictly positive CLI integer."""

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def prompt_length_list(value: str) -> tuple[int, ...]:
    """Parse an exact comma-separated request context-length distribution."""

    try:
        lengths = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a comma-separated list of integers"
        ) from error
    if not lengths or any(length <= 0 for length in lengths):
        raise argparse.ArgumentTypeError("every prompt length must be positive")
    return lengths


def _metadata_counts(artifact: RoutingArtifact, name: str) -> tuple[int, ...]:
    metadata = artifact.metadata.get("user")
    values = metadata.get(name) if isinstance(metadata, dict) else None
    if not isinstance(values, list) or len(values) != len(artifact.request_ids):
        raise ValueError(
            f"routing artifact user metadata needs one {name} value per request"
        )
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in values
    ):
        raise ValueError(f"routing artifact {name} values must be positive integers")
    return tuple(values)


def derive_replay_workload(artifact: RoutingArtifact) -> ReplayWorkload:
    """Derive exact prompts and output counts from captured token rows."""

    if artifact.token_ids is None:
        raise ValueError("routing artifact has no token_ids for content-correct replay")
    prompt_counts = _metadata_counts(artifact, "prompt_token_counts")
    output_counts = _metadata_counts(artifact, "generated_token_counts")
    token_lookup = {
        (int(request_index), int(position)): int(token_id)
        for request_index, position, token_id in zip(
            artifact.request_index,
            artifact.sequence_position,
            artifact.token_ids,
        )
    }

    prompts = []
    for request_index, (prompt_count, output_count) in enumerate(
        zip(prompt_counts, output_counts)
    ):
        expected_positions = list(range(prompt_count + output_count - 1))
        actual_positions = sorted(
            position for index, position in token_lookup if index == request_index
        )
        if actual_positions != expected_positions:
            raise ValueError(
                f"routing artifact request {request_index} must contain exact "
                "processed positions implied by its prompt/generated counts"
            )
        prompts.append(
            tuple(
                token_lookup[(request_index, position)]
                for position in range(prompt_count)
            )
        )
    return ReplayWorkload(tuple(prompts), output_counts)


def load_replay_workload(path: Path) -> ReplayWorkload:
    """Load and validate the content needed by the scheduler replay."""

    try:
        artifact = RoutingArtifact.load(path)
    except RoutingArtifactError as error:
        raise ValueError(f"cannot load routing artifact: {error}") from error
    return derive_replay_workload(artifact)


def validate_replay_workload(
    args: argparse.Namespace, workload: ReplayWorkload
) -> None:
    """Apply optional CLI shape arguments as artifact validation gates."""

    request_count = len(workload.prompt_token_ids)
    if args.requests is not None and args.requests != request_count:
        raise ValueError(
            f"--requests={args.requests} does not match {request_count} "
            "captured requests"
        )
    if args.prompt_tokens is not None and any(
        length != args.prompt_tokens for length in workload.prompt_lengths
    ):
        raise ValueError(
            f"--prompt-tokens={args.prompt_tokens} does not match captured "
            f"prompt lengths {workload.prompt_lengths}"
        )
    if (
        args.prompt_lengths is not None
        and args.prompt_lengths != workload.prompt_lengths
    ):
        raise ValueError(
            f"--prompt-lengths={args.prompt_lengths} does not match captured "
            f"prompt lengths {workload.prompt_lengths}"
        )
    if args.output_tokens is not None and any(
        count != args.output_tokens for count in workload.output_token_counts
    ):
        raise ValueError(
            f"--output-tokens={args.output_tokens} does not match captured "
            f"output counts {workload.output_token_counts}"
        )


def parse_args() -> argparse.Namespace:
    """Parse closed-loop vLLM example arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/opt-125m")
    parser.add_argument(
        "--model-revision",
        help="immutable scheduler-shell model revision recorded in the run contract",
    )
    parser.add_argument(
        "--requests",
        type=positive_int,
        help="optional validation gate for the artifact request count",
    )
    prompt_shape = parser.add_mutually_exclusive_group()
    prompt_shape.add_argument(
        "--prompt-tokens",
        type=positive_int,
        help="optional validation gate requiring uniform captured prompt lengths",
    )
    prompt_shape.add_argument(
        "--prompt-lengths",
        type=prompt_length_list,
        metavar="N,N,...",
        help="optional validation gate for captured input-order context lengths",
    )
    parser.add_argument(
        "--output-tokens",
        type=positive_int,
        help="optional validation gate requiring uniform captured output counts",
    )
    parser.add_argument("--max-num-batched-tokens", type=positive_int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--routing-trace",
        type=Path,
        required=True,
        help="NPZ artifact captured from a real vLLM MoE forward pass",
    )
    parser.add_argument("--htsim-bin", type=Path, required=True)
    parser.add_argument(
        "--htsim-revision",
        default="unreported-binary-sha256-is-authoritative",
        help="source revision label recorded alongside the executable hash",
    )
    parser.add_argument("--txt2bin", type=Path, required=True)
    parser.add_argument("--backend", choices=("dcqcn", "rnic-cn"), default="dcqcn")
    parser.add_argument(
        "--topology",
        type=Path,
        default=Path(__file__).parent / "presets/clos_64_400g.topo",
    )
    parser.add_argument("--timeout-s", type=float)
    parser.add_argument("--min-wall-time-s", type=float, default=0.01)
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="base HTSim ECMP/PRBS seed; iteration i uses base+i",
    )
    parser.add_argument("--state-trace", action="store_true")
    return parser.parse_args()


def configure_bridge(args: argparse.Namespace) -> None:
    """Export the command contract inherited by the vLLM engine."""

    command = [
        sys.executable,
        "-m",
        "apps.ai.closed_loop.wideep_tm3",
        "--manifest",
        "{manifest}",
        "--result",
        "{result}",
        "--htsim-bin",
        str(args.htsim_bin.resolve()),
        "--backend",
        args.backend,
        "--htsim-revision",
        args.htsim_revision,
        "--txt2bin",
        str(args.txt2bin.resolve()),
        "--routing-trace",
        str(args.routing_trace.resolve()),
        "--topology",
        str(args.topology.resolve()),
        "--seed",
        str(args.seed),
    ]
    if args.state_trace:
        command.append("--state-trace")
    os.environ["ATLAHS_CLOSED_LOOP_COMMAND"] = shlex.join(command)
    os.environ["ATLAHS_CLOSED_LOOP_OUTPUT_DIR"] = str(args.output_dir.resolve())
    os.environ["ATLAHS_CLOSED_LOOP_ROUTING_TRACE"] = str(args.routing_trace.resolve())
    os.environ["ATLAHS_CLOSED_LOOP_MIN_WALL_TIME_S"] = str(args.min_wall_time_s)
    if args.timeout_s is not None:
        os.environ["ATLAHS_CLOSED_LOOP_TIMEOUT_S"] = str(args.timeout_s)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def vllm_source_identity(module_file: str) -> dict[str, str | bool]:
    """Return the checked-out vLLM commit and whether its worktree is dirty."""

    source = Path(module_file).resolve()
    root_process = subprocess.run(
        ["git", "-C", str(source.parent), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    if root_process.returncode != 0:
        return {"commit": "unreported", "dirty": True}
    root = Path(root_process.stdout.strip()).resolve()
    commit_process = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    status_process = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    commit = (
        commit_process.stdout.strip()
        if commit_process.returncode == 0
        else "unreported"
    )
    return {
        "commit": commit,
        "dirty": status_process.returncode != 0 or bool(status_process.stdout.strip()),
    }


def main() -> None:
    """Create a hardware-free vLLM engine and run deterministic requests."""

    args = parse_args()
    workload = load_replay_workload(args.routing_trace)
    validate_replay_workload(args, workload)

    import vllm
    from vllm import LLM, SamplingParams

    os.environ["ATLAHS_CLOSED_LOOP_VLLM_SOURCE"] = json.dumps(
        vllm_source_identity(vllm.__file__)
    )
    configure_bridge(args)

    llm_kwargs = dict(
        model=args.model,
        skip_tokenizer_init=True,
        distributed_executor_backend=(
            "apps.ai.closed_loop.executor.AtlahsClosedLoopExecutor"
        ),
        enforce_eager=True,
        max_model_len=max(
            128,
            max(
                len(prompt) + output_count + 1
                for prompt, output_count in zip(
                    workload.prompt_token_ids, workload.output_token_counts
                )
            ),
        ),
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=len(workload.prompt_token_ids),
        enable_prefix_caching=False,
        async_scheduling=False,
    )
    if args.model_revision is not None:
        llm_kwargs["revision"] = args.model_revision
    llm = LLM(**llm_kwargs)
    prompts = [list(prompt) for prompt in workload.prompt_token_ids]
    sampling = [
        SamplingParams(
            ignore_eos=True,
            max_tokens=output_count,
            temperature=0.0,
        )
        for output_count in workload.output_token_counts
    ]
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    print(
        f"completed {len(outputs)} requests; metrics: "
        f"{args.output_dir.resolve() / 'request-metrics.csv'}"
    )


if __name__ == "__main__":
    main()

"""Run vLLM's scheduler with the blocking ATLAHS/HTSim executor."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse closed-loop vLLM example arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/opt-125m")
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--prompt-tokens", type=int, default=8)
    parser.add_argument("--output-tokens", type=int, default=3)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--htsim-bin", type=Path, required=True)
    parser.add_argument("--txt2bin", type=Path, required=True)
    parser.add_argument("--backend", choices=("dcqcn", "rnic-cn"), default="dcqcn")
    parser.add_argument(
        "--topology",
        type=Path,
        default=Path(__file__).parent / "presets/leaf_spine_512_400g.topo",
    )
    parser.add_argument("--layers", type=int, default=61)
    parser.add_argument("--minimum-tokens-per-rank", type=int, default=1)
    parser.add_argument("--timeout-s", type=float)
    parser.add_argument("--min-wall-time-s", type=float, default=0.01)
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
        "--txt2bin",
        str(args.txt2bin.resolve()),
        "--topology",
        str(args.topology.resolve()),
        "--layers",
        str(args.layers),
        "--minimum-tokens-per-rank",
        str(args.minimum_tokens_per_rank),
    ]
    if args.state_trace:
        command.append("--state-trace")
    os.environ["ATLAHS_CLOSED_LOOP_COMMAND"] = shlex.join(command)
    os.environ["ATLAHS_CLOSED_LOOP_OUTPUT_DIR"] = str(args.output_dir.resolve())
    os.environ["ATLAHS_CLOSED_LOOP_MIN_WALL_TIME_S"] = str(args.min_wall_time_s)
    if args.timeout_s is not None:
        os.environ["ATLAHS_CLOSED_LOOP_TIMEOUT_S"] = str(args.timeout_s)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def main() -> None:
    """Create a hardware-free vLLM engine and run deterministic requests."""

    args = parse_args()
    configure_bridge(args)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        skip_tokenizer_init=True,
        distributed_executor_backend=(
            "apps.ai.closed_loop.executor.AtlahsClosedLoopExecutor"
        ),
        enforce_eager=True,
        max_model_len=max(128, args.prompt_tokens + args.output_tokens + 1),
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.requests,
        enable_prefix_caching=False,
        async_scheduling=False,
    )
    prompts = [
        [
            1 + ((request_index + token_index) % 100)
            for token_index in range(args.prompt_tokens)
        ]
        for request_index in range(args.requests)
    ]
    sampling = SamplingParams(
        ignore_eos=True,
        max_tokens=args.output_tokens,
        temperature=0.0,
    )
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    print(
        f"completed {len(outputs)} requests; metrics: "
        f"{args.output_dir.resolve() / 'request-metrics.csv'}"
    )


if __name__ == "__main__":
    main()

import argparse
import json
import os
import socket
from pathlib import Path

from vllm import LLM, SamplingParams

DEFAULT_LLM_DIR = "/capstor/scratch/cscs/sshen/workspace/spcl-atlahs/apps/ai/llm-models"
RANK_MAPPING_SCHEMA_VERSION = 1


def parse_args():
    parser = argparse.ArgumentParser(description="VLLM Multi-Node Inference Script")
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.1-70B-Instruct",
        help="Model name or path"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer name or path (defaults to model if not specified)"
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=4,
        help="Total number of tensor-parallel workers"
    )
    parser.add_argument(
        "--pipeline-parallel-size",
        type=int,
        default=1,
        help="Number of pipeline-parallel stages"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.95,
        help="GPU memory utilization ratio"
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--download-dir",
        type=str,
        default=None,
        help="Directory to download models (defaults to LLM_MODEL_DIR env var)"
    )
    parser.add_argument(
        "--distributed-executor-backend",
        type=str,
        default="mp",
        choices=["mp", "ray", "external_launcher"],
        help="Distributed executor backend"
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading models"
    )
    parser.add_argument(
        "--dtype", 
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model data type"
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["awq", "gptq", "squeezellm", "fp8"],
        help="Quantization method"
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=8192,
        help="Maximum number of batched tokens"
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=256,
        help="Maximum number of sequences"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p sampling parameter"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--prompt-file",
        type=str,
        default=None,
        help="File containing prompts (one per line)"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Capture the generation window with vLLM's CUDA profiler"
    )
    parser.add_argument(
        "--profile-delay-iterations",
        type=int,
        default=0,
        help="Worker iterations to skip after profiling is requested"
    )
    parser.add_argument(
        "--profile-max-iterations",
        type=int,
        default=0,
        help="Maximum worker iterations to profile (0 captures until stop)"
    )
    parser.add_argument(
        "--rank-map-dir",
        type=str,
        default=os.environ.get("ATLAHS_RANK_MAP_DIR"),
        help="Directory for per-worker rank mapping JSON files"
    )

    return parser.parse_args()


def load_prompts(prompt_file=None):
    """Load prompts from file or use defaults"""
    if prompt_file and os.path.exists(prompt_file):
        with open(prompt_file, 'r') as f:
            prompts = [line.strip() for line in f if line.strip()]
        print(f"[INFO] Loaded {len(prompts)} prompts from {prompt_file}")
    else:
        prompts = [
            "Hello, world!",
            "What is the capital of France?",
            "What is the capital of Germany?",
            "What is the capital of Italy?",
            "What is the capital of Spain?",
            "Explain quantum computing in simple terms.",
            "What are the main challenges in climate change?",
            "How does machine learning work?",
        ]
        print(f"[INFO] Using {len(prompts)} default prompts")
    
    return prompts


def _environment_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value is not None else default


def build_rank_mapping(args) -> dict:
    global_rank = _environment_int("RANK", 0)
    local_rank = _environment_int("LOCAL_RANK", 0)
    node_rank = _environment_int("NODE_RANK", 0)
    world_size = _environment_int("WORLD_SIZE", 1)
    model_parallel_size = (
        args.tensor_parallel_size * args.pipeline_parallel_size
    )

    if world_size % model_parallel_size == 0:
        data_parallel_size = world_size // model_parallel_size
        dp_rank = global_rank // model_parallel_size
        pp_rank = (
            global_rank // args.tensor_parallel_size
        ) % args.pipeline_parallel_size
        tp_rank = global_rank % args.tensor_parallel_size
    else:
        data_parallel_size = None
        dp_rank = None
        pp_rank = None
        tp_rank = None

    return {
        "schema_version": RANK_MAPPING_SCHEMA_VERSION,
        "profile_session": os.environ.get(
            "ATLAHS_PROFILE_SESSION",
            os.environ.get("SLURM_JOB_ID", "local"),
        ),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "global_rank": global_rank,
        "local_rank": local_rank,
        "node_rank": node_rank,
        "world_size": world_size,
        "dp_rank": dp_rank,
        "pp_rank": pp_rank,
        "tp_rank": tp_rank,
        "dcp_rank": None,
        "ep_rank": None,
        "parallel_sizes": {
            "data": data_parallel_size,
            "pipeline": args.pipeline_parallel_size,
            "tensor": args.tensor_parallel_size,
        },
        "device": {
            "local_index": local_rank,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "distributed_executor_backend": args.distributed_executor_backend,
        "profile_enabled": args.profile,
    }


def write_rank_mapping(args) -> None:
    if args.rank_map_dir is None:
        return

    mapping = build_rank_mapping(args)
    output_dir = Path(args.rank_map_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"rank_{mapping['global_rank']}_pid_{mapping['pid']}.json"
    )
    output_path = output_dir / filename
    temporary_path = output_path.with_suffix(".json.tmp")
    with temporary_path.open("w") as output_file:
        json.dump(mapping, output_file, indent=2, sort_keys=True)
        output_file.write("\n")
    os.replace(temporary_path, output_path)

def run_vllm() -> None:
    args = parse_args()
    
    # Set tokenizer to model if not specified
    tokenizer_name = args.tokenizer or args.model
    
    # Get download directory
    download_dir = args.download_dir or os.environ.get("LLM_MODEL_DIR", DEFAULT_LLM_DIR)
    
    # Load prompts
    prompts = load_prompts(args.prompt_file)

    print("[INFO] Multi-Node VLLM Inference Configuration:")
    print(f"[INFO] Model: {args.model}")
    print(f"[INFO] Tokenizer: {tokenizer_name}")
    print(f"[INFO] Tensor Parallel Size: {args.tensor_parallel_size}")
    print(f"[INFO] Pipeline Parallel Size: {args.pipeline_parallel_size}")
    print(f"[INFO] GPU Memory Utilization: {args.gpu_memory_utilization}")
    print(f"[INFO] Max Model Length: {args.max_model_len}")
    print(f"[INFO] Distributed Backend: {args.distributed_executor_backend}")
    print(f"[INFO] Data Type: {args.dtype}")
    if args.quantization:
        print(f"[INFO] Quantization: {args.quantization}")
    print(f"[INFO] Download Directory: {download_dir}")
    
    profiler_config = None
    if args.profile:
        profiler_config = {
            "profiler": "cuda",
            "delay_iterations": args.profile_delay_iterations,
            "max_iterations": args.profile_max_iterations,
        }

    write_rank_mapping(args)

    # Initialize LLM with multi-node configuration
    llm = LLM(
        model=args.model,
        tokenizer=tokenizer_name,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        download_dir=download_dir,
        distributed_executor_backend=args.distributed_executor_backend,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        quantization=args.quantization,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        profiler_config=profiler_config,
        seed=42,
    )

    print("[INFO] Model loaded successfully!")
    print(f"[INFO] Starting inference with {len(prompts)} prompts...")

    sampling_params = SamplingParams(
        temperature=args.temperature, 
        top_p=args.top_p, 
        max_tokens=args.max_tokens
    )

    if args.profile:
        print("[INFO] Starting vLLM CUDA profiler")
        llm.start_profile()

    try:
        outputs = llm.generate(prompts, sampling_params)
    finally:
        if args.profile:
            llm.stop_profile()
            print("[INFO] Stopped vLLM CUDA profiler")

    for i, out in enumerate(outputs):
        print(f"\n[RESPONSE {i+1}]")
        print(f"Prompt: {prompts[i]}")
        print(f"Response: {out.outputs[0].text}")
        print("-" * 80)

    print("[INFO] Inference completed successfully!")


if __name__ == "__main__":
    run_vllm()

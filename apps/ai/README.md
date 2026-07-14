## AI Applications

This directory contains a collection of AI applications.

We provide Dockerfiles (`dockerfiles/`) that can be used to build the Docker image that contains the dependencies for the AI applications. The Dockerfile `Dockerfile.common` is a base image that supports both DLRM, Megatron, and MMaDA. The vLLM application submodule is pinned to v0.25.1. The existing `Dockerfile.vllm` environment predates that upgrade and still needs to be refreshed and validated against the new version.

In addition, as a reference, we also provide scripts (`scripts/`) that can be used to run and trace each of the applications. Note that the scripts specifically target the Alps supercomputer, and may need to be adapted to other systems.

Before running the scripts, apply the patches in `patches/` to applications that do not provide a profiling lifecycle. Current vLLM does not require an ATLAHS source patch: `scripts/vllm_inference.py` uses vLLM's worker-side CUDA profiler and `scripts/run_vllm.sh` configures Nsight Systems to capture its CUDA profiler range. The old `vllm_atlahs_trace.patch` is retained only as a reference for the v0.8.6 integration.

### vLLM profiling

The current vLLM workload enables the CUDA profiler through `profiler_config` and calls `LLM.start_profile()` and `LLM.stop_profile()` around generation. Nsight Systems uses `--capture-range=cudaProfilerApi`, so the capture lifecycle propagates to the vLLM worker processes without patching `LLM.generate()`.

The trace parser uses `cudaProfilerStart` and `cudaProfilerStop` runtime events as the vLLM worker profiling boundaries. Legacy ATLAHS NVTX markers take precedence when present, and traces without either boundary format continue to fall back to their NCCL kernel timestamp range.

By default, `run_vllm.sh` skips five worker iterations and profiles five iterations. These values can be changed with `--profile-delay-iterations` and `--profile-max-iterations` in `vllm_inference.py`.

The launcher uses `torchrun` for both single-node and multi-node jobs so every vLLM worker has explicit `RANK`, `LOCAL_RANK`, and `NODE_RANK` values. Each worker writes a versioned sidecar to `traces/rank-map/`, and the GOAL generator consolidates those files into `rank_mapping.json`. DCP and EP ranks are left `null` until vLLM exposes them through a stable profiling interface.

### Closed-loop scheduler simulation

`closed_loop/` contains an experimental no-hardware vLLM executor. It keeps
the V1 scheduler active but replaces every model execution with a synchronous
ATLAHS/HTSim command. The first preset replays a 64-server, 512-GPU WideEP
forward pass using the ns-TM3 switch model and RoCEv2/DCQCN. See
`closed_loop/README.md` for the command contract, slowdown checks, TTFT/TTOT
metrics, and example runner.

## Workload Annotation Guide

This section explains how to annotate your AI training application for ATLAHS trace collection.

### Manual annotations for other applications

Applications without a profiler lifecycle can use two NVTX markers to define the profiling window:

```python
import torch
import os

pid = os.getpid()

# At the start of the iteration range you want to profile
torch.cuda.nvtx.mark(f"nsys profiling start, pid: {pid}")

# At the end of the last iteration to profile  
torch.cuda.nvtx.mark(f"nsys profiling stopped, pid: {pid}")
```

**Important:** The marker strings must match exactly:
- `"nsys profiling start, pid: {pid}"`
- `"nsys profiling stopped, pid: {pid}"`

The `pid` is required to correlate markers across multiple processes in distributed training.

### Megatron-LM Example

In Megatron-LM's `megatron/training/training.py`, we add the markers in the `train()` function. We use Megatron's existing `--profile`, `--profile-step-start`, and `--profile-step-end` command-line arguments to control when markers are emitted:

```python
def train(forward_step_func, model, optimizer, opt_param_scheduler, ...):
    ...
    pid = os.getpid()
    
    while iteration < args.train_iters:
        # Add start marker at the beginning of profiling window
        if args.profile and iteration == args.profile_step_start:
            torch.cuda.nvtx.mark(f"nsys profiling start, pid: {pid}")
        
        # ... training step code ...
        
        iteration += 1

def post_training_step_callbacks(...):
    # Add stop marker at the end of profiling window
    if args.profile and iteration == args.profile_step_end:
        pid = os.getpid()
        torch.cuda.nvtx.mark(f"nsys profiling stopped, pid: {pid}")
```

For other training frameworks, use whatever iteration tracking mechanism is available (e.g., a simple counter or existing profiling hooks).

See `patches/megatron_atlahs_trace.patch` for the complete patch.

### General Guidelines

1. **Place markers around complete iterations** - The start marker should fire before any NCCL operations in the first profiled iteration, and the stop marker after all NCCL operations in the last profiled iteration complete.

2. **Profile multiple iterations** - For accurate simulation, profile at least 3-5 complete training iterations to capture representative communication patterns.

3. **Avoid profiling warmup** - Skip the first few iterations where CUDA kernels are being JIT compiled and NCCL is initializing.

4. **Use consistent iteration boundaries** - Ensure all ranks enter and exit the profiling window at the same logical iteration to capture synchronized collectives properly.

---

### Optional: PyTorch Execution Trace Observer

The Megatron patch also includes optional PyTorch profiler integration for exporting additional trace formats (Kineto/Chrome traces). This is **not required for ATLAHS** but can be useful for other analysis.

```python
from torch.profiler import ExecutionTraceObserver

def trace_handler(prof):
    rank = torch.distributed.get_rank()
    trace_dir = os.environ.get('TRACE_DIR')
    trace_path = os.path.join(trace_dir, f"kineto_trace_{rank}.json")
    prof.export_chrome_trace(trace_path)

# Setup profiler
prof = torch.profiler.profile(
    schedule=torch.profiler.schedule(
        wait=max(args.profile_step_start - 1, 0),
        warmup=0,
        active=args.profile_step_end - args.profile_step_start,
        repeat=0),
    on_trace_ready=trace_handler)

# Setup execution trace observer
et = ExecutionTraceObserver()
trace_file = os.path.join(trace_dir, f'pytorch_et_{rank}.json')
et.register_callback(trace_file)

prof.start()

# In training loop:
prof.step()
if iteration == args.profile_step_start:
    et.start()

# After profiling ends:
prof.stop()
et.stop()
et.unregister_callback()
```

This exports:
- `kineto_trace_{rank}.json` - Chrome trace format viewable in `chrome://tracing`
- `pytorch_et_{rank}.json` - PyTorch execution trace

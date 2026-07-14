# vLLM → ATLAHS → HTSim closed loop

This prototype keeps vLLM's V1 scheduler in the loop while replacing model
execution with a blocking packet-level simulation:

```text
vLLM schedule()
  → AtlahsClosedLoopExecutor.execute_model()
  → write scheduler-step.json
  → generate WideEP GOAL
  → txt2bin
  → HTSim ns-TM3 + selected transport (blocking)
  → validate simulator-result.json
  → synthetic ModelRunnerOutput
  → vLLM scheduler.update_from_output()
```

The executor is loaded through vLLM's existing custom executor backend. It
does not initialize a worker, load model weights, query a GPU, or allocate a
hardware KV cache. Its small logical KV-cache description exists only so the
production scheduler follows its normal prefill/decode allocation path.

The simulator command is mandatory. A missing result, failed command,
iteration mismatch, zero virtual time, or suspiciously short wall time stops
the scheduler instead of silently advancing it.

## WideEP preset

The first preset is DeepSeek-V3-style WideEP on 64 servers with 8 GPUs each:

- 512 GOAL/HTSim ranks;
- 61 routed model layers per scheduler iteration;
- hidden size 7168 and top-k 9;
- node-limited routing to 2.5 remote nodes per token on average;
- 400 Gbit/s, two-tier leaf–spine topology;
- HTSim's ns-TM3 switch model with either RoCEv2/DCQCN or RNIC-CN.

The topology is `presets/leaf_spine_512_400g.topo`. The small vLLM example
forces at least one logical token per simulated GPU, so it exercises the full
512-rank fleet even when the local request batch is tiny. This scaling policy
is recorded in every `simulator-result.json` and can be changed with
`--minimum-tokens-per-rank`.

## Run

Build ATLAHS `txt2bin` and the GOAL-capable HTSim binary for the selected
backend (`htsim_dcqcn_atlahs` or `htsim_rnic`) first. From the ATLAHS
repository root, with vLLM installed in the active environment:

```bash
python -m apps.ai.closed_loop.run_vllm_example \
  --output-dir results/closed-loop-wideep \
  --backend dcqcn \
  --htsim-bin /path/to/htsim_dcqcn_atlahs \
  --txt2bin /path/to/txt2bin \
  --requests 2 \
  --prompt-tokens 8 \
  --output-tokens 3
```

Use the same scheduler and workload with the RNIC collective-network profile:

```bash
python -m apps.ai.closed_loop.run_vllm_example \
  --output-dir results/closed-loop-wideep-rnic-cn \
  --backend rnic-cn \
  --htsim-bin /path/to/htsim_rnic \
  --txt2bin /path/to/txt2bin \
  --requests 2 \
  --prompt-tokens 8 \
  --output-tokens 3
```

Both backends are normalized to a 4096-byte maximum wire packet, 64-byte data
header, 400 Gbit/s endpoint link, and 32 MiB ns-TM3 shared buffer. RNIC-CN's
native defaults differ, so the runner passes these values explicitly. Add
`--state-trace` when transport-state diagnostics are needed; it is disabled by
default because trace I/O can materially alter closed-loop wall time.

For a quick wiring test, pass `--layers 1`. Performance measurements must use
the 61-layer default: a one-layer smoke test is intentionally much faster and
does not represent a model forward pass.

Plot wall-clock TTFT and TTOT after the run:

```bash
python -m apps.ai.closed_loop.plot_metrics \
  results/closed-loop-wideep/request-metrics.csv \
  --output results/closed-loop-wideep/ttft-ttot.svg
```

## Output and slowdown checks

Each `iteration-NNNNN/` directory includes the vLLM scheduler manifest, exact
command, generated GOAL text and binary, flow mapping, HTSim completion CSV,
simulator log, and two validated result records. Passing `--state-trace` also
adds the backend-specific state CSV. The run root includes:

- `iterations.csv`: bridge wall time, virtual time, and wall/virtual slowdown;
- `executor-steps.csv`: execution and sampling timing;
- `request-metrics.csv`: per-request TTFT and TTOT;
- `ttft-ttot.svg` and `ttft-ttot.json`: the plot and aggregate metrics.

TTFT and TTOT here are orchestration wall-clock measurements. They answer how
long the deliberately slow closed-loop experiment takes, not how fast the
simulated cluster serves a request in virtual time. Virtual HTSim duration is
reported separately for every scheduler iteration.

The following invariants catch a mistakenly fast or open-loop run:

1. The number of `iteration-*` directories equals the number of executor
   steps.
2. Every step has a completed HTSim result with a positive virtual duration.
3. `execute_wall_time_s >= simulator_wall_time_s` for every step.
4. A 61-layer run has `layers=61` in every result; a one-layer run is only a
   smoke test.
5. The recorded slowdown is expected to be far above 1× because HTSim models
   many packet events on one CPU while virtual cluster time is microseconds or
   milliseconds.

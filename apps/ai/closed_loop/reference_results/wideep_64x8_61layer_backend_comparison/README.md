# DCQCN versus RNIC-CN closed-loop comparison

Run on 2026-07-14 with the actual vLLM v0.25.1 V1 scheduler, two identical
requests, and the same generated WideEP GOAL for each corresponding backend
iteration.

## Normalized configuration

| Setting | Value |
|---|---:|
| Servers × GPUs/server | 64 × 8 (512 HTSim endpoints) |
| Routed layers per iteration | 61 |
| Hidden size / expert top-k | 7168 / 9 |
| Endpoint link | 400 Gbit/s |
| Maximum wire packet | 4096 bytes |
| Data header / maximum payload | 64 / 4032 bytes |
| ns-TM3 shared buffer | 32 MiB |
| Instrumentation | completion CSV only |
| Requests / prompt / output | 2 / 8 / 3 tokens |
| Scheduler token budget | 16 tokens |

RNIC-CN's native packet and buffer defaults differ from DCQCN, so the runner
overrode them explicitly. Both runs used the same topology, seeds 7–9, flow
counts, packet extent, and buffer capacity.

## Results

| Metric | DCQCN | RNIC-CN | RNIC-CN / DCQCN |
|---|---:|---:|---:|
| Mean TTFT | 6.615 s | 148.223 s | 22.41× |
| Mean TTOT | 19.782 s | 435.061 s | 21.99× |
| Mean bridge wall time / iteration | 6.591 s | 145.016 s | 22.00× |
| Mean HTSim virtual time / iteration | 1.759 ms | 44.413 ms | 25.26× |
| Mean HTSim process wall time / iteration | 3.808 s | 141.840 s | 37.25× |
| Flow count / iteration | 156,030–156,164 | 156,030–156,164 | 1.00× |

RNIC-CN reached physical quiescence in all iterations. Its late-packet,
gap-NACK, duplicate, selective-retransmission, and retry counters were all
zero. DCQCN likewise recorded zero silent RTOs, ECN marks, PFC frames, and
drops. Therefore this result is not a loss-recovery comparison. The extra
RNIC-CN control, pacing, admission, and routing work is a likely explanation
for the gap on these short 7–14 KiB WideEP flows, but this run contains no
component ablation and does not isolate their individual contributions.

## Batch and context distribution

This reference is deliberately tiny: request batch size is two, both prompts
are exactly eight tokens, and both outputs are exactly three tokens. The
scheduler processes 16 tokens in prefill, then two tokens in each of two
decode iterations. Active request contexts progress from 8 to 9 to 10 tokens
and finish at 11 tokens, so there is no statistical context-length
distribution in this run.

The SIGCOMM `mixed-long` preset is broader: 20,000 requests, 256 output tokens,
and prompt lengths drawn 45% uniformly from 1,024–4,096, 30% from
4,097–8,192, 20% from 8,193–16,384, and 5% from 16,385–32,768. The current
seed-7 sample has prompt mean 6,628.3, p50 4,749, p95 16,327.1, and maximum
32,721 tokens; adding the fixed output gives final-context mean 6,884.3 and p95
16,583.1. The current closed-loop network generator does not yet model that
distribution: it uses the scheduler's total scheduled tokens and floors the
simulated workload at one token per each of 512 ranks. Long-context attention
and KV traffic are not represented yet.

## Packet sizing

Both backends used a 4,096-byte maximum wire packet, 64-byte data header, and
4,032-byte maximum data payload. A 7,168-byte dispatch flow is split into two
data packets (4,032 + 3,136 payload bytes; 7,296 wire bytes). A 14,336-byte
combine flow is split into four (4,032 × 3 + 2,240 payload bytes; 14,592 wire
bytes). Thus packet extent and data-wire volume are equal across this
comparison; backend-specific control traffic remains different.

## Reproducibility

- HTSim source revision: `0fa128d7e4ad9854d01d28a1035f35d3dee4c111`
  (the run binaries were built from this recorded source state).
- CMake source/targets: `htsim/sim`, `htsim_rnic`, and
  `htsim_dcqcn_atlahs`; AppleClang 21.0.0, default build type, Unix Makefiles.
- RNIC-CN binary SHA-256:
  `447e715e7ffc1d8b5ea4eac6a00bae1201cd40dced98c92056bbf11759910cdb`
- DCQCN binary SHA-256:
  `e92905b70aa28022a3d44be46c3bd6d07c7cbe6de223c7e751d945cd2afb2a17`
- `txt2bin` SHA-256:
  `05b48cbbe96dade9b7f527d93edbf7c1e0dfa69b13f824a94309e73bc21f7112`

The HTSim build used:

```bash
cmake -S htsim/sim -B build \
  -DCMAKE_CXX_FLAGS="-isystem /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/c++/v1"
cmake --build build --target htsim_rnic htsim_dcqcn_atlahs -j 8
```

The runner records the complete argv in each iteration's
`htsim-command.json`. The comparison used seeds 7–9 and the normalized command
flags implemented by `build_htsim_command`; the configuration table above
lists every overridden transport parameter.

The checked-in plot aggregates the four per-request rows by backend:

```bash
python -m apps.ai.closed_loop.plot_metrics request-metrics.csv \
  --group-by backend --output ttft-ttot.svg
```

The uncompressed raw outputs are approximately 240 MiB for DCQCN and 245 MiB
for RNIC-CN. Only compact metrics and plots are checked in.

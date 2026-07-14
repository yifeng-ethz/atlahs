# 64×8 WideEP closed-loop reference run

Run on 2026-07-14 with the actual vLLM V1 scheduler and the no-hardware
`AtlahsClosedLoopExecutor`.

## Configuration

| Setting | Value |
|---|---:|
| vLLM | v0.25.1 (`752a3a504485790a2e8491cacbb35c137339ad34`) |
| Example model config | `facebook/opt-125m` (configuration only; no weights loaded) |
| Requests | 2 |
| Prompt / output tokens per request | 8 / 3 |
| Scheduler iterations | 3 (one prefill, two decode) |
| Simulated servers / GPUs | 64 / 512 |
| WideEP layers per iteration | 61 |
| Hidden size / top-k | 7168 / 9 |
| Network | 400 Gbit/s, two-tier leaf–spine |
| Backend | HTSim ns-TM3, RoCEv2/DCQCN |
| HTSim checkout | `0fa128d7e4ad9854d01d28a1035f35d3dee4c111` |
| Host | Apple M1 Pro, macOS 26.5.1 |

The HTSim binary SHA-256 was
`e92905b70aa28022a3d44be46c3bd6d07c7cbe6de223c7e751d945cd2afb2a17`.

## Results

| Metric | Result |
|---|---:|
| Mean TTFT | 5.592 s |
| Mean TTOT | 16.479 s |
| End-to-end command wall time | 24.24 s |
| Mean scheduler-step bridge wall time | 5.491 s |
| Mean virtual HTSim time per step | 1,758.5 µs |
| Mean bridge wall/virtual slowdown | 3,123× |
| Flows per step | 156,030–156,164 |

The mean simulator-step profile was 0.986 s for GOAL generation, 0.418 s for
`txt2bin`, and 4.006 s in HTSim itself. All three executor steps have matching
simulator completions and `execute_wall_time_s >= simulator_wall_time_s`.

The full raw run is about 417 MiB because every iteration retains GOAL, HTSim
state, and 156k flow completions. Those machine-generated artifacts are not
checked in; the reproducible command, compact metrics, aggregate JSON, and SVG
plot are preserved here.

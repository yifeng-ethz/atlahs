# RNIC-CN 64-node exploratory transport record

This is a transport-only validation of the SIGCOMM 64-node preset. It is not
a vLLM TTFT/TTOT result.

Evidence limitation: this directory commits only the normalized summary and
artifact hashes. The GOAL, completion CSVs, simulator logs, executables, and
unpublished HTSim source revision are absent, so a reader cannot independently
verify or reproduce these measurements from this fork alone. Treat the table
as an exploratory recorded run, not self-contained validation evidence.

The run uses the same six-phase recursive-doubling DAG for both transports:
64 physical endpoints, 384 directed 32 MiB transfers, an 8-leaf x 8-spine
nonoversubscribed Clos, 400 Gbit/s links, 4160-byte maximum wire packets,
64-byte data headers, and 64 MiB ns-TM3 shared buffers.

| Backend | Virtual DAG completion | Simulator wall time |
|---|---:|---:|
| DCQCN | 18.043635 ms | 11.988 s |
| RNIC-CN | 4.714685 ms | 16.339 s |

The raw DCQCN/RNIC-CN completion-time ratio is 3.827x, in the direction expected
by the SIGCOMM validation deck. It is an exploratory diagnostic, not an
eligible speedup claim: RNIC-CN marks completion at receiver final-data
delivery, whereas DCQCN waits for the sender to receive the final ACK. Its
larger simulator wall time is expected: the packet-level RNIC model performs
more control, pacing, and resequencing work on one CPU. Both backends completed all 384 transfers, and
RNIC-CN reached physical quiescence with no late packets, gap NACKs, or
retransmissions.

The binaries were rebuilt in a fresh detached worktree at HTSim revision
`5974bb1` (`rnic: admit the Ring-CAM Delta boundary`). Their SHA-256 hashes and
the exact parameter contract, normalized commands, workload/output hashes, and
machine-readable comparison gate are in `summary.json`. That revision predates the
new explicit DCQCN per-egress-buffer CLI flag, so this validation records the
revision's native DCQCN buffer behavior rather than claiming a bit-for-bit
reproduction of newer dirty-worktree experiments.

Application-level RNIC/DCQCN comparison remains gated on a real vLLM routing
artifact and on defining whether successive GOAL messages reuse persistent
transport membership. A GOAL `send` currently creates a finite HTSim flow, so
charging a fresh DECLARE/ACCEPT exchange to every small MoE message can distort
the application result.

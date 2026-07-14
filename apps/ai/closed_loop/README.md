# Observed vLLM logical-route replay through ATLAHS and HTSim

This experiment keeps the vLLM V1 scheduler in a blocking loop while replacing
accelerator execution with packet-level network simulation. Traffic is replayed
only from routing decisions captured during a real MoE model forward pass:

```text
accelerator capture
  real vLLM MoE forward
    -> CompletionOutput.routed_experts
    -> validated routing artifact (.npz)

hardware-free replay
  vLLM V1 scheduler.schedule()
    -> exact request/sequence-position rows from the artifact
    -> logical expert placement and GPU-to-node mapping
    -> directed GPU-queue-pair aggregates on 64 physical nodes
    -> GOAL -> txt2bin
    -> HTSim ns-TM3, synchronously and blocking
    -> simulated step duration
    -> scheduler.update_from_output() and the next iteration
```

The replay executor does not load model weights, initialize a worker, access a
GPU, or allocate a hardware KV cache. It submits the exact captured prompt IDs
and feeds each captured decode-input ID back into the logical scheduler. Only
the final sampled output uses a sentinel because that output was never processed
by the captured model and therefore has no routing row. Token IDs select rows;
they never generate or alter network traffic.

## Correctness boundary

A token ID is not enough to derive MoE traffic. Expert choices depend on the
model weights and revision, the token's contextual hidden state, its sequence
position, the layer, numerical behavior, and the router implementation. Given
only token ID `x`, a hardware-free scheduler cannot reconstruct those choices.
The same ID can therefore choose different experts at another position,
context, or layer.

`capture_vllm_routing.py` therefore runs actual inference on accelerators with
vLLM's built-in `enable_return_routed_experts=True` support. The hardware-free
loop subsequently consumes the captured rows without sampling experts,
inventing destinations, scaling the batch, or imposing a minimum token count.
For each scheduler step, stable request-order indices and the contiguous
sequence positions
`[num_computed_tokens_before, num_computed_tokens_before +
num_scheduled_tokens)` must exist exactly. A missing row, phase mismatch, or
token-content mismatch fails closed. Each request manifest includes the exact
artifact token IDs scheduled in that interval.

The previous random destination generator, `--minimum-tokens-per-rank`, and the
policy that forced a small batch to exercise every GPU are invalid for model
traffic studies. The application artifacts formerly stored under
`reference_results/wideep_64x8_61layer/` were produced by that revoked method
and have been removed; they must not be cited or compared with observed-route
what-if results.

## Routing artifact contract

The compressed NPZ artifact contains:

- a captured request-ID dictionary, stable input-order request indices, and one
  row per processed token;
- request index, sequence position, exact token ID and prefill/decode phase;
- prompt and generated-token counts for every captured request;
- the declared source GPU rank, labeled `declared-single-source`;
- logical expert IDs with shape `[token, MoE layer, top-k]` and the corresponding
  hidden-layer IDs;
- a layer-dependent logical-expert-to-GPU map and a GPU-to-physical-node map;
- declared dispatch and combine application bytes for every routed assignment;
- model, revision, vLLM version, capture command, timestamp, placement
  provenance, and user metadata; and
- a canonical content SHA-256 covering metadata and arrays.

Loading verifies the schema, shapes, ranges, and content hash. Each scheduler
manifest additionally records the artifact path and its file SHA-256, so an
iteration can be tied to the exact input file. Preserve the artifact, placement
JSON, model revision, prompt set, simulator binaries, topology, and run output
together for a reproducible result.

Those hashes prove content integrity, not capture authenticity. The NPZ
provenance is a self-asserted record written by the capture command; an
arbitrary caller can construct an NPZ containing the same strings. Archive the
capture command/log and trusted accelerator environment with the artifact when
the origin matters.

Only an externally declared, unsharded, non-replicated static placement what-if
is supported. Artifacts label it
`declared-unsharded-non-replicated-static-what-if`; the placement is not read
back from the vLLM workers. Capture disables EPLB because the public
`routed_experts` result contains logical expert IDs, not the physical replica
selected by dynamic EPLB. `CompletionOutput` also does not expose physical
source ownership, so one capture invocation assigns `--source-gpu-rank` to all
rows and labels that ownership `declared-single-source`.

The captured logical router decisions are real. The resulting source ownership,
placement, and node flows are declared projections and are not measurements of
fleet-wide or DeepEP physical traffic. Do not use this workflow to claim actual
multi-rank source distribution, runtime expert placement, replicated-expert
selection, or dynamic EPLB traffic.

The placement JSON is an object containing `expert_to_gpu_rank` (or
`expert_to_gpu`) as one of:

- `[experts]`, for one static map shared by every MoE layer;
- `[moe_layers, experts]`, for a layer-dependent map; or
- an object keyed by hidden-layer ID.

It should also contain `gpu_rank_to_node`. Alternatively, pass
`--gpu-rank-to-node` or derive the mapping with `--gpus-per-node`.

## Capture real logical routes in vLLM

Run capture on a supported accelerator host from the ATLAHS repository root.
No vLLM patch is needed for logical expert choices: the checked-out vLLM
already exposes them through `enable_return_routed_experts=True`. The missing
upstream interface is physical provenance—per-worker source ownership and the
actual runtime expert/replica placement. Until vLLM exports those fields, this
handoff must remain a declared physical what-if rather than measured DeepEP
traffic.

The following runnable command uses the two committed prompts, four generated
tokens, a declared static placement what-if, and rows assigned to the single
declared source at global GPU rank 0. Their tokenizer-dependent context lengths
are measured and stored in the artifact; the command does not prescribe them:

```bash
PYTHONPATH=apps/ai/vllm apps/ai/vllm/.venv/bin/python \
  -m apps.ai.closed_loop.capture_vllm_routing \
  --model deepseek-ai/DeepSeek-V3 \
  --prompts-file apps/ai/closed_loop/workloads/two-prompts.json \
  --output artifacts/deepseek-v3-routes.npz \
  --max-new-tokens 4 \
  --max-model-len 128 \
  --tensor-parallel-size 8 \
  --all2all-backend deepep_high_throughput \
  --source-gpu-rank 0 \
  --placement apps/ai/closed_loop/configs/deepseek-v3-wideep-64x8-static-what-if.json \
  --gpus-per-node 8 \
  --dispatch-payload-bytes 7168 \
  --combine-payload-bytes 14336 \
  --enforce-eager \
  --ignore-eos
```

Use `--prompt` repeatedly instead of `--prompts-file` when convenient. Add
`--revision` with an immutable model commit for archival runs. If the model
configuration does not expose an unambiguous MoE layout, provide sorted actual
hidden-layer IDs with `--moe-layer-ids` rather than guessing.

The capture requires an explicit DeepEP all-to-all backend because the replay
projects one activation copy per unique destination GPU rank. This records the
configured backend; it still does not observe DeepEP's per-peer descriptors,
physical source rank, or exact bytes. The vLLM default
`allgather_reducescatter` is rejected rather than silently interpreted as
WideEP traffic.

The payload fields are not captured by vLLM. Artifacts label their origin
`declared-cli-not-captured`, and every result remains comparison-ineligible for
that reason. The example values are illustrative: 7168 bytes assumes one FP8 activation
element for each of 7168 hidden dimensions, and 14336 bytes assumes a BF16
combine payload. The real byte count may also include scales, alignment,
metadata, or a different data type. Measure the communication backend and pass
its application payload per token per destination GPU rank. Incorrect payload
semantics directly invalidate the simulated latency.

Routes cover all prompt tokens and all but the final sampled token. Thus
`--max-new-tokens 4` captures the prompt forward plus the three decode inputs
needed to produce four output tokens. Replay reads the exact prompt token IDs
and per-request generated-token counts from the artifact. vLLM's generated
request-ID suffix changes across runs, so replay joins on the stable input-order
index rather than that ephemeral string. `--requests`, `--prompt-tokens`,
`--prompt-lengths`, and `--output-tokens` are optional validation gates; they do
not synthesize or override the captured workload.

## Declared 64-node WideEP mapping what-if

The canonical topology what-if has 64 physical RNIC nodes with eight declared
GPU ranks per node, for 512 global GPU ranks. The artifact maps GPU rank `r` to
physical node `r // 8`, unless an explicit mapping says otherwise. HTSim
receives 64 RNIC endpoints, not 512 independent NIC endpoints. This mapping
does not make the single-source capture a 512-GPU physical traffic trace.
The committed 256-expert example places one expert on each even-numbered GPU
rank, so half of the 512 declared ranks hold no expert; this is an explicit
non-replicated placement what-if, not a measured production layout.

Traffic aggregation follows these rules:

- same-node dispatch and combine traffic is omitted from the RNIC model;
- repeated expert assignments on the same destination GPU rank send one
  activation copy for that token;
- distinct destination GPU ranks on the same remote node remain distinct
  activation copies; and
- those copies are summed only within the same layer, phase, source GPU rank,
  and destination GPU rank; distinct GPU queue pairs remain distinct even when
  they share a physical RNIC node.

Concretely, for every selected token row and actual MoE layer, replay maps each
captured logical top-k expert through the placement snapshot, takes the unique
destination GPU ranks, adds one configured dispatch payload to each remote
rank, and adds the corresponding reverse combine payload. It maps each GPU
queue pair onto its physical source/destination nodes; absent pairs remain
absent. The GOAL graph tracks dispatch/combine causality per GPU rank, while
HTSim still exposes exactly 64 physical NIC endpoints. A prefill of length `L`
contributes `L` routed input rows, while a normal decode step contributes one
row per active request. Context length also
changes the hidden states and thus the captured routes, but attention/KV-cache
traffic is outside this MoE-only handoff.

For token row `t`, layer `l`, declared source GPU `s`, and the set `G(t,l)` of
unique destination GPU ranks selected by the captured experts, the handoff is:

```text
for g in G(t,l), when node(g) != node(s):
    dispatch_bytes[l,s,g] += configured_dispatch_payload(t,l,g)
    combine_bytes[l,g,s]  += configured_combine_payload(t,l,g)
```

The token ID is only a content-integrity key for row `(request, position)`.
`G(t,l)` comes from the contextual vLLM model forward; it is never derived from
the integer token ID alone.

The directed GPU-pair label keeps aggregates separate in the manifest and
gives every GOAL message a distinct tag. HTSim does not consume that label as
a persistent QP or membership identity: every GOAL `send` still creates a
fresh finite transport flow on the corresponding physical node pair.

Omitting same-node traffic assumes that local NVLink or equivalent traffic is
outside the latency scope. It is not free in a real system and needs a separate
model if it is material. Deduplication also assumes DeepEP-style one-copy-per-
destination-rank behavior; verify it against the communication implementation
used by the capture. Payload bytes are per destination GPU copy, not per expert
assignment and not per already-aggregated GPU queue-pair flow.

If every selected destination is on the source node, the handoff emits an exact
empty fabric-flow set, skips `txt2bin` and HTSim, records
`no_fabric_work=true`, and advances the scheduler by zero modeled network time.
It does not invent a positive delay. Total/local/remote expert assignments and
deduplicated destination-copy counts are recorded and must reconcile with
`tokens × MoE layers × top-k` and the emitted dispatch flows.

## Canonical network contract

Use `presets/clos_64_400g.topo` for both transports. It describes 64 physical
nodes on an 8-leaf by 8-spine nonoversubscribed Clos: every leaf has eight
400-Gbit/s node links and one 400-Gbit/s link to each of eight spines.

The canonical common network contract is:

| Parameter | Value |
|---|---:|
| Physical RNIC endpoints | 64 |
| GPUs per physical node | 8 |
| Link rate | 400 Gbit/s |
| Maximum wire packet | 4160 bytes |
| Data header | 64 bytes |
| Data payload | 4096 bytes |
| ns-TM3 shared buffer | 64 MiB |

The topology file does not configure every packet or buffer parameter. Build
and invoke both HTSim binaries with the same contract, and record their commit
and SHA-256. The transport-only reference in
`reference_results/rnic_64node_dag32m_validation/` records one exploratory run
of this contract on a common 64-node recursive-doubling DAG; it is not a vLLM
TTFT/TTOT result. Only its summary and hashes are committed here, not the GOAL,
logs, completion CSVs, or binaries, so this checkout alone cannot independently
verify the recorded measurements.

Reproducibility limitation: the public ATLAHS tree's checked-in
`sim/htsim-backend` does not yet contain the RNIC-CN/DCQCN completion-audit
executables required by this driver. The validated binaries came from a
separate development HTSim revision. Until that revision is published and
pinned as an ATLAHS dependency, a fresh public checkout cannot reproduce the
packet runs from source; executable SHA-256 values identify only the binaries
that were actually used.

## Run the blocking scheduler loop

The two commands below must use the same routing artifact, topology, scheduler
arguments, and HTSim revision. Only the transport backend and corresponding
binary change. They assume the two-request, four-output-token capture above;
the prompt lengths come from that artifact.

DCQCN:

```bash
PYTHONPATH=apps/ai/vllm apps/ai/vllm/.venv/bin/python \
  -m apps.ai.closed_loop.run_vllm_example \
  --model facebook/opt-125m \
  --model-revision <immutable-model-commit> \
  --routing-trace artifacts/deepseek-v3-routes.npz \
  --output-dir results/deepseek-v3-dcqcn \
  --htsim-bin /path/to/htsim_dcqcn_atlahs \
  --txt2bin /path/to/txt2bin \
  --backend dcqcn \
  --htsim-revision <immutable-commit> \
  --topology apps/ai/closed_loop/presets/clos_64_400g.topo \
  --seed 7 \
  --max-num-batched-tokens 16
```

RNIC-CN:

```bash
PYTHONPATH=apps/ai/vllm apps/ai/vllm/.venv/bin/python \
  -m apps.ai.closed_loop.run_vllm_example \
  --model facebook/opt-125m \
  --model-revision <immutable-model-commit> \
  --routing-trace artifacts/deepseek-v3-routes.npz \
  --output-dir results/deepseek-v3-rnic-cn \
  --htsim-bin /path/to/htsim_rnic \
  --txt2bin /path/to/txt2bin \
  --backend rnic-cn \
  --htsim-revision <immutable-commit> \
  --topology apps/ai/closed_loop/presets/clos_64_400g.topo \
  --seed 7 \
  --max-num-batched-tokens 16
```

`facebook/opt-125m` supplies a small scheduler-shell configuration; its weights
are not loaded and it does not generate traffic. The replay loads exact prompt
IDs from the artifact and constructs one `SamplingParams` per request using the
captured output count. The captured MoE artifact is the sole traffic source.
Add `--requests 2 --output-tokens 4` only when those values should be checked
against the artifact. Use `--prompt-lengths N,M` after inspecting the captured
lengths; nonuniform captures need no shape flags.
Add `--state-trace` for debugging, not for timed comparisons.
`--min-wall-time-s` is a fail-closed smoke check for a simulator that returned
implausibly quickly; it is not a performance threshold.

For a nonempty fabric-flow set, HTSim runs synchronously once per vLLM scheduler
iteration. Packet-level wall
time should normally be orders of magnitude greater than simulated cluster
time. A run that advances without an iteration directory, a completed HTSim
result, and positive virtual progress is invalid. The sole zero-time exception
is a validated empty flow multiset. Simulator wall time is only an
experiment-cost diagnostic, not serving latency.

## TTFT and TTOT

`request-metrics.csv` reports TTFT and TTOT on the
`htsim_virtual_time` basis. For a request, the executor accumulates each
blocking HTSim step duration in which that request is scheduled; TTFT ends at
its first logical sampled token and TTOT at its final logical sampled token.
`scheduled_service_wall_ttft_s` and `scheduled_service_wall_ttot_s` separately
record local wall time beginning when the scheduler first selects the request.
They exclude frontend arrival-to-schedule queueing and are not end-to-end wall
TTFT/TTOT.

These virtual metrics cover only operations represented in the generated GOAL,
currently the modeled inter-node MoE dispatch/combine traffic. The generated
GOAL contains no synthetic calculation delay. These metrics do not include
pre-schedule frontend queuing, tokenization, attention and dense kernels,
KV-cache access, sampling, local GPU
communication, or any other omitted model/network work. Always report the
`latency_basis` and `latency_scope` columns with a result; do not present these
values as end-to-end production serving latency.

Render each result after it completes:

```bash
apps/ai/vllm/.venv/bin/python \
  -m apps.ai.closed_loop.plot_metrics \
  results/deepseek-v3-dcqcn/request-metrics.csv \
  --output results/deepseek-v3-dcqcn/ttft-ttot.svg

apps/ai/vllm/.venv/bin/python \
  -m apps.ai.closed_loop.plot_metrics \
  results/deepseek-v3-rnic-cn/request-metrics.csv \
  --output results/deepseek-v3-rnic-cn/ttft-ttot.svg
```

Backend grouping fails closed because the current runs are not scientifically
comparable. For diagnostic visualization only, combine the two completed
metrics files without changing their header and pass
`--group-by backend --allow-exploratory-comparison`. The resulting plot is visibly marked
`EXPLORATORY—NOT ELIGIBLE FOR BACKEND COMPARISON`.
Even that override requires one identical `comparison_key_sha256`, covering the
routing artifact, topology, common network contract, HTSim source revision,
base-plus-iteration RNG seed schedule, `txt2bin`, vLLM source revision, and
scheduler configuration. Every request row
also carries the full run-manifest hash, binary hashes/revisions, scheduler-shell
model, and batching limit.

## Validation gate

An application comparison is eligible for interpretation only after all of the
following are true:

1. The route artifact comes from actual accelerator inference, its canonical
   content hash verifies, and its model revision, prompts, physical source
   ownership, physical placement, and payload semantics are documented. The
   current declared-single-source/static-placement projection does not satisfy
   this gate for fleet-wide claims.
2. Every scheduler request and exact sequence position is present. There is no
   token floor, random route, extrapolation, or fleet-size inflation.
3. Both backends use the same 64-node topology, 400-Gbit/s links, packet format,
   64-MiB buffer contract, workload artifact, and scheduler parameters.
4. Every GOAL send and receive completes, simulated time is positive, the
   simulator reaches physical quiescence, and loss/repair/late-packet counters
   plus the backend's transport/fabric/control/pacing semantics are present in
   the audit manifest and explained. An exact empty fabric step is recorded as
   zero time without running HTSim.
5. The common transport-only validation DAG passes for both binaries before an
   application workload is compared.
6. RNIC-CN connection-lifetime semantics are made equivalent to the intended
   deployment.
7. Both backends use the same completion endpoint. The current RNIC-CN CSV
   marks receiver final-data delivery, while DCQCN marks the sender receiving
   the final ACK; those measurements are not normalized today.

The last two gates are currently unresolved for application traffic. Each GOAL
`send` creates a finite HTSim flow, so RNIC-CN can be charged a new
DECLARE/ACCEPT exchange for every short MoE message. A deployed RNIC may reuse
persistent transport membership and control state across scheduler iterations
or layers. Until the simulator either implements that reuse or the experiment
justifies fresh setup per message, application-level RNIC-CN versus DCQCN
TTFT/TTOT is exploratory and must not be reported as an authoritative transport
comparison.

Every simulator result therefore records
`comparison_eligibility.eligible=false`, the machine-readable reasons, exact
completion-flow validation, physical-quiescence evidence, commands, binary and
artifact SHA-256 hashes, source-rank coverage, and the selected dependency
model. `status=completed` means the simulator execution passed; it does not
mean the two transports are scientifically comparable.

Each valid run retains the scheduler manifest, artifact path and hash,
generated GOAL text and binary, node-flow manifest, exact simulator command,
HTSim log and completion/state data, per-iteration result, timing CSVs, and the
TTFT/TTOT plot and JSON summary.
Executables, topology, and routing inputs are hashed before launch and checked
again afterward; a mid-run change rejects the step. `run-manifest.json` binds
request metrics to the immutable run and backend-independent comparison key.

# Consistency and safety results (v2 independent benchmark and switch)

The owner's subsequent instruction replaces the old wait-for-completion policy:
bounded TRAIN-only benchmark-only execution is now permitted before original
completion. Formal fresh StageA requires separate full input auditing, a sealed
positive timing plan, current CPU evidence and real GPU zero-update native PASS.
An explicit shared-GPU scenario retains at least2x total-time allowance; no shared
measurement is relabelled exclusive. No original process is controlled by code.
The new final evaluation entrypoint seals all16 fixed final FT models before
enabling exact VAL-manifest/image access; TEST and raw attribute tables stay denied.
The owner subsequently confirmed the original job stopped/exited without an
intermediate checkpoint. `--original-unavailable` therefore compares two full
100-epoch restarts, not an imaginary recoverable52-epoch state. Historical speed
uses the last log timestamp, excludes later idle time, and discounts the old
restart reference by10%. Stale logs do not produce a claimed live ETA.

Implementation is isolated in `awa2_c3t_fast/`. The original live StageA's23
pinned source/configuration files, RUN identity, v2 protocol and data PASS were
checked against the original RUN receipt. They were not edited. No command
attached to, signalled, restarted or reconfigured that job. No real training
image or pretrained model tensor was read by the synthetic checks. No CUDA
context, GPU training, GPU inference or formal experiment was executed by Codex.

Machine-readable evidence is `checks/CPU_REPORT.json` and
`checks/STATIC_AND_LIVE_PROTECTION.json`. The report binds all new Python source
hashes; owner native/training entrypoints reject a stale CPU report.

| Check | CPU outcome | Limit |
|---|---|---|
| Original vs fast StageA loss and all parameter gradients | Exact equality in fixture; max error0 | Tiny frozen visual substitute,85 native concepts/50 tasks/32-D contexts |
| Three consecutive original vs fast SGD updates | Model, momentum and scheduler state exact | CPU only; no real ResNet34 accuracy claim |
| Original random StageA transform vs worker-safe transform | Exact fixture pixels | Same library versions required |
| Original CUB primary/secondary views vs canonical cache lookup | Exact pixels across2 epochs | Real ResNet/DINO cached features need owner native comparison |
| Single-pass frozen spatial-map reuse |2 reference layer4 calls vs1 fast | Only within same image forward, no augmented-view replacement |
| Worker0 vs spawn2 persistent | Same pixel/ID/seed sequence over2 epochs | Does not certify arbitrary libraries, hardware or worker-count settings |
| Full vs checkpoint resume, workers0/2 | Exact model/optimizer/scheduler/main RNG/loader RNG/data trace at cuts1,3,4 | Fixture tests, not CUDA execution |
| Production engine resume | Exact final state, cursor, exposures and RNG at cuts1,2 | Small stochastic model to keep CPU/disk cost low |
| Partial checkpoint generation | Incomplete new generation ignored; committed pointer loads | Local POSIX filesystem durability assumed |
| Native FT parameter scope |5,976,819 trainable parameters | Same B/C/D/M; no learned CUB checkpoint transplanted |
| C3T Top1/Top3 | Analytical vs autograd context gradients within1e-7; direct head/probability gradients absent | Actual original objective used on synthetic native contexts |
| Base CE/KL/BCE | Equal at identical model/input state across arms | Later training trajectories naturally diverge |
| Frozen FC gradient | Adapter receives base loss gradient through frozen FC | FC weights remain frozen; auxiliary head weights detached only in C3T |
| Access boundary | Simulated VAL/TEST/raw attribute/unapproved checkpoint requests denied; guarded fixture workers exercised | Owner runtime guards stay enabled |
| Legacy default guards | All4 legacy defaults reject before torch import while original incomplete | Explicit short benchmark and approved fresh paths are separate capabilities |
| Short benchmark | CPU loader/augmentation/native forward/backward/finite checks; optimizer.step tripwire passes; model/BN unchanged | Real GPU throughput remains owner-only |
| Timing policy | Budget/threshold boundaries, counterfactual baseline and shared2x acceptance tested | Scenario estimates are not exclusive GPU measurements |
| Final evaluation | Fixed metric known cases, four-seed ddof1 and paired differences, missing model STOP and scoped VAL audit simulated | No real VAL/TEST read or performance score generated |

The fixed StageA budget is100 epochs,46,500 SGD updates, batch64/drop_last.
Each FT arm uses20 epochs,9,320 Adam updates including each last batch of13.
All16 FT models use one selected audited final StageA100, fixed L150, paired schedules
and views, and the same FP32 losses/weights. They retain the original CUB
RandomState schedule family, seed arithmetic, zero adapter RNG isolation and
eval module modes. No AMP, TF32, clipping, budget reduction or VAL tuning.

Hashing/CSV reduction and sampled norms are diagnostics changes with no graph
input. Combined finite-gradient checks retain the original failure predicate.
Eliminating the duplicate frozen pass is algebraically equivalent. CUDA kernel
rounding, caching with different extraction batch grouping, and multiprocessing
across environments must **not** be described as universally bitwise identical.
Owner native gates compare actual losses/gradients and cached/direct features
using declared tolerances and fail instead of silently adjusting the protocol.

Checkpoint fixes include both mid-epoch and persistent-worker epoch-boundary
base-seed consumption. A yielded/prefetched sampler cursor is not a consumed
optimizer cursor. Resume stores and verifies the latter, schedule hash and all
necessary stochastic state. Epoch scheduler is finalized once before the
epoch-boundary checkpoint. Latest checkpoint is an atomic pointer to an already
durable payload and sidecar; two generations remain. Final checkpoint selection
is always the declared final epoch. Runtime/core failures block that new run;
explicit owner interruption can resume a durable snapshot with identical settings.

GPU numerical gates, throughput, memory and wall-time measurements are
**PENDING_OWNER**. No speed multiplier is claimed. The optimized code cannot
accelerate or recover the unsaved state of the currently running old process.
Either the original completed StageA100 or an audited independent fast StageA100
can initialize all16 paired FT models. Timing alone selects this implementation
path before scores are read; no accuracy-based initialization/seed selection.

AwA2 attributes remain class-level proxies derived for training only from L150.
No image-level concept faithfulness claim and no exclusion of ImageNet/LVD142M
pretraining overlap is implied. See the unchanged original protocol review for
the full dataset/split provenance.

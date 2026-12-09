# AwA2 throughput audit, 2026-11-17 (v2 switch workflow)

This package never edits the existing StageA's sources, configuration, caches,
logs or checkpoint and never stops/restarts that process. Under the owner's new
instruction, `benchmark_only` may run a bounded real-TRAIN zero-update probe
before old StageA completion. A separate positively budgeted fresh-run path may
start with full input/CPU/native checks. Legacy defaults remain gated. No change
can accelerate the already-running process in place. See RUN_BY_OWNER.md for the
current switch decision, source selection, full FT and final VAL commands.

## Batch costs established by source inspection

| Operation | Existing implementation | Necessary? | Independent implementation |
|---|---|---|---|
| Raw image SHA256 | `TrainImages.__getitem__`, every access | Identity audit, not loss | Full TRAIN identity scan once before new run, bind v2 duplicate report; require immutable data thereafter |
| Full augmented pixel SHA256 | `stagea.train`, every batch, `array_digest(raw[0].numpy())` | Diagnostic | Sample only at fixed diagnostic intervals; full permutation and exposure counts remain |
| Gradient norms | `stagea_model.gradients`, every parameter, every batch | Monitoring; no clipping | Fixed interval; retain missing/nonfinite-gradient STOP every batch, combine device flags before host read |
| Frozen ResNet34 | Native `_forward` then `unlabeled_image_encoder`, twice on same input | Both task and spatial paths required | Reuse the current forward's layer4 map; no cross-step cache and no replacement of random views |
| GPU host synchronization | Per-tensor `bool(isfinite(...))`, `float(sum(...))`, four scalar losses, masks, pseudo diagnostics, sklearn metrics | Finite checks required; most metrics diagnostic | Group finite checks; sample norms/scalars; device loss accumulation; no sklearn during training |
| Disk logging | Per-batch CSV with full IDs, hashes and JSON; flush per epoch | Audit required, detailed batch metrics optional | Full fixed schedule/exposures plus sparse diagnostic CSV and epoch reports; atomic resumable checkpoint adds bounded I/O |
| Image loading | `num_workers=0`; serial PIL decode/jitter/crop; blocking copy | Augmentation itself required | Configurable spawn workers/persistence/prefetch/pinning; explicit epoch/index keys and unchanged per-image seed |
| DINOv2 | Absent from StageA; ResNet50 KNN loaded once before training | No DINO optimization applicable to StageA | Future FT caches only the two explicitly defined center-crop/flip views; zero DINO forward inside FT batches |

One StageA batch's pixel hash copies 64×3×299×299×4 = 68,659,968 bytes
(65.48 MiB). Across 46,500 updates this alone scans about 3.19 TB of tensor
bytes, in addition to JPEG hashes. Gradient checking/norms trigger roughly two
host synchronizations per trainable tensor (176 tensors), before loss metrics.
These are source-derived costs, **not measured attribution or a promised speedup**.
Two CNN calls and serial decoding may also dominate. Owner benchmarks are needed.

## Fixed scientific contract

TRAIN=29,773, L=150; StageA: batch64/drop_last, 100×465=46,500 SGD updates,
2,976,000 exposures, original seed0, FP32, no AMP/TF32/clipping. Scheduler remains
ReduceLROnPlateau on the **last TRAIN batch loss**, once per epoch. KNN and element
BCE weights stay unchanged. Positive/negative contexts remain 32-D. Backbone/FC/BN
remain frozen; spatial FC is trainable during StageA. No VAL/TEST reads.

FT: all B/C/D/M and FT0–3; batch64 including final13, 20×466=9,320 updates/model,
149,120 updates across16 models. Same final StageA100 for every arm. Original
CE+.05KL+.1BCE and .1 auxiliary; fixed final epoch20 only. No seed selection.
Existing AwA2 FT was a declared protocol/reference, not an executable completed
experiment; this package adds its independent implementation and mandatory gates.

## Equivalence limits and STOP conditions

Removing hashing/diagnostics does not enter the training graph. Combining finite
flags preserves the STOP condition. Reusing an eval/frozen layer4 map preserves
the computation mathematically; floating-point equality must be checked on the
owner's actual CUDA backend. CPU fixture equality is not a CUDA certificate.
Multiworker views use the exact original stateless torch seed per `(epoch,ID)`;
workers never rely on an epoch field mutated only in the parent. Same torchvision,
Pillow and torch versions are required. No general cross-platform bitwise claim.

Checkpoint cursor counts **consumed optimizer updates**, never prefetched items.
Save all model/optimizer/scheduler states, main RNGs, loader generator, schedule,
epoch sums, exposures and next committed batch. Resume verifies input/source and
configuration identity. Final-epoch selection is unchanged. CPU uninterrupted vs
resume tests must pass; owner native comparison must pass before new training.

STOP on changed data/resources/source/config, invalid L permissions, nonfinite
loss/gradient, frozen-state mutation, budget drift, missing native PASS, incomplete
selected StageA for FT, missing fresh-run input/timing approval, incompatible
resume, or numerical mismatch. Do not auto-repair.
No performance-based changes to weights/epochs/seeds. Class attribute metrics
remain class-level proxies, not image-level faithfulness.

AMP can accelerate some hardware but changes arithmetic and needs autocast/
GradScaler, an independent protocol and new numerical review; it is disabled.
See [PyTorch DataLoader](https://docs.pytorch.org/docs/stable/data.html),
[reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html), and
[AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).

The short concurrent benchmark caps only its own PyTorch allocator; this is not
a reservation or performance isolation for the original process. See the
[official allocator fraction API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html).
Shared-GPU measurements remain explicitly conditional, including any owner
accepted2x time-budget scenario. SGD step time is budgeted, not measured, because
the benchmark never executes an optimizer update. A full-size dummy momentum
checkpoint uses the actual atomic generation/pointer path and is not resumable
as a formal run. No actual GPU speed result was generated by Codex.

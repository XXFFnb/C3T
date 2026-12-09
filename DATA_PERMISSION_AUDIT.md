# Data Permission Audit

## Audited identity and inherited mapping

The frozen split uses 4,796 TRAIN images, with 600 authorized TRAIN-L images and 1,196 images in the fixed VAL subset. TRAIN-L membership contains exactly three images per class. The 112-concept order is inherited from `data/cub_loader.py::SELECTED_CONCEPTS`; names come from `CONCEPT_SEMANTICS`. Its index/name correspondence is verified against the frozen `concept_order.json`, but the upstream scope used to select 112 of 312 attributes remains unresolved. Disclose that provenance limit.

The existing CUB integrity audit records previous TEST exposure and unresolved provenance for the historical `class_attr_data_10` proxy. New P0 results use raw image-level CUB labels and must not be presented as repairing that history. P1/P2 may use the historical authorized training protocol, with prior VAL exposure and read-only reused checkpoints disclosed. No new experiment opens TEST.

## P0 input permissions

During P0 StageA and fine-tuning, the only raw concept labels read into supervision are certainty-4 binary annotations for the authorized TRAIN-L600 members. All other attribute cells remain masked. Class reference H uses only the three authorized samples in the class and is reliable only for unanimous valid labels. H is zero and unreliable otherwise. Raw TRAIN-U concept targets, legacy class-level values, historical pseudo-labels, historical per-image concept labels, and historical StageA checkpoints are forbidden.

The generated StageA may derive U pseudo-targets from the authorized certainty-4 TRAIN-L targets using the fixed generic ImageNet feature/KNN procedure. This is a newly derived target path. It cannot load historical pseudo-labels or labels from U. Task labels and image pixels from the frozen TRAIN manifest remain available for the classification task.

The StageA explicit intervention path calls the SSCBM parent forward only after constructing finite sanitized targets and an intervention mask bounded by both the L authorization and raw certainty-4 validity masks. The fine-tuning paths likewise require NaN in every invalid target slot, disallow valid targets on U, and audit BCE masks, pseudo-target sources, sample weights, class references, and C3T triples. The code records source hashes and per-update receipts in each new run directory. [P0 runner](strict_cub_supplement/p0_strict/runner.py)

VAL raw image-level annotations may be read by the fixed final evaluator only after the complete 16-endpoint P0 matrix exists. They are evaluation-only and cannot select checkpoints, seeds, thresholds, mappings, or further experiments. TEST images, task labels, attributes, predictions, and metrics are out of scope.

## P0 frozen audit

The reviewed raw annotation source SHA256 is `5ebb9782d589f41a9c046bc7c5b1365e01839308e7cf88cbe83c0fb6d5362d98`. The frozen concept-order SHA256 is `cc958839cf3e9c74d83a0995f755786b59dd1499beb05aab0eadb1ee1fd4dd82`. The saved audit reports 3,345 reliable class-attribute slots out of 22,400, 7,290 ordered class pairs with at least one opposing reliable attribute out of 39,800, and 8,148 potential C3T L image-attribute slots out of 37,682 valid raw L slots. These are pre-model support limits, not actual Top-1/Top-3 training counts.

The raw annotation file has 606 non-five-token records belonging to image IDs 2275 and 9364, neither authorized in TRAIN-L600. The loader reads image and attribute IDs to skip nonmembers, then parses certainty and presence only for authorized members. It does not use nonmember concept values. The exact annotation format irregularity remains disclosed.

## P1/P2 permissions and history reuse

P1/P2 use the historical CUB TRAIN protocol. They do not read TEST. Existing B/C/C3T or B/M checkpoints and previously opened VAL metrics are reused read-only only after fixed endpoint, StageA identity, trainable scope, DINO cache, schedule, optimizer, all 1,500 batch receipts, checkpoint hashes, and evaluation records match. Each reuse is recorded in a new P1/P2 history audit. A mismatch fails closed and is retained as a failure record. The protocol never selects an endpoint by VAL performance.

P1's new margin arms use the same legal-L Top-3 support as C3T. P2's native arms use the historical L-only concept targets and fixed Top-3 class-reference support. All run directories bind hashes for protocol and executable source files.

## Coverage and STOP rules

P0 preflight reports reliable class H coverage, ordered opposing class-pair coverage, potential C3T slots, and actual model-dependent support before VAL. If the raw audit, membership, mapping, TRAIN identity, or nonzero-supervision gate fails, StageA does not start. No certainty, unanimity, or support rule may be loosened after observing coverage or VAL.

P1/P2 stop on a mismatched historical artifact, missing authorized target, incomplete input receipt, wrong checkpoint epoch/update, missing gradient route, nonfinite value, or TEST access attempt. Failures and partial checkpoints remain in their unique run directories. Recovery is permitted only from a matching immutable run identity and epoch-boundary checkpoint.

## Final polarity, NaN, and checkpoint audit

P0, P1, and P2 define each polarity target from class attribute values as `t = H[y,k] - H[r,k]`. Reliability bits only restrict the support mask. They are not subtracted to create `t`. P1/P2 pass the valid masked signs through `multi_competitor_c3t.objective.reduce_terms`, which requires every selected `t` to equal `-1` or `+1`. P0 now applies the same explicit assertion in `p0_strict.objectives.topk_c3t`.

P0 masked BCE first replaces invalid NaN targets with finite zeros before evaluating elementwise BCE, then selects only the valid and authorized loss elements. Its dataset and StageA intervention path also substitute finite values before the parent SSCBM forward. P1/P2 base BCE indexes authorized L rows before BCE, while their loaders retain NaN for U rows and the evidence path rejects any U target use.

P0 StageA starts from generic ImageNet ResNet-34 weights and initializes the remaining model from scratch. Concept class weights derive only from valid raw TRAIN-L annotations. U pseudo-labels derive from a fresh generic ImageNet ResNet-50 KNN whose reference indices are checked against authorized TRAIN-L membership. StageA task samples use unit weights. Explicit interventions require both TRAIN-L authorization and a valid certainty-4 raw target. StageA does not consume class-reference H. The fine-tuning arms use the new StageA endpoint, raw-label masks, and unit task sample weights. The code paths do not load historical `class_attr_data_10`, legacy pseudo-label artifacts, or historical StageA checkpoints.

The final P0 TRAIN-only preflight passed under tag `strict_raw_sign_audit_v5` after binding the objective file separately in its source identity. It reports 3,345 reliable class-attribute slots, 7,290 opposing ordered class pairs, and 8,148 potential C3T L slots. P1 tag `margin_owner_run_v7` passed the history gate with 12 exact-match endpoints across B, C, and C3T-Top3. P2 tag `native_factorial_owner_run_v4` passed with eight exact-match B/M endpoints. The gates compare the shared StageA checkpoint, model and adapter initialization, trainable scope, DINO cache, schedule, all 1,500 update receipts, optimizer budget, epoch-20 checkpoint hashes, and fixed historical evaluation records. These preflights read existing metric records for identity verification and do not rerun validation evaluation or select endpoints. All three audits record `TEST_opened=false`.

The P0 StageA attempt under `strict_raw_sign_audit_v2` stopped at KNN weight normalization. sklearn preserved the float32 feature dtype for cosine distances, so the normalized row-sum error was about `5.96e-8`, above the fixed numerical audit tolerance of `1e-12`. The KNN distances are now promoted to float64 before applying the same inverse-distance-plus-`1e-6` formula and normalization. The attempt under `strict_raw_sign_audit_v3` passed KNN construction, then correctly stopped because its U-only pseudo-BCE input still contained raw L values outside the U mask. This occurred before the first optimizer update. The pseudo-target builder now emits U-only values, and masked BCE accepts the prescribed soft pseudo-targets in `[0,1]` while retaining NaN outside the active mask. CPU regression checks and the TRAIN-only preflight pass under `strict_raw_sign_audit_v5`. The verified generic-feature, neighbor, and weight arrays from v3 are staged in v5 with source/archive hashes recorded. Pseudo-target arrays were regenerated with the current objective implementation. Earlier failed run artifacts remain preserved. Use the new P0 tag above because the source hash changed.

P0 StageA completed in strict_raw_sign_audit_v5 at epoch 100 and update 7400. The FT continuation strict_raw_ft_v6 carries its verified final state. The auxiliary NumPy class-weight array was converted to a tensor for weights-only loading. The copied StageA receipt records both checkpoint digests. FT indexes the frozen raw validity mask by each batch's global TRAIN indices.

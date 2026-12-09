"""Owner-run TRAIN-record audit only. No model/torch/images/optimizer or VAL/TEST access.

Reads frozen M/S training logs and saved TRAIN-L600 masks from D/M/S.
This is a descriptive record analysis, not a new loss or a performance experiment.
No command in this file has been executed by the assistant.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123"
PROTOCOL = "multi-competitor-c3t-stagea0-ft0123-fixed-v1"
SEEDS = (0, 1, 2, 3)
ARMS = ("M", "S")
WEIGHT = 0.1


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def finite(value):
    result = float(value)
    require(math.isfinite(result), "Nonfinite saved scalar; no repair")
    return result


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def input_paths():
    paths = {
        Path(__file__).resolve(),
        RUN / "TRAIN_INPUTS.json",
        RUN / "TRAIN_ONLY_PREFLIGHT.json",
        RUN / "TRAIN_manifest.csv",
        RUN / "TRAIN_L_attribute_members.csv",
        RUN / "TRAIN_DIAGNOSTIC_COMPLETE.json",
        RUN / "train_diagnostic/image_manifest.csv",
        RUN / "train_diagnostic/split_and_permission_audit.json",
        RUN / "train_diagnostic/checkpoint_identities.json",
        RUN / "train_diagnostic/predictions_and_geometry.npz",
        RUN / "train_diagnostic/inference_and_geometry_audit.json",
        RUN / "summary/TRAIN_L600_fixed_coordinate_geometry.csv",
    }
    for seed in SEEDS:
        for arm in ARMS:
            directory = RUN / ("finetune_seed" + str(seed)) / arm
            for name in (
                "training_audit.json", "batch_receipts.csv",
                "auxiliary_gradient_magnitudes.json",
                "TRAIN_actual_class_supervision.csv",
                "TRAIN_actual_concept_supervision.csv",
                "TRAIN_actual_image_slot_supervision.npz"):
                paths.add(directory / name)
    return {p.resolve() for p in paths}


class RecordIO:
    """Restrict project I/O to explicit TRAIN inputs and a new output directory."""
    def __init__(self, output):
        self.output = output.resolve()
        self.inputs = input_paths()
        self.hashes = {}
        self.violations = []
        self.frozen_checkpoint_metadata = {}

    def hook(self, event, args):
        if event in ("subprocess.Popen", "os.system", "socket.connect", "socket.connect_ex"):
            self.violations.append(event)
            raise PermissionError("Record audit forbids processes/network")
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        in_output = path == self.output or self.output in path.parents
        if writing:
            if not in_output:
                self.violations.append(str(path))
                raise PermissionError("Output-only writes required: " + str(path))
            return
        if in_output or path in self.inputs:
            return
        # Python/NumPy may read installed libraries; no project modules are imported.
        if path == ROOT / ".venv" or ROOT / ".venv" in path.parents:
            return
        if path == ROOT or ROOT in path.parents:
            self.violations.append(str(path))
            raise PermissionError("Unregistered project input: " + str(path))
        # Outside-project reads are interpreter/system libraries, never supplied by manifests.

    def path(self, value):
        value = Path(value).resolve()
        require(value in self.inputs, "Input is not on fixed TRAIN whitelist: " + str(value))
        return value

    def digest(self, value):
        value = self.path(value)
        key = value.relative_to(ROOT).as_posix()
        if key not in self.hashes:
            digest = hashlib.sha256()
            with value.open("rb") as stream:
                for block in iter(lambda: stream.read(1048576), b""):
                    digest.update(block)
            self.hashes[key] = digest.hexdigest()
        return self.hashes[key]

    def json(self, value):
        value = self.path(value)
        self.digest(value)
        return json.loads(value.read_text(encoding="utf-8"))

    def csv(self, value):
        value = self.path(value)
        self.digest(value)
        with value.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def save_csv(self, name, rows):
        require(bool(rows), "Empty output table needs explicit review: " + name)
        fields = list(rows[0])
        with (self.output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def save_json(self, name, value):
        with (self.output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")


def identity(io, np):
    frozen = io.json(RUN / "TRAIN_INPUTS.json")
    permission = io.json(RUN / "TRAIN_ONLY_PREFLIGHT.json")
    require(frozen["physical_TRAIN"] == 4796 and frozen["legal_L"] == 600
            and not frozen["VAL_opened"] and not frozen["TEST_opened"]
            and frozen["TRAIN_U_concept_GT_used"] == 0, "Wrong TRAIN provenance")
    require(permission["status"] == "PASS_TRAIN_ONLY_METADATA"
            and permission["contributor_images"] == 600 and permission["classes"] == 200
            and permission["contributors_per_class"] == 3
            and permission["attributes_sha256"] == frozen["attributes_sha256"],
            "Wrong legal-L definition")
    manifest = io.csv(RUN / "TRAIN_manifest.csv")
    require(io.digest(RUN / "TRAIN_manifest.csv") == frozen["TRAIN_manifest_sha256"],
            "TRAIN manifest bytes changed")
    require(len(manifest) == 4796 and [int(r["global_index"]) for r in manifest] == list(range(4796)),
            "Unexpected TRAIN manifest layout")
    ids = np.asarray([r["image_id"] for r in manifest])
    labels = np.asarray([int(r["class_id"]) for r in manifest], dtype=np.int64)
    require(all(r["concept_L"] in ("True", "False") for r in manifest), "Nonbinary permission flag")
    legal = np.asarray([r["concept_L"] == "True" for r in manifest])
    require(len(set(ids.tolist())) == 4796 and int(legal.sum()) == 600
            and ((labels >= 0) & (labels < 200)).all(), "Invalid TRAIN identity")
    members = io.csv(RUN / "TRAIN_L_attribute_members.csv")
    selected = np.flatnonzero(legal)
    require(len(members) == 600 and {int(r["global_index"]) for r in members} == set(selected.tolist()),
            "Legal-L membership mismatch")
    for row in members:
        index = int(row["global_index"])
        require(row["image_id"] == str(ids[index]) and int(row["class_id"]) == int(labels[index]),
                "Legal-L ID/class mismatch")
    require(np.array_equal(np.bincount(labels[legal], minlength=200), np.full(200, 3)),
            "Not three legal L members/class")
    return frozen, permission, ids, labels, legal


def historical(io, np, frozen, ids, labels, legal):
    batches, probes, classes, concepts, samples = [], [], [], [], []
    for seed in SEEDS:
        for arm in ARMS:
            directory = RUN / ("finetune_seed" + str(seed)) / arm
            audit = io.json(directory / "training_audit.json")
            require(audit["status"] == "COMPLETE" and audit["protocol"] == PROTOCOL
                    and audit["stagea_seed"] == 0 and audit["finetune_seed"] == seed
                    and audit["arm"] == arm and audit["epoch"] == 20
                    and audit["optimizer_updates"] == 1500 and audit["extra_weight"] == WEIGHT
                    and audit["attributes_sha256"] == frozen["attributes_sha256"]
                    and not audit["VAL_opened"] and not audit["TEST_opened"]
                    and audit["TRAIN_U_concept_GT_used"] == 0, "Wrong frozen M/S run")
            source = directory / "batch_receipts.csv"
            raw_batches = io.csv(source)
            require(io.digest(source) == audit["batch_receipts_sha256"] and len(raw_batches) == 1500,
                    "Batch receipt identity/budget mismatch")
            for index, row in enumerate(raw_batches):
                require(int(row["global_step"]) == index + 1 and row["arm"] == arm
                        and int(row["epoch"]) == index // 75 + 1
                        and int(row["step"]) == index % 75 + 1,
                        "Batch receipt order/arm mismatch")
                n3, n1 = int(row["eligible_slots"]), int(row["top1_slots"])
                ranks = [int(row["rank" + str(j) + "_valid_triples"]) for j in (1, 2, 3)]
                require(n3 == sum(ranks) and n1 == ranks[0]
                        and int(row["chosen_auxiliary_slots"]) == n3, "Evidence-mass mismatch")
                batches.append(dict(
                    seed=seed, arm=arm, epoch=int(row["epoch"]), step=int(row["step"]),
                    scope="ACTUAL_SAVED_TRAIN_BATCH",
                    N3=n3, N1=n1, unique_slots=int(row["unique_image_concept_slots"]),
                    added_unique_slots=int(row["added_unique_slots"]),
                    counterfactual_M_rank1_coefficient_mass=fraction(WEIGHT * ranks[0], n3),
                    counterfactual_M_rank2_coefficient_mass=fraction(WEIGHT * ranks[1], n3),
                    counterfactual_M_rank3_coefficient_mass=fraction(WEIGHT * ranks[2], n3),
                    actual_S_per_rank_coefficient_mass="NOT AVAILABLE" if arm == "S" else "NOT APPLICABLE",
                    M_per_triple_coefficient=fraction(WEIGHT, n3),
                    counterfactual_Top1_per_term_coefficient=fraction(WEIGHT, n1),
                    rank1_M_to_same_state_Top1_factor=fraction(n1, n3),
                    distinct_chosen_evidence=int(row["distinct_chosen_evidence"]),
                    local_defined_pairs=int(row["local_orientation_defined_pairs"]),
                    local_negative_pairs=int(row["local_orientation_negative_pairs"]),
                    local_near_opposing_pairs=int(row["local_orientation_near_opposing_pairs"]),
                    local_cosine_mean=None if row["local_orientation_cosine_mean"] == "" else finite(
                        row["local_orientation_cosine_mean"]),
                    exact_historical_class_concept_sample_normalized_mass="NOT AVAILABLE",
                    gradient_magnitude_not_equal_coefficient_mass=True))
            records = io.json(directory / "auxiliary_gradient_magnitudes.json")["probes"]
            require([(int(r["epoch"]), int(r["step"])) for r in records]
                    == [(e, 1) for e in range(1, 21)], "Unexpected gradient probe population")
            for row in records:
                require(row["status"] == "PASS" and row["coefficient"] == WEIGHT,
                        "Invalid saved VJP probe")
                probes.append(dict(
                    seed=seed, arm=arm, epoch=row["epoch"], step=row["step"],
                    scope="SAVED_FIRST_BATCH_EACH_EPOCH_NOT_ALL_STEPS",
                    rank_gradient_definition="COUNTERFACTUAL_M_RANK_COMPONENTS_WITH_COMMON_N3",
                    cos_rank1_rank2=row["rank_parameter_cosines"]["1_2"],
                    cos_rank1_rank3=row["rank_parameter_cosines"]["1_3"],
                    cos_rank2_rank3=row["rank_parameter_cosines"]["2_3"],
                    triangle_deficit=row["parameter_cancellation"],
                    cosine_Top1_M=row["Top1_M_cosine"], cosine_M_S=row["M_S_cosine"],
                    valid_triples=row["valid_triples"], unique_slots=row["unique_image_concept_slots"],
                    M_context_norm=row["group_norms"]["M"]["context"],
                    S_context_norm=row["group_norms"]["S"]["context"],
                    Top1_context_norm=row["group_norms"]["Top1"]["context"],
                    M_adapter_linear_norm=row["group_norms"]["M"]["adapter_linear"],
                    S_adapter_linear_norm=row["group_norms"]["S"]["adapter_linear"],
                    Top1_adapter_linear_norm=row["group_norms"]["Top1"]["adapter_linear"],
                    auxiliary_base_dot_or_cosine="NOT AVAILABLE",
                    Adam_preconditioned_conflict="NOT AVAILABLE"))
            raw_classes = io.csv(directory / "TRAIN_actual_class_supervision.csv")
            require(len(raw_classes) == 4000 and {
                (int(r["epoch"]), int(r["class_id"])) for r in raw_classes}
                == {(e, c) for e in range(1, 21) for c in range(200)},
                "Class exposure table incomplete")
            totals = Counter()
            for row in raw_classes:
                totals[int(row["epoch"])] += int(row["eligible_C3T_slots"])
            for row in raw_classes:
                epoch, cls = int(row["epoch"]), int(row["class_id"])
                count = int(row["eligible_C3T_slots"])
                require(int(row["legal_L_images"]) == 3 and count == int(row["chosen_auxiliary_mass"]),
                        "Class counter is not the registered raw mass")
                classes.append(dict(
                    seed=seed, arm=arm, epoch=epoch, class_id=cls,
                    legal_L_images=3, eligible_L_images=int(row["eligible_L_images"]),
                    raw_triple_units=count, raw_epoch_unit_share=fraction(count, totals[epoch]),
                    exact_historical_normalized_loss_coefficient="NOT AVAILABLE",
                    scope="COUNTS_NOT_SUM_OF_0p1_OVER_BATCH_N3"))
            raw_concepts = io.csv(directory / "TRAIN_actual_concept_supervision.csv")
            require([int(r["concept_index"]) for r in raw_concepts] == list(range(112)),
                    "Concept order mismatch")
            for row in raw_concepts:
                count = int(row["potential_C3T_exposures"])
                require(count == int(row["positive_t"]) + int(row["negative_t"]), "Polarity counter mismatch")
                concepts.append(dict(
                    seed=seed, arm=arm, concept_index=int(row["concept_index"]),
                    raw_triple_units=count, positive_t=int(row["positive_t"]),
                    negative_t=int(row["negative_t"]),
                    raw_total_unit_share=fraction(count, audit["eligible_C3T_slot_exposures"]),
                    exact_historical_normalized_loss_coefficient="NOT AVAILABLE"))
            source = directory / "TRAIN_actual_image_slot_supervision.npz"
            io.digest(source)
            with np.load(io.path(source), allow_pickle=False) as packed:
                require(set(packed.files) == {"image_ids", "labels", "legal_L", "potential_C3T_counts"},
                        "Unexpected saved TRAIN exposure schema; stop")
                require(np.array_equal(packed["image_ids"], ids)
                        and np.array_equal(packed["labels"], labels)
                        and np.array_equal(packed["legal_L"], legal), "Exposure-array identity mismatch")
                counts = packed["potential_C3T_counts"]
            require(counts.shape == (4796, 112) and counts.dtype.kind in "iu"
                    and (counts <= 60).all() and (counts >= 0).all()
                    and not counts[~legal].any(), "Invalid/unauthorized exposure array")
            require(int(counts.astype(np.int64).sum()) == audit["eligible_C3T_slot_exposures"],
                    "Exposure array/audit mismatch")
            for index in np.flatnonzero(legal):
                value = counts[index].astype(np.int64)
                samples.append(dict(
                    seed=seed, arm=arm, image_id=str(ids[index]), class_id=int(labels[index]),
                    raw_triple_units=int(value.sum()),
                    concepts_ever_exposed=int((value > 0).sum()),
                    maximum_per_concept_units=int(value.max()),
                    exact_historical_normalized_loss_coefficient="NOT AVAILABLE",
                    raw_counts_cannot_recover_per_step_h_and_N3=True))
    io.save_csv("TRAIN_RANK_BATCH_WEIGHTS.csv", batches)
    io.save_csv("TRAIN_GRADIENT_PROBES.csv", probes)
    io.save_csv("TRAIN_HISTORICAL_CLASS_EXPOSURES.csv", classes)
    io.save_csv("TRAIN_HISTORICAL_CONCEPT_EXPOSURES.csv", concepts)
    io.save_csv("TRAIN_HISTORICAL_IMAGE_EXPOSURES.csv", samples)


def final_same_state(io, np, ids, labels, legal):
    marker = io.json(RUN / "TRAIN_DIAGNOSTIC_COMPLETE.json")
    require(marker["status"] == "COMPLETE" and marker["protocol"] == PROTOCOL
            and marker["stage"] == "train" and marker["directory"] == "train_diagnostic"
            and not marker["TEST_opened"], "Wrong frozen TRAIN collection")
    directory = RUN / "train_diagnostic"
    for name in ("image_manifest.csv", "split_and_permission_audit.json",
                 "checkpoint_identities.json", "predictions_and_geometry.npz",
                 "inference_and_geometry_audit.json"):
        require(io.digest(directory / name) == marker["artifact_sha256"][name],
                "Frozen TRAIN collection changed: " + name)
    permission = io.json(directory / "split_and_permission_audit.json")
    require(not permission["VAL_opened"] and not permission["TEST_opened"]
            and permission["TRAIN_U_concept_GT_used"] == 0, "Wrong final collection permissions")
    manifest = io.csv(directory / "image_manifest.csv")
    selected = np.flatnonzero(legal)
    require(len(manifest) == 600
            and [r["image_id"] for r in manifest] == ids[selected].tolist()
            and [int(r["class_id"]) for r in manifest] == labels[selected].tolist(),
            "Final collection is not the same certified L600 order")
    audits = io.json(directory / "inference_and_geometry_audit.json")
    identities = io.json(directory / "checkpoint_identities.json")
    expected_keys = {"seed" + str(s) + "_" + a for s in SEEDS for a in ("D", "M", "S")}
    require(set(identities) == expected_keys, "Wrong frozen checkpoint metadata population")
    io.frozen_checkpoint_metadata = identities
    mass_rows, rank_rows, local_rows = [], [], []
    with np.load(io.path(directory / "predictions_and_geometry.npz"), allow_pickle=False) as data:
        require(np.array_equal(data["image_ids"], ids[selected])
                and np.array_equal(data["labels"], labels[selected]), "Final TRAIN array identity mismatch")
        # Do not access concept_truth, p, logits, images, features or any model.
        for seed in SEEDS:
            for arm in ("D", "M", "S"):
                key = "seed" + str(seed) + "_" + arm
                info = identities[key]
                require(info["stagea_seed"] == 0 and info["finetune_seed"] == seed
                        and info["arm"] == arm and info["epoch"] == 20
                        and info["optimizer_updates"] == 1500 and info["strict_loaded"]
                        and not info["retrained_here"] and info["all_parameters_frozen_for_collection"],
                        "Wrong original frozen checkpoint metadata")
                if arm in ARMS:
                    source_audit = RUN / ("finetune_seed" + str(seed)) / arm / "training_audit.json"
                    require(info["training_audit_sha256"] == io.digest(source_audit),
                            "Final masks and historical logs use different endpoints")
                mask = data[key + "_Top3_mask"]
                rivals = data[key + "_Top3_rivals"]
                h = data[key + "_Top3_h"]
                first = data[key + "_Top3_first_legal_rank"]
                require(mask.shape == (600, 3, 112) and mask.dtype == np.bool_
                        and rivals.shape == (600, 3) and rivals.dtype.kind in "iu"
                        and ((rivals >= 0) & (rivals < 200)).all()
                        and (rivals != labels[selected, None]).all()
                        and (np.diff(np.sort(rivals, axis=1), axis=1) != 0).all(),
                        "Invalid final Top3 masks/rivals")
                require(np.array_equal(h, mask.sum(1))
                        and np.array_equal(first, np.where(h > 0, mask.argmax(1), -1)),
                        "Stored h/first does not match mask")
                n3, n1 = int(mask.sum()), int(mask[:, 0].sum())
                single = np.zeros(mask.shape, dtype=np.int64)
                for j in range(3):
                    single[:, j] = np.where(first == j, h, 0)
                require(np.array_equal(single.sum(1), h) and not single[~mask].any(),
                        "Same-state S support/mass identity failed")
                triples = h.astype(np.int64)
                top1 = mask[:, 0].astype(np.int64)
                def add_mass(axis, index, a, b, image_id="", class_id=""):
                    mass_rows.append(dict(
                        seed=seed, checkpoint_arm=arm, axis=axis, unit=index,
                        image_id=image_id, class_id=class_id,
                        scope="FROZEN_TRAIN_L600_ONE_GLOBAL_POOL_NOT_HISTORICAL_BATCHES",
                        N3_total=n3, N1_total=n1, raw_triple_units=a, raw_Top1_units=b,
                        counterfactual_M_mass=fraction(WEIGHT * a, n3),
                        counterfactual_S_same_state_mass=fraction(WEIGHT * a, n3),
                        counterfactual_Top1_mass=fraction(WEIGHT * b, n1),
                        rank1_per_term_dilution_factor=fraction(n1, n3),
                        not_a_gradient_magnitude_or_generalization_score=True))
                for cls in range(200):
                    take = labels[selected] == cls
                    add_mass("class", cls, int(triples[take].sum()), int(top1[take].sum()), class_id=cls)
                for k in range(112):
                    add_mass("concept", k, int(triples[:, k].sum()), int(top1[:, k].sum()))
                for i in range(600):
                    add_mass("image", i, int(triples[i].sum()), int(top1[i].sum()),
                             image_id=str(ids[selected[i]]), class_id=int(labels[selected[i]]))
                for j in range(3):
                    rank_rows.append(dict(
                        seed=seed, checkpoint_arm=arm, rank=j + 1, N3=n3, N1=n1,
                        valid_triples=int(mask[:, j].sum()),
                        counterfactual_M_coefficient_mass=fraction(WEIGHT * int(mask[:, j].sum()), n3),
                        counterfactual_S_coefficient_mass=fraction(WEIGHT * int(single[:, j].sum()), n3),
                        scope="FROZEN_TRAIN_L600_ONE_GLOBAL_POOL"))
                require(audits[key]["student_unchanged"] and not audits[key]["GT_in_model_inputs"]
                        and audits[key]["native3584_only"], "Prior collection is not a frozen native audit")
                for batch in audits[key]["final_TRAIN_batches"]:
                    local_rows.append(dict(
                        seed=seed, checkpoint_arm=arm, batch=batch["batch"], images=batch["images"],
                        local_defined_pairs=batch["local_orientation_defined_pairs"],
                        local_negative_pairs=batch["local_orientation_negative_pairs"],
                        local_near_opposing_pairs=batch["local_orientation_near_opposing_pairs"],
                        local_cosine_mean=batch["local_orientation_cosine_mean"],
                        scope="SAVED_FINAL_TRAIN_COLLECTION_BATCH_NOT_A_TRAINING_STEP"))
    io.save_csv("TRAIN_FINAL_SAME_STATE_MASS.csv", mass_rows)
    io.save_csv("TRAIN_FINAL_RANK_MASS.csv", rank_rows)
    io.save_csv("TRAIN_FINAL_LOCAL_ORIENTATIONS.csv", local_rows)
    geometry = io.csv(RUN / "summary/TRAIN_L600_fixed_coordinate_geometry.csv")
    require(len(geometry) == 12 and all(r["scope"] == "TRAIN_L600_FINAL_POSTHOC_Top3" for r in geometry),
            "Wrong common-coordinate table")
    io.save_csv("TRAIN_EXISTING_COMMON_C0_GEOMETRY.csv", geometry)


def execute(output):
    io = RecordIO(output)
    sys.addaudithook(io.hook)
    # NumPy is required only for safe reading of existing TRAIN result arrays.
    import numpy as np
    io.digest(Path(__file__).resolve())
    frozen, permission, ids, labels, legal = identity(io, np)
    historical(io, np, frozen, ids, labels, legal)
    final_same_state(io, np, ids, labels, legal)
    summary = {
        "status": "COMPLETE_RECORDS_ONLY_NO_MODEL",
        "scope": "TRAIN_ONLY_SAVED_LOGS_AND_CERTIFIED_L600_MASKS",
        "stagea_seed": 0, "finetune_seeds": list(SEEDS),
        "historical_arms": list(ARMS), "frozen_final_mask_arms": ["D", "M", "S"],
        "models_loaded": 0, "optimizer_updates": 0, "image_forwards": 0,
        "VAL_opened": False, "TEST_opened": False, "concept_GT_U_read": False,
        "source_sha256": io.hashes, "access_violations": io.violations,
        "prior_frozen_checkpoint_metadata_only_not_new_weight_verification": io.frozen_checkpoint_metadata,
        "not_available": [
            "Historical per-class/concept/image sums of 0.1*h/N3: per-step h was not saved",
            "Historical S per-rank normalized mass: per-step first-legal/h assignment was not saved",
            "Auxiliary-versus-base gradient dot/cosine and Adam-preconditioned gradient conflicts",
            "All-step parameter-rank VJPs: saved probes cover first batch of each epoch only",
            "Per-position magnitude-weighted Context cancellation: no Context vectors in these logs",
            "Any causal explanation of validation gains or prediction of a new method's benefit",
        ],
        "decision": "NO_AUTOMATIC_METHOD_OR_TRAINING_GO; owner reviews descriptive records",
    }
    io.save_json("AUDIT.json", summary)
    (output / "README_RESULTS.md").write_text(
        "# TRAIN记录诊断\n\n"
        "只整理既有TRAIN记录和合法L600保存mask；没有加载模型、图片、特征或执行优化。\n"
        "历史类/概念/图片表是原始三元组计数，不能当作实际归一化梯度质量。\n"
        "FINAL_SAME_STATE表是各冻结端点在全L600单个全局池的反事实系数分布，"
        "不是历史mixed TRAIN batch权重；不用于筛选样本、类别或调参。\n"
        "triangle_deficit不等于负冲突率；已保存参数探针不是所有训练步。\n"
        "AUDIT.json列出无法恢复的量。结果不自动触发新方法或训练。\n",
        encoding="utf-8")
    print("COMPLETE_RECORDS_ONLY_NO_MODEL", output, flush=True)
    print("RETURN_FILES", "AUDIT.json and all TRAIN_*.csv and README_RESULTS.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-tag", help="Output name only; no data/model/hyperparameter selection")
    args = parser.parse_args()
    tag = args.output_tag
    require(tag is None or 0 < len(tag) <= 64 and all(
        c.isascii() and (c.isalnum() or c in "_-") for c in tag), "Invalid output tag")
    output = ROOT / "analysis_results" / ("c3t_train_bottleneck_records" + ("_" + tag if tag else ""))
    require(not output.exists(), "Preserve existing diagnostic output; no overwrite/resume")
    output.mkdir(parents=True, exist_ok=False)
    try:
        execute(output)
    except BaseException as error:
        with (output / "STOPPED.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(status="STOPPED_NO_MODEL_OR_TRAINING",
                           error=repr(error), no_automatic_repair=True), stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        raise


if __name__ == "__main__":
    main()

"""Owner-run audit of saved FT0 records only. No model, dataset, inference or training.

All inputs are an explicit CSV/JSON/source-snapshot allowlist. Checkpoint identities
are read from historical receipts, not independently rehashed. Standard library only.
The assistant has not executed this file or any automated check.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ND = "c3t_no_dino/runs/stagea0_ft0"
DI = "c3t/runs/seed0"
DB = "dino_sscbe/runs/seed0"
ROLES = ("ND_A", "ND_C", "DI_B", "DI_D")
C0 = "84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c"
INITIAL = "219612b598b33f877279b1b53a646250fbe47403498b37b2ede42f293ead2556"
HELPER = "dc2196159e2432f9445b0496e297f1ffe0c16debe5deaebcbccb5c79cf932d4a"
ENDPOINTS = {
    "ND_A": "f0e19203c4a1a5b12b0e0fd153a8a7a39689b8777b731dda03ce6617b4d4fbe3",
    "ND_C": "6b335b7264c68f46477312440206139f7c19cfa1fb454d81d0bc07ade7c8b2f0",
    "DI_B": "39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7",
    "DI_D": "c5bb2f07f7671db8d0e3be875a19f7ff9b2efa05b6ff22b4cec52ad335e535b7",
}
SNAPSHOTS = {
    ND: ("c3t_no_dino/method.py", "c3t_no_dino/run.py", "c3t/method.py",
         "concept_consistent_reweight/native.py", "concept_consistent_reweight/data.py",
         "concept_consistent_reweight/run.py"),
    DI: ("c3t/method.py", "c3t/train.py", "dino_sscbe/method.py",
         "concept_consistent_reweight/native.py"),
    DB: ("dino_sscbe/method.py", "dino_sscbe/train.py",
         "concept_consistent_reweight/native.py"),
}
COMMON_FILES = ("RUN.json", "resolved_protocol.json", "TRAIN_manifest.csv", "concept_order.json")
INPUTS = {f"{run}/{name}" for run in (ND, DI, DB) for name in COMMON_FILES}
INPUTS.update(f"{run}/source_snapshot/{name}" for run, names in SNAPSHOTS.items() for name in names)
INPUTS.update(f"{ND}/{arm}/{name}" for arm in ("A", "C") for name in (
    "NO_DINO_COMPLETE.json", "training_audit.json", "initialization_and_scope.json",
    "PAIRED_INPUT_RECEIPTS.csv", "batch_receipts.csv"))
INPUTS.update(f"{run}/evaluation/{name}" for run, names in (
    (ND, ("EVALUATION_AUDIT.json", "VAL_metrics.csv", "VAL_paired_deltas.csv",
          "VAL_image_predictions.csv", "VAL_paired_image_changes.csv", "VAL_manifest.csv")),
    (DI, ("audit.json", "metrics.csv", "paired_deltas.csv", "VAL_image_predictions.csv",
          "paired_image_changes.csv", "unchanged_B_replay.json")),
    (DB, ("evaluation_audit.json", "metrics.csv", "VAL_image_predictions.csv")),
) for name in names)
INPUTS.update({
    f"{ND}/A/HISTORICAL_F0_REPLAY.json", f"{ND}/NO_DINO_INPUTS.json",
    f"{ND}/TRAIN_identity.json", f"{ND}/TECHNICAL_PASS.json",
    f"{ND}/C/AUXILIARY_LOSSES_AND_COVERAGE.csv", f"{ND}/C/AUXILIARY_GRADIENT_AUDIT.json",
    f"{DI}/train_identity.json", f"{DB}/train_identity.json",
    f"{DI}/student_environment.json", f"{DB}/student_environment.json",
    f"{DI}/D/auxiliary_gradient_magnitudes.json",
})
INPUTS.update(f"{run}/{name}" for run in (ND, DI) for name in (
    "TRAIN_ONLY_PREFLIGHT.json", "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv"))
INPUTS.update(f"{run}/{arm}/{name}" for run, arm in ((DI, "D"), (DB, "B")) for name in (
    "training_audit.json", "initialization_and_scope.json", "batch_receipts.csv",
    "zero_adapter_C0_replay.json"))


def require(condition, message):
    if not condition:
        raise RuntimeError("C3T_DINO_INTERACTION STOP: " + message)


class SavedFiles:
    def __init__(self):
        self.cache = {}

    def read(self, relative):
        require(relative in INPUTS, "input outside fixed allowlist: " + relative)
        path = (ROOT / relative).resolve()
        require(path == ROOT / relative and path.is_relative_to(ROOT), "symlink/path escape")
        require(path.suffix in {".csv", ".json", ".py"} and "test" not in relative.lower(),
                "forbidden input type or split")
        if relative not in self.cache:
            self.cache[relative] = path.read_bytes()
        return self.cache[relative]

    def sha(self, relative):
        return hashlib.sha256(self.read(relative)).hexdigest()

    def obj(self, relative):
        return json.loads(self.read(relative).decode("utf-8-sig"))

    def rows(self, relative):
        rows = list(csv.DictReader(io.StringIO(self.read(relative).decode("utf-8-sig"))))
        require(rows and all(None not in row for row in rows), "empty/malformed CSV: " + relative)
        return rows


def boolean(value):
    require(str(value) in {"True", "False", "1", "0"}, "invalid saved boolean")
    return str(value) in {"True", "1"}


def number(value):
    result = float(value)
    require(math.isfinite(result), "nonfinite saved scalar")
    return result


def close(left, right, message):
    require(math.isclose(number(left), number(right), rel_tol=1e-10, abs_tol=1e-12), message)


def protocol_audit(saved):
    nd = saved.obj(f"{ND}/resolved_protocol.json")
    db = saved.obj(f"{DB}/resolved_protocol.json")
    di = saved.obj(f"{DI}/resolved_protocol.json")
    require(di["original_B"] == db, "C3T original_B config differs from frozen B")
    keys = ("classes", "concepts", "embedding_size", "train", "train_sha256", "val", "val_sha256",
            "train_count", "val_count", "concept_L_count", "concept_L_per_class", "epochs", "batch_size",
            "drop_last", "num_workers", "optimizer", "head_lr", "native_lr", "betas", "eps", "weight_decay",
            "teacher_weight", "concept_weight", "teacher_temperature", "schedule_seed_offset",
            "augmentation_seed_offset", "ce_views", "kl_views", "bce_views", "normalization_mean",
            "normalization_std", "eval_crop_size", "precision", "scheduler", "primary_augmentation",
            "secondary_augmentation", "seed_sources")
    for key in keys:
        require(nd["F0"][key] == db[key], "base protocol mismatch: " + key)
    require(nd["plan"]["stagea_seed"] == nd["plan"]["finetune_seed"] == 0
            and db["seed"] == di["C3T"]["stagea_seed"] == di["C3T"]["finetune_seed"] == 0,
            "wrong seed")
    require(nd["plan"]["extra_weight"] == di["C3T"]["extra_weight"] == .1, "aux coefficient differs")
    manifests = [saved.rows(f"{run}/TRAIN_manifest.csv") for run in (ND, DI, DB)]
    require(manifests[0] == manifests[1] == manifests[2] and len(manifests[0]) == 4796,
            "TRAIN manifests differ")
    require([int(row["global_index"]) for row in manifests[0]] == list(range(4796)), "TRAIN index drift")
    legal = [row for row in manifests[0] if boolean(row["concept_L"])]
    require(len(legal) == 600 and Counter(int(row["class_id"]) for row in legal) == Counter({y: 3 for y in range(200)}),
            "L600 budget differs")
    for run, filename in ((ND, "TRAIN_identity.json"), (DI, "train_identity.json"), (DB, "train_identity.json")):
        require(saved.obj(f"{run}/{filename}")["manifest_sha256"] == saved.sha(f"{run}/TRAIN_manifest.csv"),
                "TRAIN manifest hash differs from identity receipt")
    order = []
    for run in (ND, DI, DB):
        obj = saved.obj(f"{run}/concept_order.json")
        require(obj["runtime_column_reordering"] is False and len(obj["slots"]) == 112, "concept order schema")
        current = []
        for k, row in enumerate(obj["slots"]):
            require(row["native_slot"] == k, "nonsequential concept slot")
            if "raw_attribute_index_zero_based" in row:
                require(row["raw_attribute_index_zero_based"] + 1 == row["raw_attribute_id_one_based"], "raw attribute index")
            current.append((k, row["raw_attribute_id_one_based"], row["name"]))
        order.append(current)
    require(order[0] == order[1] == order[2], "semantic concept order differs")
    for filename in ("TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv"):
        require(saved.rows(f"{ND}/{filename}") == saved.rows(f"{DI}/{filename}"), "TRAIN-L attributes differ")
    for run in (ND, DI):
        meta = saved.obj(f"{run}/TRAIN_ONLY_PREFLIGHT.json")
        require(meta["contributor_images"] == 600 and meta["reliable_class_concept_slots"] == 22400
                and meta["pairs_with_opposite_slots"] == 39800 and meta["TRAIN_U_concept_GT_used"] == 0,
                "wrong legal attribute coverage")
    require(saved.obj(f"{ND}/TRAIN_ONLY_PREFLIGHT.json")["attributes_sha256"] ==
            saved.obj(f"{DI}/TRAIN_ONLY_PREFLIGHT.json")["attributes_sha256"], "different attribute plan identity")
    for run, names in SNAPSHOTS.items():
        pins = saved.obj(f"{run}/RUN.json")["source_sha256"]
        for name in names:
            require(saved.sha(f"{run}/source_snapshot/{name}") == pins[name], "snapshot hash differs: " + name)
    require(saved.obj(f"{ND}/RUN.json")["source_sha256"]["c3t/method.py"] ==
            saved.obj(f"{DI}/RUN.json")["source_sha256"]["c3t/method.py"] == HELPER,
            "not the same original Top1 helper")
    replay = saved.obj(f"{ND}/A/HISTORICAL_F0_REPLAY.json")
    require(replay["status"] == "PASS_EXACT_STATE_REPLAY" and replay["different_state_names"] == []
            and replay["old_state_sha256"] == replay["new_state_sha256"], "F0 state replay not certified")
    budgets, identities = {}, {}
    for role, run, arm in (("ND_A", ND, "A"), ("ND_C", ND, "C"), ("DI_B", DB, "B"), ("DI_D", DI, "D")):
        budget = saved.obj(f"{run}/{arm}/training_audit.json")
        init = saved.obj(f"{run}/{arm}/initialization_and_scope.json")
        require(init["seed"] == 0, "FT seed differs")
        if role.startswith("ND"):
            done = saved.obj(f"{run}/{arm}/NO_DINO_COMPLETE.json")
            require(done["initial_checkpoint_sha256"] == C0 and done["optimizer_updates"] == 1500
                    and done["artifacts_sha256"]["model_epoch20.pt"] == ENDPOINTS[role], "ND endpoint binding")
            for filename in ("training_audit.json", "initialization_and_scope.json", "batch_receipts.csv", "PAIRED_INPUT_RECEIPTS.csv"):
                require(saved.sha(f"{run}/{arm}/{filename}") == done["artifacts_sha256"][filename], "ND receipt hash changed")
            extra_files = (("HISTORICAL_F0_REPLAY.json",) if arm == "A" else
                           ("AUXILIARY_LOSSES_AND_COVERAGE.csv", "AUXILIARY_GRADIENT_AUDIT.json"))
            for filename in extra_files:
                require(saved.sha(f"{run}/{arm}/{filename}") == done["artifacts_sha256"][filename],
                        "ND diagnostic/replay receipt hash changed")
            require(budget["initial_state_sha256"] == INITIAL and budget["optimizer_steps"] == 1500
                    and budget["trainable_count"] == 7892233 and budget["frozen_backbone_and_BN_bitwise_unchanged"],
                    "ND init/budget/freeze mismatch")
        else:
            require(budget["initial_checkpoint_sha256"] == C0 and budget["initial_state_sha256"] == INITIAL
                    and budget["checkpoint_sha256"] == ENDPOINTS[role] and budget["optimizer_updates"] == 1500
                    and budget["trainable_count"] == 8287497 and budget["backbone_fc_BN_bitwise_unchanged"],
                    "DINO init/budget/freeze mismatch")
            require(saved.sha(f"{run}/{arm}/batch_receipts.csv") == budget["batch_receipts_sha256"], "DINO receipt hash changed")
            zero = saved.obj(f"{run}/{arm}/zero_adapter_C0_replay.json")
            require(zero["status"] == "PASS" and zero["all_top1_equal"], "zero adapter replay failed")
        require(budget["physical_image_exposures"] == 95920 and budget["legal_L_BCE_exposures"] == 12000,
                "exposure budget differs")
        budgets[role] = budget
        identities[role] = dict(checkpoint_path=f"{run}/{arm}/model_epoch20.pt",
                                recorded_checkpoint_sha256=ENDPOINTS[role], training_audit=f"{run}/{arm}/training_audit.json",
                                checkpoint_bytes_rehashed=False, trainable_count=budget["trainable_count"])
    require(all(value["data_receipts"] == budgets["ND_A"]["data_receipts"] for value in budgets.values()),
            "20 epoch data/seed/view receipts differ")
    require(budgets["DI_B"]["adapter_initial_sha256"] == budgets["DI_D"]["adapter_initial_sha256"], "adapter initial identity")
    require(budgets["DI_B"]["cache_sha256"] == budgets["DI_D"]["cache_sha256"], "DINO feature cache identity")
    require(saved.obj(f"{ND}/TECHNICAL_PASS.json")["environment"] ==
            saved.obj(f"{DB}/student_environment.json") == saved.obj(f"{DI}/student_environment.json"), "runtime environment differs")
    nd_audit = saved.obj(f"{ND}/evaluation/EVALUATION_AUDIT.json")
    di_audit = saved.obj(f"{DI}/evaluation/audit.json")
    db_audit = saved.obj(f"{DB}/evaluation/evaluation_audit.json")
    require(nd_audit["status"] == di_audit["status"] == db_audit["status"] == "COMPLETE", "incomplete VAL evaluation")
    require(all(audit["TEST_opened"] is False for audit in (nd_audit, di_audit, db_audit)), "evaluation audit scope changed")
    require(nd_audit["checkpoints"]["A"] == ENDPOINTS["ND_A"] and nd_audit["checkpoints"]["C"] == ENDPOINTS["ND_C"]
            and di_audit["checkpoints"]["B"]["sha256"] == ENDPOINTS["DI_B"]
            and di_audit["checkpoints"]["D"]["sha256"] == ENDPOINTS["DI_D"], "evaluation/checkpoint identity differs")
    for arm in ("B", "D"):
        entry = di_audit["checkpoints"][arm]
        require(entry["strict"] is True and entry["epoch"] == 20 and entry["updates"] == 1500,
                "DINO evaluation endpoint was not strict fixed epoch20")
    require(db_audit["checkpoints"]["B"]["checkpoint_sha256"] == ENDPOINTS["DI_B"]
            and db_audit["checkpoints"]["B"]["strict"] is True, "original B evaluation identity differs")
    require(saved.sha(f"{ND}/evaluation/VAL_metrics.csv") == nd_audit["metrics_sha256"], "ND metrics changed")
    return dict(status="SAVED_PROTOCOL_AND_SOURCE_CHECKS_PASS", endpoints=identities,
                common_StageA_checkpoint_sha256=C0, StageA_seed=0, FT_seed=0,
                shared_base_protocol={key: db[key] for key in keys}, recorded_DINO_resources=db["dino"],
                capacity_and_auxiliary_gradient_reach_equal_across_DINO=False,
                interpretation="configuration x C3T descriptive 2x2; pure DINO information mechanism NOT IDENTIFIABLE",
                semantic_concept_order_equal=True, concept_order_JSON_byte_hashes_may_differ=True,
                checkpoint_bytes_rehashed=False, snapshot_scope="explicit key files only; no project imports"), manifests[0]


def train_streams(saved):
    result = {}
    for role, run, arm in (("ND_A", ND, "A"), ("ND_C", ND, "C"), ("DI_B", DB, "B"), ("DI_D", DI, "D")):
        path = f"{run}/{arm}/" + ("PAIRED_INPUT_RECEIPTS.csv" if role.startswith("ND") else "batch_receipts.csv")
        rows = saved.rows(path)
        require(len(rows) == 1500, "TRAIN receipt length")
        canonical = []
        for index, row in enumerate(rows):
            epoch, step = index // 75 + 1, index % 75 + 1
            require((int(row["epoch"]), int(row["step"])) == (epoch, step), "TRAIN receipt order")
            require(int(row["images"]) == (60 if step == 75 else 64), "TRAIN batch size")
            primary = "primary_sha256" if role.startswith("ND") else "primary_pixels_sha256"
            secondary = "secondary_sha256" if role.startswith("ND") else "secondary_pixels_sha256"
            canonical.append((epoch, step, row["indices_sha256"], row["view_seeds_sha256"], row[primary],
                              row[secondary], int(row["L_images"]), int(row["images"])))
        result[role] = canonical
    require(all(rows == result["ND_A"] for rows in result.values()), "cross-configuration actual TRAIN pixel stream differs")
    return dict(status="PASS_ALL_1500_BATCHES_FOUR_ENDPOINTS", fields=("epoch", "step", "indices", "view_seeds",
                "primary_pixels", "secondary_pixels", "L_images", "images"), DINO_absent_groups_have_no_feature_cache=True)


def prediction_map(rows, column, arm):
    selected = [row for row in rows if row[column] == arm]
    require(len(selected) == 1198, "not VAL1198 for " + arm)
    mapped = {}
    for row in selected:
        image_id = row["image_id"]
        label, pred = int(row["class_id"]), int(row["prediction"])
        require(image_id not in mapped and 0 <= label < 200 and 0 <= pred < 200, "invalid prediction ID/class")
        require(boolean(row["correct"]) == (label == pred), "saved correctness inconsistent")
        mapped[image_id] = row
    require({int(row["class_id"]) for row in mapped.values()} == set(range(200)), "class coverage")
    return mapped


def task_metrics(mapping):
    support, predicted, correct = Counter(), Counter(), Counter()
    for row in mapping.values():
        y, pred = int(row["class_id"]), int(row["prediction"])
        support[y] += 1
        predicted[pred] += 1
        correct[y] += int(y == pred)
    require(set(support) == set(range(200)), "missing class in saved cohort")
    classes = [dict(class_id=y, support=support[y], predicted=predicted[y], correct=correct[y],
                    accuracy=correct[y] / support[y], F1=2 * correct[y] / (support[y] + predicted[y])) for y in range(200)]
    return dict(images=len(mapping), correct=sum(correct.values()), Overall=sum(correct.values()) / len(mapping),
                Macro_F1=sum(row["F1"] for row in classes) / 200,
                Balanced=sum(row["accuracy"] for row in classes) / 200,
                Worst=min(row["accuracy"] for row in classes)), classes


def change(old, new):
    if old and new:
        return "still_correct"
    if not old and not new:
        return "still_wrong"
    return "corrected" if new else "added_error"


def paired(reference, candidate):
    require(list(reference) == list(candidate), "paired prediction ID/order differs")
    counts = Counter(change(boolean(reference[i]["correct"]), boolean(candidate[i]["correct"])) for i in reference)
    return dict(paired_images=len(reference), corrected=counts["corrected"], added_errors=counts["added_error"],
                net_correct=counts["corrected"] - counts["added_error"], both_correct=counts["still_correct"],
                both_wrong=counts["still_wrong"])


def prediction_audit(saved):
    nd_rows = saved.rows(f"{ND}/evaluation/VAL_image_predictions.csv")
    di_rows = saved.rows(f"{DI}/evaluation/VAL_image_predictions.csv")
    maps = dict(ND_A=prediction_map(nd_rows, "arm", "A"), ND_C=prediction_map(nd_rows, "arm", "C"),
                DI_B=prediction_map(di_rows, "model", "B"), DI_D=prediction_map(di_rows, "model", "D"))
    original = saved.rows(f"{DB}/evaluation/VAL_image_predictions.csv")
    for role, arm in (("ND_A", "F0"), ("DI_B", "B")):
        old = prediction_map(original, "model", arm)
        require(list(old) == list(maps[role]), "historical F0/B ID order differs")
        require(all(old[i]["prediction"] == maps[role][i]["prediction"] and old[i]["class_id"] == maps[role][i]["class_id"]
                    for i in old), "historical F0/B prediction replay differs")
    manifest = saved.rows(f"{ND}/evaluation/VAL_manifest.csv")
    require(len(manifest) == 1198 and [row["image_id"] for row in manifest] == list(maps["ND_A"]), "VAL manifest order")
    by_id = {row["image_id"]: row for row in manifest}
    require(len({row["physical_key"] for row in manifest}) == 1198, "duplicate VAL physical identity")
    for role, mapping in maps.items():
        require(list(mapping) == list(by_id), "four-way ID order differs")
        for image_id, row in mapping.items():
            require(row["class_id"] == by_id[image_id]["class_id"], "label mismatch across endpoints")
            if "physical_key" in row:
                require(row["physical_key"] == by_id[image_id]["physical_key"], "physical identity mismatch")
    metrics, classes, endpoints = {}, {}, []
    saved_metrics = {
        "ND_A": next(row for row in saved.rows(f"{ND}/evaluation/VAL_metrics.csv") if row["arm"] == "A"),
        "ND_C": next(row for row in saved.rows(f"{ND}/evaluation/VAL_metrics.csv") if row["arm"] == "C"),
        "DI_B": next(row for row in saved.rows(f"{DI}/evaluation/metrics.csv") if row["model"] == "B"),
        "DI_D": next(row for row in saved.rows(f"{DI}/evaluation/metrics.csv") if row["model"] == "D"),
    }
    for role in ROLES:
        metrics[role], classes[role] = task_metrics(maps[role])
        for key, value in metrics[role].items():
            close(value, saved_metrics[role][key], "saved task metric differs: " + role + ":" + key)
        endpoints.append(dict(role=role, StageA_seed=0, FT_seed=0, **metrics[role],
            ClassLevel_concept_accuracy=number(saved_metrics[role]["ClassLevel_concept_accuracy"]),
            ClassLevel_concept_macro_F1=number(saved_metrics[role]["ClassLevel_concept_macro_F1"]),
            concept_metric_status="COPIED_FROM_SAVED_METRICS_NOT_RECOMPUTED"))
    effects = []
    for run, cand, ref, filename, prediction_filename, key in (
        (ND, "C", "A", "VAL_paired_deltas.csv", "VAL_paired_image_changes.csv", "ND"),
        (DI, "D", "B", "paired_deltas.csv", "paired_image_changes.csv", "DI"),
    ):
        ref_role, cand_role = ("ND_A", "ND_C") if key == "ND" else ("DI_B", "DI_D")
        stats = paired(maps[ref_role], maps[cand_role])
        receipt = next(row for row in saved.rows(f"{run}/evaluation/{filename}")
                       if row["candidate"] == cand and row["reference"] == ref)
        for name, value in stats.items():
            close(value, receipt[name], "saved pair counts differ")
        changes = [row for row in saved.rows(f"{run}/evaluation/{prediction_filename}")
                   if row["candidate"] == cand and row["reference"] == ref]
        require([row["image_id"] for row in changes] == list(by_id), "paired image IDs/order differ")
        for row in changes:
            image_id = row["image_id"]
            old, new = maps[ref_role][image_id], maps[cand_role][image_id]
            require(row["physical_key"] == by_id[image_id]["physical_key"] and row["class_id"] == by_id[image_id]["class_id"]
                    and row["previous_prediction"] == old["prediction"] and row["current_prediction"] == new["prediction"]
                    and boolean(row["previous_correct"]) == boolean(old["correct"])
                    and boolean(row["current_correct"]) == boolean(new["correct"])
                    and row["change"] == change(boolean(old["correct"]), boolean(new["correct"])), "paired row inconsistent")
        effects.append(dict(split="VAL1198", reference=ref_role, candidate=cand_role, **stats,
                            Overall_delta_pp=100 * stats["net_correct"] / 1198))
    return maps, metrics, classes, endpoints, effects, by_id


def interaction_tables(maps, metrics, classes, identities):
    images, transitions = [], Counter()
    for image_id in maps["ND_A"]:
        correctness = {role: int(boolean(maps[role][image_id]["correct"])) for role in ROLES}
        nd_effect = correctness["ND_C"] - correctness["ND_A"]
        di_effect = correctness["DI_D"] - correctness["DI_B"]
        nd_change = change(bool(correctness["ND_A"]), bool(correctness["ND_C"]))
        di_change = change(bool(correctness["DI_B"]), bool(correctness["DI_D"]))
        row = dict(image_id=image_id, class_id=int(identities[image_id]["class_id"]),
                   physical_key=identities[image_id]["physical_key"])
        row.update({role + "_prediction": int(maps[role][image_id]["prediction"]) for role in ROLES})
        row.update({role + "_correct": correctness[role] for role in ROLES})
        row.update(ND_change=nd_change, DI_change=di_change, ND_correctness_effect=nd_effect,
                   DI_correctness_effect=di_effect, interaction_correctness=di_effect - nd_effect)
        images.append(row)
        transitions[(nd_change, di_change)] += 1
    class_rows, class_signs = [], Counter()
    for y in range(200):
        row = dict(class_id=y, support=classes["ND_A"][y]["support"])
        for role in ROLES:
            require(classes[role][y]["support"] == row["support"], "class support mismatch")
            row.update({role + "_" + field: classes[role][y][field] for field in ("correct", "accuracy", "F1")})
        for field in ("accuracy", "F1"):
            row["ND_" + field + "_effect_pp"] = 100 * (classes["ND_C"][y][field] - classes["ND_A"][y][field])
            row["DI_" + field + "_effect_pp"] = 100 * (classes["DI_D"][y][field] - classes["DI_B"][y][field])
            row[field + "_interaction_pp"] = row["DI_" + field + "_effect_pp"] - row["ND_" + field + "_effect_pp"]
        nd_net = classes["ND_C"][y]["correct"] - classes["ND_A"][y]["correct"]
        di_net = classes["DI_D"][y]["correct"] - classes["DI_B"][y]["correct"]
        class_signs[((nd_net > 0) - (nd_net < 0), (di_net > 0) - (di_net < 0))] += 1
        for prefix, ref, cand in (("ND", "ND_A", "ND_C"), ("DI", "DI_B", "DI_D")):
            subset_ref = {i: r for i, r in maps[ref].items() if int(r["class_id"]) == y}
            subset_cand = {i: maps[cand][i] for i in subset_ref}
            counts = paired(subset_ref, subset_cand)
            row.update({prefix + "_" + key: counts[key] for key in ("corrected", "added_errors", "net_correct")})
        class_rows.append(row)
    interactions = []
    for split, current in (("VAL1198", maps), ("VAL1197_EXCLUDE_PREEXISTING_DUPLICATE_3310",
            {role: {i: r for i, r in values.items() if i != "3310"} for role, values in maps.items()})):
        scores = metrics if split == "VAL1198" else {role: task_metrics(values)[0] for role, values in current.items()}
        for field in ("Overall", "Macro_F1", "Balanced", "Worst"):
            nd_effect = 100 * (scores["ND_C"][field] - scores["ND_A"][field])
            di_effect = 100 * (scores["DI_D"][field] - scores["DI_B"][field])
            interactions.append(dict(split=split, images=len(current["ND_A"]), metric=field,
                ND_C_minus_ND_A_pp=nd_effect, DI_D_minus_DI_B_pp=di_effect,
                interaction_pp=di_effect - nd_effect, interpretation="DESCRIPTIVE_ONE_FT_SEED_NOT_CAUSAL_MEDIATION"))
    close(sum(row["interaction_correctness"] for row in images) * 100 / 1198,
          interactions[0]["interaction_pp"], "per-image interaction does not equal accuracy contrast")
    return images, class_rows, interactions, [dict(ND_change=a, DI_change=b, images=count)
        for (a, b), count in sorted(transitions.items())], [dict(ND_accuracy_sign=a, DI_accuracy_sign=b,
        classes=class_signs[a, b]) for a in (-1, 0, 1) for b in (-1, 0, 1)]


def train_diagnostics(saved):
    nd = saved.rows(f"{ND}/C/AUXILIARY_LOSSES_AND_COVERAGE.csv")
    di = saved.rows(f"{DI}/D/batch_receipts.csv")
    require(len(nd) == len(di) == 1500, "coverage log length")
    coverage = []
    for role, rows, legal_key, loss_key in (("ND_C", nd, "legal_L_images", "extra_unscaled"),
                                          ("DI_D", di, "L_images", "chosen_auxiliary_loss")):
        for index, row in enumerate(rows):
            require((int(row["epoch"]), int(row["step"])) == (index // 75 + 1, index % 75 + 1), "coverage order")
            slots, legal = int(row["eligible_slots"]), int(row[legal_key])
            require(0 <= slots <= 112 * legal and 0 <= int(row["eligible_images"]) <= legal, "invalid mask count")
            require(int(row["positive_t_slots"]) + int(row["negative_t_slots"]) == slots, "signed coverage sum")
        for epoch in range(1, 21):
            batch = rows[(epoch - 1) * 75:epoch * 75]
            slots = sum(int(row["eligible_slots"]) for row in batch)
            legal_images = sum(int(row[legal_key]) for row in batch)
            require(legal_images == 600, "concept exposure not L600 per epoch")
            coverage.append(dict(role=role, epoch=epoch, optimizer_updates=75, legal_L_image_exposures=legal_images,
                eligible_image_exposures=sum(int(row["eligible_images"]) for row in batch),
                eligible_slot_exposures=slots, possible_L_slot_exposures=112 * legal_images,
                eligible_slot_fraction=slots / (112 * legal_images),
                positive_t_slots=sum(int(row["positive_t_slots"]) for row in batch),
                negative_t_slots=sum(int(row["negative_t_slots"]) for row in batch),
                active_batches=sum(int(row["eligible_slots"]) > 0 for row in batch),
                equal_batch_weight_auxiliary_loss_mean=sum(number(row[loss_key]) for row in batch) / 75,
                eligible_slot_weighted_auxiliary_loss_mean=(sum(number(row[loss_key]) * int(row["eligible_slots"])
                    for row in batch) / slots if slots else None),
                reduction_note="optimizer uses per-batch eligible-slot mean; slot-weighted summary is descriptive"))
    require(sum(row["eligible_slot_exposures"] for row in coverage if row["role"] == "DI_D") ==
            saved.obj(f"{DI}/D/training_audit.json")["eligible_C3T_slot_exposures"], "DINO total coverage receipt mismatch")
    nd_probes = [row for row in saved.obj(f"{ND}/C/AUXILIARY_GRADIENT_AUDIT.json")["probes"] if "epoch" in row]
    di_probes = saved.obj(f"{DI}/D/auxiliary_gradient_magnitudes.json")["probes"]
    require([row["epoch"] for row in nd_probes] == [row["epoch"] for row in di_probes] == list(range(1, 21)),
            "not matched twenty first-batch gradient probes")
    selected_fields = ("eligible_images", "eligible_slots", "positive_t_slots", "negative_t_slots", "q_mean", "q_abs_mean",
        "signed_q_mean", "aligned_fraction", "signed_cosine_mean", "cosine_defined_slots", "positive_norm_mean",
        "negative_norm_mean", "difference_norm_mean", "midpoint_norm_mean", "native_z_norm_mean",
        "selected_difference_norm_mean", "selected_weight_difference_norm_mean")
    matched, gradients = [], []
    for role, probes in (("ND_C", nd_probes), ("DI_D", di_probes)):
        for probe in probes:
            epoch = int(probe["epoch"])
            batch = (nd if role == "ND_C" else di)[(epoch - 1) * 75]
            diagnostic = probe["diagnostics"] if role == "ND_C" else batch
            require(int(diagnostic["eligible_slots"]) == int(batch["eligible_slots"]), "probe mask count mismatch")
            matched.append(dict(role=role, epoch=epoch, step=1, scope="MATCHED_INPUT_FIRST_BATCH_ONLY_OWN_RIVAL_MASK",
                                **{field: diagnostic[field] for field in selected_fields}))
            for group in ("context", "probability", "head", "adapter_linear", "adapter_LayerNorm"):
                exists = not (role == "ND_C" and group.startswith("adapter"))
                gradients.append(dict(role=role, epoch=epoch, step=1, parameter_group=group, module_exists=exists,
                    base_norm=probe["base_group_norms"][group] if exists else None,
                    auxiliary_unscaled_norm=probe["extra_unscaled_group_norms"][group] if exists else None,
                    auxiliary_scaled_norm=probe["extra_scaled_group_norms"][group] if exists else None,
                    auxiliary_scaled_to_base_ratio=probe["extra_scaled_to_base_ratio"][group] if exists else None,
                    note="VJP norms only; no saved gradient angles; absent adapter is not zero contribution of an existing module"))
    return coverage, matched, gradients


def write_json(output, name, obj):
    with (output / name).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(output, name, rows):
    require(bool(rows), "empty output table: " + name)
    with (output / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="c3t_dino_interaction/results/seed0_saved_only")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    require(output.is_relative_to(ROOT / "c3t_dino_interaction/results")
            and output != ROOT / "c3t_dino_interaction/results" and not output.exists(),
            "output must be a fresh child of c3t_dino_interaction/results")
    saved = SavedFiles()
    identity, _ = protocol_audit(saved)
    identity["actual_TRAIN_stream"] = train_streams(saved)
    maps, metrics, classes, endpoints, effects, val_identity = prediction_audit(saved)
    images, class_rows, interactions, transitions, signs = interaction_tables(maps, metrics, classes, val_identity)
    coverage, probes, gradients = train_diagnostics(saved)
    availability = dict(
        no_model_loaded=True, no_inference=True, no_training=True, no_raw_split_or_annotation_files_opened=True,
        saved_TRAIN_L_attribute_tables_read_for_identity_only=True, TEST_opened=False,
        checkpoint_bytes_identity="RECORDED_PRIOR_CERTIFICATION_ONLY_NOT_REHASHED",
        CSV_provenance="current CSV hashes recorded; metric and redundant paired tables cross-checked; CSVs not all historically hash-pinned",
        ND_full_1500_batch_slot_sign_counts="AVAILABLE",
        matched_epoch_first_batch_q_context_and_auxiliary_norms="AVAILABLE_20_MATCHED_INPUT_BATCHES_OWN_RIVAL_MASK",
        cross_configuration_full_TRAIN_q_distribution="NOT AVAILABLE: ND q diagnostics saved for first batch per epoch only",
        cross_configuration_per_class_concept_rival_dynamic_TRAIN_masks="NOT AVAILABLE: ND has no full corresponding records",
        per_sample_gradient_vectors_and_cosines="NOT AVAILABLE; cannot recover from norm scalars",
        causal_feature_capacity_path_norm_direction_contributions="NOT IDENTIFIABLE",
        independent_seed_interaction_uncertainty="NOT AVAILABLE: common StageA0 and one FT0",
        concept_metrics="saved class-level proxy metrics only; no image-specific faithfulness claim",
        source_checks="key frozen snapshots vs recorded RUN hashes; no source executed",
    )
    interaction = interactions[0]["interaction_pp"]
    coverage_totals = {role: sum(row["eligible_slot_exposures"] for row in coverage if row["role"] == role)
                       for role in ("ND_C", "DI_D")}
    h_counts = Counter(row["interaction_correctness"] for row in images)
    corrected_nd = {row["image_id"] for row in images if row["ND_change"] == "corrected"}
    corrected_di = {row["image_id"] for row in images if row["DI_change"] == "corrected"}
    worsened_nd = {row["image_id"] for row in images if row["ND_change"] == "added_error"}
    worsened_di = {row["image_id"] for row in images if row["DI_change"] == "added_error"}
    lines = ["# Frozen FT0 C3T × DINO-Adapter saved-output audit", "",
             "Only saved CSV/JSON and key source snapshots were read. No model, image, raw GT, feature cache or TEST input was opened.", "",
             "All four endpoints share StageA0 / FT0. DINO factor also changes capacity and auxiliary gradient reach; causal mediation is NOT IDENTIFIABLE.", "",
             "| Endpoint | Overall % | Macro-F1 % | Balanced % | ClassLevel concept Acc % |",
             "|---|---:|---:|---:|---:|"]
    for row in endpoints:
        lines.append("| " + row["role"] + " | " + " | ".join(f"{100 * row[key]:.6f}" for key in
            ("Overall", "Macro_F1", "Balanced", "ClassLevel_concept_accuracy")) + " |")
    lines += ["", "| Contrast | Corrected | Added errors | Net | Overall pp |",
              "|---|---:|---:|---:|---:|"]
    for row in effects:
        lines.append(f"| {row['candidate']} − {row['reference']} | {row['corrected']} | {row['added_errors']} | {row['net_correct']} | {row['Overall_delta_pp']:.8f} |")
    lines += ["", f"Observed Overall difference of gains: **{interaction:+.8f}pp**.",
              "Macro-F1 interaction is an aggregate metric contrast, not a mean per-image attribution.", "",
              "Paired correctness interaction distribution (h=-2,-1,0,1,2): " +
              json.dumps({str(h): h_counts[h] for h in range(-2, 3)}),
              "Common corrected image IDs: " + ", ".join(sorted(corrected_nd & corrected_di, key=int)),
              "Common added-error image IDs: " + ", ".join(sorted(worsened_nd & worsened_di, key=int)),
              "Opposite changes ND-corrected/DI-added-error: " + ", ".join(sorted(corrected_nd & worsened_di, key=int)),
              "Opposite changes ND-added-error/DI-corrected: " + ", ".join(sorted(worsened_nd & corrected_di, key=int)), "",
              "Full TRAIN effective slot exposures: " + json.dumps(coverage_totals),
              "Do not compare ND first-batch q statistics with DI full-epoch q statistics. matched_train_probes.csv uses matched first batches only.", "",
              "Class-level sign consistency (negative/zero/positive) is in class_sign_consistency.csv; class_interactions.csv includes all 200 classes, not a selected subset.",
              "VAL1197 sensitivity excludes only previously documented duplicate ID3310. Primary cohort remains VAL1198; no subset/model selection follows.", "",
              "Missing dynamic ND per-class/per-concept/rival masks and missing gradient vectors remain NOT AVAILABLE. No script can reconstruct them from scalar norms.",
              "Checkpoints were not opened or rehashed; identity claims rely on prior strict-load audit records. No causal or cross-seed significance conclusion is produced.", ""]
    # All consistency checks complete before creating outputs. Frozen inputs are never written.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output, "identity_and_protocol.json", identity)
    write_json(output, "availability.json", availability)
    write_json(output, "input_sha256.json", {name: hashlib.sha256(value).hexdigest() for name, value in sorted(saved.cache.items())})
    for name, rows in (
        ("endpoint_metrics.csv", endpoints), ("paired_effects.csv", effects), ("interaction_metrics.csv", interactions),
        ("image_interactions.csv", images), ("changed_images.csv", [row for row in images if row["ND_change"] in
            ("corrected", "added_error") or row["DI_change"] in ("corrected", "added_error")]),
        ("class_interactions.csv", class_rows), ("class_sign_consistency.csv", signs),
        ("transition_cross_counts.csv", transitions), ("train_coverage_by_epoch.csv", coverage),
        ("matched_train_probes.csv", probes), ("auxiliary_gradient_groups.csv", gradients),
    ):
        write_csv(output, name, rows)
    with (output / "OFFLINE_SUMMARY.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    print("SAVED_OUTPUTS_CONSISTENT_DESCRIPTIVE_INTERACTION", output, flush=True)
    print("NO_MODEL_NO_TRAINING_NO_TEST; causal mechanism remains NOT IDENTIFIABLE", flush=True)


if __name__ == "__main__":
    main()

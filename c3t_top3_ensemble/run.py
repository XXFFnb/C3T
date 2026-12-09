"""Owner execution only: certify saved VAL logits, then fixed T=1 probability means.

No torch, model loading, inference, dataset imports, downloads or TEST entry point.
Checkpoint files are read only as bytes for SHA256. Only selected NPZ keys are read.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .registry import (ARCHIVES, BD0, COORDINATES, GROUPS, INITIAL,
                       M1, MC0, MODEL_SOURCE, PINNED, PROTOCOL, ROOTS,
                       S1, SCOPE_SHA, TRAIN_CLS_SHA, TRAIN_SHA, VAL_CLS_SHA, members)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / PROTOCOL["output"]
LOCAL_SOURCES = (
    "c3t_top3_ensemble/__init__.py", "c3t_top3_ensemble/registry.py",
    "c3t_top3_ensemble/run.py", "c3t_top3_ensemble/protocol.json",
    "c3t_top3_ensemble/README_RUN_BY_OWNER.md", "C3T_TOP3_ENSEMBLE_PREFLIGHT.md",
)
METADATA = (
    BD0 + "/FINAL_VAL_COMPLETE.json", BD0 + "/evaluation/checkpoint_identities.json",
    BD0 + "/evaluation/audit.json", BD0 + "/evaluation/metrics.csv",
    MC0 + "/VAL_COMPLETE.json", MC0 + "/evaluation/checkpoint_identities.json",
    MC0 + "/evaluation/audit.json", MC0 + "/evaluation/inference_and_geometry_audit.json",
    MC0 + "/evaluation/image_manifest.csv", MC0 + "/summary/VAL_metrics.csv",
    S1 + "/ALL_TRAINING_COMPLETE.json", S1 + "/evaluation/EVALUATION_AUDIT.json",
    S1 + "/evaluation/REPORT_RECOVERY.json", S1 + "/evaluation/VAL_manifest.csv",
    S1 + "/evaluation/VAL_metrics.csv", S1 + "/evaluation/VAL_image_predictions.csv",
    M1 + "/TRAINING_COMPLETE.json", M1 + "/FINAL_VAL_COMPLETE.json",
    M1 + "/evaluation/EVALUATION_AUDIT.json", M1 + "/evaluation/VAL_metrics.csv",
    M1 + "/evaluation/VAL_image_predictions.csv",
)
ALLOWED = set(LOCAL_SOURCES + METADATA + tuple(ARCHIVES.values()))
for _root in ROOTS:
    ALLOWED.update(_root + "/" + name for name in ("RUN.json", "resolved_protocol.json", "TRAIN_manifest.csv"))
for _member in members():
    ALLOWED.update((_member["checkpoint"], _member["training_audit"]))
ALLOWED.update(value[0] for value in INITIAL.values())


def require(condition, message):
    if not condition:
        raise RuntimeError("FIXED_ENSEMBLE_STOP: " + message)


def digest_file(path):
    before = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    after = path.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), "file changed while hashing: " + str(path))
    return dict(sha256=h.hexdigest(), bytes=after.st_size)


class Inputs:
    """Explicit local read allowlist, without walking raw data or arbitrary directories."""
    def __init__(self):
        self.fingerprints = {}

    def path(self, relative):
        require(relative in ALLOWED, "unregistered input: " + relative)
        p = ROOT / relative
        require(p.resolve().is_relative_to(ROOT), "input symlink escaped project: " + relative)
        require(p.is_file(), "missing frozen input; no fallback: " + relative)
        return p

    def sha(self, relative, expected=None):
        if relative not in self.fingerprints:
            self.fingerprints[relative] = digest_file(self.path(relative))
        record = self.fingerprints[relative]
        for reference in (PINNED.get(relative), expected):
            if reference is not None:
                require(record["sha256"] == reference, "SHA256 mismatch: " + relative)
        return record["sha256"]

    def obj(self, relative):
        self.sha(relative)
        return json.loads(self.path(relative).read_text(encoding="utf-8"))

    def rows(self, relative):
        self.sha(relative)
        with self.path(relative).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    require(bool(rows), "empty output table: " + path.name)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_ids(values):
    values = np.asarray(values)
    require(values.ndim == 1 and values.dtype.kind in "iuUS", "invalid image_id dtype/shape")
    result = []
    for value in values:
        v = value.decode("ascii") if isinstance(value, bytes) else str(value)
        require(v.isascii() and v.isdigit() and str(int(v)) == v and int(v) > 0,
                "noncanonical image_id: " + v)
        result.append(v)
    require(len(result) == len(set(result)), "duplicate prediction image IDs")
    return result


def metrics(labels, prediction):
    """Same definitions as concept_consistent_reweight.evaluation.task_metrics:14-32."""
    confusion = np.zeros((200, 200), dtype=np.int64)
    np.add.at(confusion, (labels, prediction), 1)
    support, predicted = confusion.sum(1), confusion.sum(0)
    tp = confusion.diagonal()
    require((support > 0).all(), "all 200 classes must retain support")
    recall = tp / support
    precision = np.divide(tp, predicted, out=np.zeros(200, dtype=float), where=predicted > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(200, dtype=float), where=(support + predicted) > 0)
    overall = dict(Overall=float(tp.sum() / support.sum()), Macro_F1=float(f1.mean()),
                   Balanced=float(recall.mean()), Worst=float(recall.min()),
                   images=int(support.sum()), correct=int(tp.sum()))
    classes = [dict(class_id=k, support=int(support[k]), predicted=int(predicted[k]),
                    correct=int(tp[k]), accuracy=float(recall[k]), precision=float(precision[k]),
                    recall=float(recall[k]), F1=float(f1[k])) for k in range(200)]
    return overall, classes


def compare_saved_metric(computed, saved, name):
    for field in ("Overall", "Macro_F1", "Balanced", "Worst"):
        require(abs(computed[field] - float(saved[field])) <= 1e-12,
                name + " historical metric mismatch: " + field)
    for field in ("images", "correct"):
        require(computed[field] == int(saved[field]), name + " historical count mismatch: " + field)


def manifest_rows(rows):
    result = {}
    for row in rows:
        key = row["image_id"]
        label = int(row["class_id"])
        physical = row["physical_key"]
        require(key not in result and key.isdigit() and str(int(key)) == key, "invalid manifest IDs")
        require(0 <= label < 200 and int(physical.split("/", 1)[0].split(".", 1)[0]) - 1 == label,
                "CUB folder/class order mismatch: " + key)
        require(len(row["image_sha256"]) == 64, "missing manifest image hash")
        result[key] = (label, physical, row["image_sha256"])
    return result


def normalized_receipts(audit):
    fields = ("epoch", "sample_and_seed_sha256", "first_batch_tensor_sha256", "physical_images",
              "view_images", "concept_L_images", "primary_BCE_images", "secondary_BCE_images",
              "optimizer_steps", "classes_seen")
    receipts = [{k: r[k] for k in fields} for r in audit["data_receipts"]]
    require(len(receipts) == 20, "not 20 training receipts")
    for index, row in enumerate(receipts):
        expected = dict(epoch=index + 1, physical_images=4796, view_images=9592,
                        concept_L_images=600, primary_BCE_images=600, secondary_BCE_images=0,
                        optimizer_steps=75, classes_seen=200)
        require(all(row[k] == v for k, v in expected.items()), "training exposure/permission mismatch")
        require(set(row["first_batch_tensor_sha256"]) == {"primary", "secondary"}, "missing view receipts")
    return receipts


def check_training(audit, member):
    name = member["member"]
    required = dict(status="COMPLETE", arm=member["group"], epoch=20, optimizer_updates=1500,
                    initial_checkpoint_sha256=INITIAL[member["stagea_seed"]][1],
                    initial_state_sha256=INITIAL[member["stagea_seed"]][2], scope_sha256=SCOPE_SHA,
                    trainable_count=8287497, physical_image_exposures=95920,
                    legal_L_BCE_exposures=12000, TRAIN_U_concept_GT_used=0,
                    all_BN_eval=True, VAL_opened=False, TEST_opened=False)
    require(all(audit.get(k) == v for k, v in required.items()), name + " training identity/permissions mismatch")
    # The original Seed0 audits predate explicit StageA/FT fields; their collector identities bind these.
    for key in ("stagea_seed", "finetune_seed"):
        if key in audit:
            require(audit[key] == member[key], name + " wrong " + key)
    require(any(audit.get(k) is True for k in ("backbone_fc_BN_bitwise_unchanged",
            "frozen_backbone_fc_BN_unchanged", "frozen_backbone_fc_BN_and_teacher_unchanged")),
            name + " missing frozen-backbone/BN certification")
    cache = audit.get("cache_sha256", audit.get("cache_audit", {}).get("CLS_sha256"))
    contract = audit.get("input_identity", audit.get("original_input_contract", {}))
    require((cache if cache is not None else contract.get("cache_sha256")) == TRAIN_CLS_SHA,
            name + " different TRAIN DINO CLS cache")
    if member["group"] == "M":
        require(audit.get("top_k") == 3 and audit.get("extra_weight") == 0.1, name + " not fixed Top3")
    return normalized_receipts(audit)


def check_native_forward(audit, name):
    require(audit["native_z_shape"] == [112, 32] and audit["native_head_input"] == 3584
            and audit["task_classes"] == 200 and audit["every_batch_logits_reconstructed_only_from_native_z"] is True,
            name + " different native classifier path")
    require(audit["max_reconstructed_head_error"] <= 3e-4, name + " head reconstruction mismatch")


def metadata_and_identities(reader):
    config = None
    for directory in ROOTS:
        run = reader.obj(directory + "/RUN.json")
        require(all(run["source_sha256"].get(k) == v for k, v in MODEL_SOURCE.items()),
                directory + " historical native factory/source mismatch")
        original = reader.obj(directory + "/resolved_protocol.json")["original_B"]
        if config is None:
            config = original
        require(original == config, "different historical original_B configuration: " + directory)
        reader.sha(directory + "/TRAIN_manifest.csv", TRAIN_SHA)
    expected_config = dict(classes=200, concepts=112, embedding_size=32, eval_crop_size=299,
                           epochs=20, steps_per_epoch=75, total_updates=1500, batch_size=64,
                           optimizer="Adam", head_lr=1e-4, adapter_lr=1e-4, native_lr=1e-5,
                           teacher_weight=0.05, concept_weight=0.1, teacher_temperature=1)
    require(all(config.get(k) == v for k, v in expected_config.items()), "unexpected B model/input protocol")
    require(config["normalization_mean"] == [0.5] * 3 and config["normalization_std"] == [2] * 3,
            "different image normalization")
    require(config["teacher"]["architecture"] == "dinov2_vitb14" and config["teacher"]["features"] == "x_norm_clstoken",
            "different official DINO feature type")
    for path, digest, _state in INITIAL.values():
        reader.sha(path, digest)  # Bytes only; never deserialize weights.
    bd = reader.obj(BD0 + "/evaluation/checkpoint_identities.json")
    mc = reader.obj(MC0 + "/evaluation/checkpoint_identities.json")
    old = reader.obj(S1 + "/evaluation/EVALUATION_AUDIT.json")
    new = reader.obj(M1 + "/evaluation/EVALUATION_AUDIT.json")
    reader.sha(S1 + "/RUN.json", old["RUN_sha256"])
    reader.sha(M1 + "/RUN.json", new["RUN_sha256"])
    old_gate = reader.obj(S1 + "/ALL_TRAINING_COMPLETE.json")
    new_gate = reader.obj(M1 + "/TRAINING_COMPLETE.json")
    require(old_gate["status"] == new_gate["status"] == old["status"] == new["status"] == "COMPLETE",
            "incomplete StageA1 endpoint collection")
    require(old["official_DINO_VAL_cache_sha256"] == VAL_CLS_SHA and new["D_existing_predictions_replayed"] is True,
            "StageA1 input/replay mismatch")
    require(old["StageA1_source"]["checkpoint_sha256"] == new["initial_source"]["checkpoint_sha256"] == INITIAL[1][1],
            "StageA1 initialization mismatch")
    require(not old["GT_in_model_inputs"] and not new["GT_model_inputs"] and
            not old["TEST_opened"] and not new["TEST_opened"], "evaluation protocol violation")
    bd_audit = reader.obj(BD0 + "/evaluation/audit.json")
    mc_audit = reader.obj(MC0 + "/evaluation/audit.json")
    geometry = reader.obj(MC0 + "/evaluation/inference_and_geometry_audit.json")
    require(bd_audit["status"] == mc_audit["status"] == "COMPLETE" and
            bd_audit["same_native3584_head_path"] is True and mc_audit["stage"] == "val" and
            not bd_audit["TEST_opened"] and not mc_audit["TEST_opened"], "StageA0 evaluation audit mismatch")
    for audit in (bd_audit, mc_audit):
        require(all(audit["source_sha256"].get(k) == v for k, v in MODEL_SOURCE.items()),
                "collector native factory/source mismatch")
    for directory, marker_name, files in (
        (BD0, "FINAL_VAL_COMPLETE.json", ("checkpoint_identities.json", "audit.json", "metrics.csv", "VAL_predictions.npz")),
        (MC0, "VAL_COMPLETE.json", ("checkpoint_identities.json", "audit.json", "image_manifest.csv", "predictions_and_geometry.npz")),
    ):
        marker = reader.obj(directory + "/" + marker_name)
        require(marker["status"] == "COMPLETE" and marker["TEST_opened"] is False, "incomplete VAL marker")
        for filename in files:
            reader.sha(directory + "/evaluation/" + filename, marker["artifact_sha256"][filename])
    marker = reader.obj(M1 + "/FINAL_VAL_COMPLETE.json")
    require(marker["status"] == "COMPLETE", "StageA1 M final VAL incomplete")
    reader.sha(M1 + "/evaluation/EVALUATION_AUDIT.json", marker["audit_sha256"])
    recovery = reader.obj(S1 + "/evaluation/REPORT_RECOVERY.json")
    require(recovery["status"] == "SAVED_OUTPUT_REPORT_COMPLETION", "missing original reporting recovery history")
    for name in ("VAL_predictions.npz", "VAL_image_predictions.csv", "VAL_metrics.csv", "EVALUATION_AUDIT.json"):
        path = S1 + "/evaluation/" + name
        reader.sha(path, recovery["inputs"][path]["sha256"])
    receipts, identities, costs = {}, [], []
    for member in members():
        a, seed, group = member["stagea_seed"], member["finetune_seed"], member["group"]
        name = member["member"]
        reader.sha(member["checkpoint"], member["checkpoint_sha256"])
        if a == 0:
            identity = (mc if group == "M" else bd)[member["identity_key"]]
            for key, expected in dict(stagea_seed=a, finetune_seed=seed, arm=group, epoch=20,
                                      optimizer_updates=1500, path=member["checkpoint"],
                                      checkpoint_sha256=member["checkpoint_sha256"], strict_loaded=True).items():
                require(identity.get(key) == expected, name + " saved collector identity mismatch: " + key)
            reader.sha(member["training_audit"], identity["training_audit_sha256"])
            if group == "M":
                require(geometry[member["identity_key"]]["native3584_only"] is True and
                        geometry[member["identity_key"]]["GT_in_model_inputs"] is False,
                        name + " invalid native collection")
                seconds = "NOT AVAILABLE"
                timing_source = MC0 + "/evaluation/inference_and_geometry_audit.json"
            else:
                timing = bd_audit["timings"][member["identity_key"]]
                require(timing["all_logits_from_native3584"] is True and timing["no_GT_model_inputs"] is True
                        and timing["images"] == 1198, name + " invalid native collection")
                seconds = timing["seconds"]
                timing_source = BD0 + "/evaluation/audit.json"
        elif group in ("B", "D"):
            identity = old["student_checkpoints"][group]
            require(identity["checkpoint"] == member["checkpoint"] and identity["sha256"] == member["checkpoint_sha256"]
                    and identity["epoch"] == 20 and identity["optimizer_updates"] == 1500
                    and identity["stagea_seed"] == 1 and identity["finetune_seed"] == 0,
                    name + " original StageA1 collector mismatch")
            reader.sha(member["checkpoint"], old_gate["checkpoint_sha256"][group])
            reader.sha(member["training_audit"], old_gate["training_audit_sha256"][group])
            check_native_forward(old["forward_audits"][group], name)
            seconds = old["forward_audits"][group]["elapsed_seconds"]
            timing_source = S1 + "/evaluation/EVALUATION_AUDIT.json"
        else:
            identity = dict(checkpoint_sha256=new["M_checkpoint_sha256"],
                            initial_checkpoint_sha256=new["initial_source"]["checkpoint_sha256"])
            require(identity["checkpoint_sha256"] == member["checkpoint_sha256"], "wrong StageA1 M weights")
            reader.sha(member["checkpoint"], new_gate["checkpoint_sha256"])
            reader.sha(member["training_audit"], new_gate["training_audit_sha256"])
            check_native_forward(new["forward_audits"]["M"], name)
            seconds = new["forward_audits"]["M"]["elapsed_seconds"]
            timing_source = M1 + "/evaluation/EVALUATION_AUDIT.json"
        audit = reader.obj(member["training_audit"])
        receipts[name] = check_training(audit, member)
        identities.append(dict(**member, historical_collector=identity,
                               trainable_parameter_count=8287497,
                               full_inference_parameter_count="NOT AVAILABLE without deserializing models"))
        costs.append(dict(member=name, group=group, model_count=1, stagea_seed=a, finetune_seed=seed,
                          checkpoint_bytes=reader.fingerprints[member["checkpoint"]]["bytes"],
                          historical_VAL_collection_seconds=seconds, historical_images=1198,
                          historical_timing_source=timing_source,
                          timing_scope="student with cached CLS; scopes differ; not live end-to-end DINO latency",
                          live_inference_seconds="NOT MEASURED", live_inference_FLOPs="NOT MEASURED",
                          live_peak_VRAM="NOT MEASURED"))
    for a, seed in COORDINATES:
        keys = ["%s_a%d_ft%d" % (group, a, seed) for group in GROUPS]
        require(receipts[keys[0]] == receipts[keys[1]] == receipts[keys[2]], "unmatched training streams: " + str((a, seed)))
    return config, identities, costs


def saved_arrays(reader, config):
    manifest = reader.rows(MC0 + "/evaluation/image_manifest.csv")
    canonical = manifest_rows(manifest)
    order = list(canonical)
    require(len(order) == 1198, "VAL manifest not 1198")
    require(manifest_rows(reader.rows(S1 + "/evaluation/VAL_manifest.csv")) == canonical, "VAL physical identity mismatch")
    train = reader.rows(BD0 + "/TRAIN_manifest.csv")
    train_index = manifest_rows(train)
    require(len(train_index) == 4796 and not (set(train_index) & set(canonical)), "TRAIN/VAL ID mismatch")
    counts = [0] * 200
    for row in train:
        require(row["concept_L"] in ("True", "False"), "invalid TRAIN-L permission")
        if row["concept_L"] == "True":
            counts[int(row["class_id"])] += 1
    require(counts == [3] * 200, "not legal 600 TRAIN-L / first3 permission manifest")
    require(canonical["3310"][0] == train_index["3340"][0] == 57 and
            canonical["3310"][2] == train_index["3340"][2] ==
            "96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4",
            "pre-registered duplicate identity changed")
    labels = np.asarray([canonical[i][0] for i in order], dtype=np.int64)
    require(len(set(labels.tolist())) == 200, "missing VAL classes")
    logits, loaded, alignment = {}, {}, []
    for archive, path in ARCHIVES.items():
        reader.sha(path)
        wanted = {m["logits_key"] for m in members() if m["archive"] == archive}
        if archive == "m0":
            wanted.update("seed%d_D_logits" % seed for seed in range(4))
        if archive == "m1":
            wanted.add("D_logits")
        with np.load(reader.path(path), allow_pickle=False) as saved:
            require(({"image_ids", "labels"} | wanted) <= set(saved.files), "missing full logits: " + path)
            ids = image_ids(saved["image_ids"])
            truth = saved["labels"]
            require(len(ids) == 1198 and set(ids) == set(order), "prediction image universe mismatch: " + path)
            require(truth.shape == (1198,) and truth.dtype.kind in "iu", "invalid labels: " + path)
            lookup = {v: i for i, v in enumerate(ids)}
            permutation = np.asarray([lookup[i] for i in order])
            require(np.array_equal(truth[permutation], labels), "label/class-column identity mismatch: " + path)
            current = {}
            for key in sorted(wanted):
                array = saved[key]
                require(array.shape == (1198, 200) and array.dtype == np.float32 and np.isfinite(array).all(),
                        "invalid full native fp32 logits: " + path + ":" + key)
                current[key] = array[permutation]
            loaded[archive] = current
            alignment.append(dict(archive=path, rows=1198, classes=200,
                                  same_original_order=ids == order, join="unique_image_id; labels and physical manifests checked",
                                  read_array_keys=["image_ids", "labels"] + sorted(wanted)))
    for member in members():
        logits[member["member"]] = loaded[member["archive"]][member["logits_key"]]
    replays = []
    for a, seed in COORDINATES:
        member = "D_a%d_ft%d" % (a, seed)
        alternate = loaded["m0"]["seed%d_D_logits" % seed] if a == 0 else loaded["m1"]["D_logits"]
        expected = logits[member]
        np.testing.assert_allclose(alternate, expected, atol=config["replay_logits_atol"], rtol=config["replay_logits_rtol"])
        require(np.array_equal(alternate.argmax(1), expected.argmax(1)), "D replay prediction mismatch")
        replays.append(dict(member=member, max_abs_logit_difference=float(np.max(np.abs(alternate.astype(float) - expected))),
                            argmax_identical=True, tolerance_source="historical original_B replay tolerance, unchanged"))
    tables = {
        "bd0": reader.rows(BD0 + "/evaluation/metrics.csv"),
        "m0": reader.rows(MC0 + "/summary/VAL_metrics.csv"),
        "bd1": reader.rows(S1 + "/evaluation/VAL_metrics.csv"),
        "m1": reader.rows(M1 + "/evaluation/VAL_metrics.csv"),
    }
    singles = []
    for member in members():
        candidates = [r for r in tables[member["archive"]]
                      if r.get("arm", r.get("model")) == member["group"]
                      and int(r["stagea_seed"]) == member["stagea_seed"]
                      and r["finetune_seed"] != "" and int(r["finetune_seed"]) == member["finetune_seed"]]
        require(len(candidates) == 1, "nonunique historical metric row: " + member["member"])
        saved = candidates[0]
        if "checkpoint_sha256" in saved:
            require(saved["checkpoint_sha256"] == member["checkpoint_sha256"], "metric/checkpoint mismatch")
        metric, _ = metrics(labels, logits[member["member"]].argmax(1))
        compare_saved_metric(metric, saved, member["member"])
        singles.append(dict(member=member["member"], **metric))
    # Additional independent, per-image evidence for both StageA1 archives (especially unsigned M NPZ).
    for archive, directory, groups in (("bd1", S1, ("B", "D")), ("m1", M1, ("D", "M"))):
        saved = reader.rows(directory + "/evaluation/VAL_image_predictions.csv")
        for group in groups:
            rows = [r for r in saved if r["model"] == group]
            by_id = {r["image_id"]: r for r in rows}
            require(len(rows) == len(by_id) == 1198 and set(by_id) == set(order), "StageA1 prediction CSV ID mismatch")
            prediction = loaded[archive][group + "_logits"].argmax(1)
            for index, key in enumerate(order):
                row = by_id[key]
                require((int(row["class_id"]), row["physical_key"]) == canonical[key][:2]
                        and int(row["prediction"]) == int(prediction[index])
                        and row["correct"] == str(bool(prediction[index] == labels[index])),
                        "StageA1 per-image CSV mismatch: " + archive + ":" + key)
    return order, labels, canonical, logits, singles, alignment, replays


def collect(reader):
    require(reader.obj("c3t_top3_ensemble/protocol.json") == PROTOCOL, "registered fixed protocol changed")
    for path in LOCAL_SOURCES:
        reader.sha(path)
    config, identities, costs = metadata_and_identities(reader)
    data = saved_arrays(reader, config)
    return data, identities, costs


def verify_preflight(reader, registered):
    require(registered["status"] == "PASS" and registered["protocol"] == PROTOCOL
            and registered["members"] == members(), "different preflight protocol/membership")
    for path, record in registered["input_fingerprints"].items():
        reader.sha(path, record["sha256"])
        require(reader.fingerprints[path]["bytes"] == record["bytes"], "input size changed: " + path)


def load_preflight():
    marker = OUT / "PREFLIGHT_COMPLETE.json"
    require(marker.is_file(), "run --stage preflight first")
    return json.loads(marker.read_text(encoding="utf-8"))


def preflight():
    reader = Inputs()
    marker = OUT / "PREFLIGHT_COMPLETE.json"
    if marker.exists():
        verify_preflight(reader, load_preflight())
        print("REUSE_FIXED_PREFLIGHT unchanged inputs; no new model forwards", OUT, flush=True)
        return
    require(not OUT.exists() or not any(p.name != "failures" for p in OUT.iterdir()),
            "partial preflight preserved; inspect existing files instead of overwriting")
    started = time.perf_counter()
    (ids, labels, canonical, logits, singles, alignment, replays), identities, costs = collect(reader)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "PREFLIGHT_AUDIT.json", dict(status="PASS", protocol=PROTOCOL, model_count=15,
        single_model_metric_replay=singles, archive_alignment=alignment, D_cross_archive_replay=replays,
        class_order="zero-based CUB folder001..200; common historical factory and identical TRAIN manifests",
        checkpoint_loading="byte hashing only; strict model loading certified by historical collectors",
        image_source="saved manifests; original images not reopened or rehashed",
        A1_M_prediction_archive_original_signature="NOT AVAILABLE; current fingerprint, CSV/metric/D-replay checks only",
        A1_B_D_recovery_fingerprint_scope="recovery time; not retroactive inference signatures",
        TRAIN_U_concept_GT_read=False, VAL_concept_GT_read=False, TEST_opened=False,
        new_model_forwards=0, model_parameters_changed=False, elapsed_seconds=time.perf_counter() - started,
        environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform())))
    write_json(OUT / "MEMBERS.json", identities)
    write_csv(OUT / "single_model_costs.csv", costs)
    write_json(marker, dict(status="PASS", protocol=PROTOCOL, members=members(),
                           input_fingerprints=reader.fingerprints,
                           preflight_artifact_sha256={name: digest_file(OUT / name)["sha256"] for name in
                               ("PREFLIGHT_AUDIT.json", "MEMBERS.json", "single_model_costs.csv")},
                           TEST_opened=False, new_model_forwards=0))
    print("FIXED_15_ENDPOINTS_PREFLIGHT_PASS no ensemble metrics computed; model_forwards=0 TEST unopened", OUT, flush=True)


def probabilities(logits):
    values = logits.astype(np.float64)
    values -= values.max(axis=1, keepdims=True)
    np.exp(values, out=values)
    values /= values.sum(axis=1, keepdims=True)
    require(np.isfinite(values).all() and np.allclose(values.sum(1), 1, rtol=0, atol=2e-15), "invalid T=1 probabilities")
    # Softmax is monotone; an exact floating-point tie must not change a saved single-model prediction.
    require(np.array_equal(values.argmax(1), logits.argmax(1)), "softmax rounding changed member argmax")
    return values


def evaluate():
    started = time.perf_counter()
    registered = load_preflight()
    reader = Inputs()
    verify_preflight(reader, registered)
    for name, digest in registered["preflight_artifact_sha256"].items():
        require(name in ("PREFLIGHT_AUDIT.json", "MEMBERS.json", "single_model_costs.csv")
                and digest_file(OUT / name)["sha256"] == digest, "preflight output changed")
    if (OUT / "COMPLETE.json").exists():
        completed = json.loads((OUT / "COMPLETE.json").read_text(encoding="utf-8"))
        require(completed["status"] == "COMPLETE" and completed["protocol"] == PROTOCOL
                and completed["preflight_complete_sha256"] == digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"],
                "invalid completion marker/preflight binding")
        for name, digest in completed["result_artifact_sha256"].items():
            require(Path(name).name == name and digest_file(OUT / "results" / name)["sha256"] == digest,
                    "completed result changed")
        print("REUSE_COMPLETE_FIXED_ENSEMBLE", OUT / "results", flush=True)
        return
    require(not (OUT / "results").exists(), "partial result export preserved; no implicit overwrite")
    (ids, labels, canonical, logits, singles, alignment, replays), identities, costs = collect(reader)
    require(reader.fingerprints == registered["input_fingerprints"], "new/different input after preflight")
    offline_started = time.perf_counter()
    ensemble = {}
    for group in GROUPS:
        keys = [m["member"] for m in members() if m["group"] == group]
        require(len(keys) == 5, "group lacks exactly five fixed members")
        ensemble[group + "_ensemble"] = np.stack([probabilities(logits[k]) for k in keys]).mean(axis=0)
        require(np.allclose(ensemble[group + "_ensemble"].sum(1), 1, rtol=0, atol=2e-15), "bad probability mean")
    offline_seconds = time.perf_counter() - offline_started
    predictions = {name: value.argmax(1) for name, value in logits.items()}
    predictions.update({name: value.argmax(1) for name, value in ensemble.items()})
    scopes = {"VAL1198": np.ones(1198, dtype=bool), "VAL1197_exclude3310": np.asarray(ids) != "3310"}
    require(int(scopes["VAL1197_exclude3310"].sum()) == 1197, "sensitivity mask changed")
    member_lookup = {m["member"]: m for m in members()}
    table, class_table, image_table, paired, changes = [], [], [], [], []
    all_metrics = {}
    for scope, keep in scopes.items():
        for name, prediction in predictions.items():
            metric, per_class = metrics(labels[keep], prediction[keep])
            all_metrics[(scope, name)] = metric
            member = member_lookup.get(name)
            table.append(dict(scope=scope, model=name, group=member["group"] if member else name.split("_")[0],
                              model_count=1 if member else 5, stagea_seed=member["stagea_seed"] if member else "mixed_0_1",
                              finetune_seed=member["finetune_seed"] if member else "0_1_2_3_0", **metric))
            class_table.extend(dict(scope=scope, model=name, class_name=next(v[1].split("/")[0] for v in canonical.values()
                                    if v[0] == row["class_id"]), **row) for row in per_class)
        comparisons = [("M_ensemble", "D_ensemble"), ("M_ensemble", "B_ensemble"), ("D_ensemble", "B_ensemble")]
        # Report ensemble versus every member, without picking the best member or subset.
        comparisons += [(m["group"] + "_ensemble", m["member"]) for m in members()]
        for candidate, reference in comparisons:
            cp, rp = predictions[candidate], predictions[reference]
            cc, rc = cp == labels, rp == labels
            corrected = int((keep & cc & ~rc).sum())
            worsened = int((keep & ~cc & rc).sum())
            c_metric, r_metric = all_metrics[(scope, candidate)], all_metrics[(scope, reference)]
            require(corrected - worsened == c_metric["correct"] - r_metric["correct"], "paired net mismatch")
            paired.append(dict(scope=scope, candidate=candidate, reference=reference,
                               candidate_model_count=5, reference_model_count=5 if reference.endswith("_ensemble") else 1,
                               corrected=corrected, worsened=worsened, net_corrected=corrected - worsened,
                               changed_top1=int((keep & (cp != rp)).sum()),
                               **{k + "_delta_pp": 100 * (c_metric[k] - r_metric[k]) for k in
                                  ("Overall", "Macro_F1", "Balanced", "Worst")}))
            if reference.endswith("_ensemble"):
                for index in np.flatnonzero(keep):
                    changes.append(dict(scope=scope, candidate=candidate, reference=reference, image_id=ids[index],
                        class_id=int(labels[index]), candidate_prediction=int(cp[index]), reference_prediction=int(rp[index]),
                        corrected=bool(cc[index] and not rc[index]), worsened=bool(not cc[index] and rc[index])))
    for name, prediction in predictions.items():
        for i, key in enumerate(ids):
            image_table.append(dict(model=name, image_id=key, class_id=int(labels[i]), physical_key=canonical[key][1],
                                    prediction=int(prediction[i]), correct=bool(prediction[i] == labels[i]),
                                    included_VAL1197=key != "3310"))
    destination = OUT / "results"
    destination.mkdir()
    write_csv(destination / "all_single_and_ensemble_metrics.csv", table)
    write_csv(destination / "ensemble_metrics.csv", [r for r in table if r["model_count"] == 5])
    write_csv(destination / "all_200_class_metrics.csv", class_table)
    write_csv(destination / "image_predictions.csv", image_table)
    write_csv(destination / "paired_deltas.csv", paired)
    write_csv(destination / "paired_image_changes.csv", changes)
    with (destination / "ensemble_probabilities.npz").open("xb") as stream:
        np.savez_compressed(stream, image_ids=np.asarray(ids), labels=labels, class_ids=np.arange(200), **ensemble)
    group_costs = []
    for group in GROUPS:
        group_costs.append(dict(group=group, frozen_student_models=5, StageA_initializations=2,
            StageA0_total_weight=0.8, StageA1_total_weight=0.2,
            serialized_checkpoint_bytes=sum(r["checkpoint_bytes"] for r in costs if r["group"] == group),
            full_model_parameter_count="NOT AVAILABLE", live_end_to_end_seconds="NOT MEASURED",
            live_FLOPs="NOT MEASURED", live_peak_VRAM="NOT MEASURED",
            naive_student_forwards_per_image=5, shared_official_DINO_encoder_possible=1,
            new_student_forwards_this_run=0, new_DINO_forwards_this_run=0))
    write_json(destination / "INFERENCE_COST_AUDIT.json", dict(groups=group_costs,
        historical_costs_csv="../single_model_costs.csv", trainable_count_per_student_historically=8287497,
        trainable_count_is_not_full_inference_model_size=True, offline_aggregation_seconds=offline_seconds,
        owner_total_seconds_including_hashes=time.perf_counter() - started,
        latency_note="Historical collection scopes vary; no live ensemble or DINO encoding measured; never sum them as measured ensemble latency."))
    write_json(destination / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL,
        members=identities, archive_alignment=alignment, D_cross_archive_replay=replays,
        preflight_complete_sha256=digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"],
        input_fingerprints=reader.fingerprints, original_logits_dtype="float32", reduction_dtype="float64",
        weights="all five members exactly 1/5; no member/group/temperature selection", tie_policy="smallest zero-based class ID",
        concept_GT_read=False, raw_images_read=False, raw_dataset_files_read=False, TEST_opened=False,
        new_model_forwards=0, new_training_updates=0, historical_results_written=False,
        historical_limitations=["A1 M NPZ has no registered collection-time digest; current fingerprint is not retroactive certification",
          "A1 B/D report completed from saved outputs after a report-writer error; recovery signatures are not original inference signatures",
          "Only two StageA initializations; four FT seeds share StageA0",
          "VAL was already used in development; known byte duplicate retained in primary metrics",
          "Class order relies on frozen shared native factory and saved class manifests; raw images/checkpoint tensors not reloaded"] ))
    lines = ["# Fixed five-member VAL ensemble results", "",
        "T=1; average each member's 200-class softmax probabilities with equal weight 1/5.",
        "Each group: StageA0/FT0-3 plus StageA1/FT0. No new inference, training, TEST or member search.", "",
        "| Scope | Group | Models | Overall % | Macro-F1 % | Balanced % | Worst % |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in table:
        if row["model_count"] == 5:
            lines.append("| %s | %s | 5 | %.6f | %.6f | %.6f | %.6f |" %
                         (row["scope"], row["model"], 100 * row["Overall"], 100 * row["Macro_F1"],
                          100 * row["Balanced"], 100 * row["Worst"]))
    lines += ["", "The full CSV includes all 15 single models and both fixed scopes. No best-member selection.",
        "See paired_deltas.csv for fixed M-D/M-B/D-B and ensemble versus every member.",
        "An ensemble gain is a multi-model aggregation effect; it cannot be attributed to the C3T loss.",
        "Five models are not five independent StageA seeds: the initializations have 80%/20% total weight.",
        "VAL1197 always excludes pre-registered duplicate ID3310; all 200 classes must retain support.",
        "Live ensemble latency/VRAM/FLOPs: NOT MEASURED. Historical times use cached CLS and have different diagnostic scopes.",
        "Source limitations and current versus historical fingerprints: EVALUATION_AUDIT.json.", ""]
    with (destination / "ENSEMBLE_SUMMARY.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    artifacts = {p.name: digest_file(p)["sha256"] for p in destination.iterdir() if p.is_file()}
    write_json(OUT / "COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        preflight_complete_sha256=digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"],
        result_artifact_sha256=artifacts, TEST_opened=False, model_forwards=0, optimizer_updates=0))
    print("FIXED_VAL_ENSEMBLE_COMPLETE", destination, "TEST unopened; all 15 members reported", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "evaluate"))
    args = parser.parse_args()
    require(OUT.resolve().is_relative_to(ROOT / "c3t_top3_ensemble"), "output path escaped isolated experiment")
    try:
        if args.stage == "preflight":
            preflight()
        else:
            evaluate()
    except Exception as error:
        traceback.print_exc()
        failure = OUT / "failures"
        failure.mkdir(parents=True, exist_ok=True)
        write_json(failure / ("failure_%d.json" % time.time_ns()), dict(status="STOPPED", stage=args.stage,
            error=repr(error), traceback=traceback.format_exc(), TEST_opened=False, model_loaded=False,
            new_model_forwards=0, optimizer_updates=0, historical_artifacts_unchanged=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

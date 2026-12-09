"""Independent, read-only AwA2 VAL replay for the sealed five- and twenty-epoch runs."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "awa2_c3t_fast"
PREPARED = ROOT / "awa2_c3t_generalization" / "prepared" / "closedset_v2"
FIVE_DEFAULT = PACKAGE / "runs" / "deadline_ft0_e5_v15"
FULL_DEFAULT = PACKAGE / "runs" / "full_experiment_v14"
STAGEA_DEFAULT = PACKAGE / "runs" / "stagea_crop_first_v10"
OUTPUT_DEFAULT = PACKAGE / "runs" / "independent_replay_20261124"
REPORT_PATH = ROOT / "AWA2_INDEPENDENT_REPLAY_REPORT.md"
REPORT_TEMPLATE_MARKER = "<!-- AWA2_REPLAY_PENDING_TEMPLATE -->"
REPORT_GENERATED_MARKER = "<!-- AWA2_INDEPENDENT_REPLAY_GENERATED -->"

ARMS = ("B", "C", "D", "M")
METRIC_NAMES = (
    "Overall Accuracy",
    "Task Macro-F1",
    "Balanced Accuracy",
    "Concept Accuracy",
    "Concept Macro-F1",
)
FEATURE_ATOL = 1e-5
FEATURE_RTOL = 1e-5
OUTPUT_ATOL = 3e-6
OUTPUT_RTOL = 3e-5
METRIC_ATOL_PERCENT = 1e-10


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("AWA2_INDEPENDENT_REPLAY: " + message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json_new(path: Path, value: dict) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _configure_private_runtime(output_dir: Path) -> None:
    """Keep temporary and compiler-cache writes inside this independent run."""
    runtime_dir = output_dir / "runtime"
    temporary_dir = runtime_dir / "tmp"
    temporary_dir.mkdir(parents=True, exist_ok=True)
    environment_paths = {
        "TMPDIR": temporary_dir,
        "TMP": temporary_dir,
        "TEMP": temporary_dir,
        "TORCH_HOME": runtime_dir / "torch",
        "TORCHINDUCTOR_CACHE_DIR": runtime_dir / "torchinductor",
        "TRITON_CACHE_DIR": runtime_dir / "triton",
        "XDG_CACHE_HOME": runtime_dir / "cache",
        "MPLCONFIGDIR": runtime_dir / "matplotlib",
    }
    for name, path in environment_paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    import tempfile
    tempfile.tempdir = str(temporary_dir)


def _clean_startup_retry_directory(path: Path) -> bool:
    """Reuse a failed pre-inference directory only when it has no replay artifacts."""
    audit_root = path / "access_audits"
    allowed_top_level = {"access_audits", "environment.json", "runtime"}
    if not path.is_dir() or "access_audits" not in {child.name for child in path.iterdir()}:
        return False
    if not {child.name for child in path.iterdir()}.issubset(allowed_top_level):
        return False
    if not audit_root.is_dir():
        return False
    environment_path = path / "environment.json"
    if environment_path.exists():
        try:
            environment = read_json(environment_path)
        except (OSError, json.JSONDecodeError):
            return False
        if (environment.get("device") != "cuda:0" or environment.get("deterministic") is not True
                or environment.get("FP32") is not True or environment.get("AMP") is not False
                or environment.get("TF32") is not False or not environment.get("GPU")):
            return False
    runtime_dir = path / "runtime"
    if runtime_dir.exists():
        expected_runtime_dirs = {"cache", "matplotlib", "tmp", "torch", "torchinductor", "triton"}
        if not runtime_dir.is_dir() or {child.name for child in runtime_dir.iterdir()} != expected_runtime_dirs:
            return False
        for child in runtime_dir.iterdir():
            if not child.is_dir():
                return False
            contents = {entry.name for entry in child.iterdir()}
            if child.name == "matplotlib":
                if not contents.issubset({"fontlist-v390.json"}) or any(
                        not entry.is_file() for entry in child.iterdir()):
                    return False
            elif contents:
                return False
    try:
        from awa2_c3t_generalization.prepare_v2 import approved_protocol
        dino_assets = _dino_source_allowlist(approved_protocol())
    except (OSError, KeyError, ValueError, RuntimeError):
        return False
    audit_dirs = list(audit_root.iterdir())
    if not audit_dirs:
        return False
    for audit_dir in audit_dirs:
        if not audit_dir.is_dir():
            return False
        child_names = {child.name for child in audit_dir.iterdir()}
        if (not {"ENTRY.jsonl", "EXIT.jsonl"}.issubset(child_names)
                or not child_names.issubset({"ENTRY.jsonl", "EXIT.jsonl", "DENIALS.jsonl",
                                             "OPTIONAL_IMPORT_PROBES.jsonl"})):
            return False
        try:
            entry_lines = (audit_dir / "ENTRY.jsonl").read_text(encoding="utf-8").splitlines()
            exit_lines = (audit_dir / "EXIT.jsonl").read_text(encoding="utf-8").splitlines()
            if len(entry_lines) != 1 or len(exit_lines) != 1:
                return False
            entry, exit_receipt = json.loads(entry_lines[0]), json.loads(exit_lines[0])
        except (OSError, json.JSONDecodeError):
            return False
        if (entry.get("Guard_disabled") is not False or entry.get("Popen_patched") is not False
                or exit_receipt.get("success") is not False
                or exit_receipt.get("TEST_opened") is not False):
            return False
        optional_path = audit_dir / "OPTIONAL_IMPORT_PROBES.jsonl"
        if optional_path.exists():
            try:
                optional_probes = [json.loads(line) for line in optional_path.read_text(encoding="utf-8").splitlines()]
            except (OSError, json.JSONDecodeError):
                return False
            for probe in optional_probes:
                if (probe.get("subprocess_started") is not False
                        or probe.get("action") != "original_library_OSError_fallback"
                        or probe.get("probe") not in {"numpy.testing/SVE", "matplotlib/fontconfig"}):
                    return False
        denial_path = audit_dir / "DENIALS.jsonl"
        if not denial_path.exists():
            if exit_receipt.get("denied_requests") != 0:
                return False
            continue
        denial_lines = denial_path.read_text(encoding="utf-8").splitlines()
        if len(denial_lines) != exit_receipt.get("denied_requests") or not denial_lines:
            return False
        for line in denial_lines:
            try:
                denial = json.loads(line)
                event, args_repr = denial["event"], denial["request"]
                args = ast.literal_eval(args_repr)
            except (KeyError, ValueError, SyntaxError, json.JSONDecodeError):
                return False
            stack = denial.get("stack", [])
            if event != "open" or not isinstance(args, tuple) or len(args) < 3 or not isinstance(args[0], str):
                return False
            candidate_path = Path(args[0])
            temp_probe = any(Path(frame.get("path", "")).name == "tempfile.py"
                             and frame.get("function") == "_get_default_tempdir" for frame in stack)
            dino_source_probe = (candidate_path.resolve() in dino_assets
                                 and any(Path(frame.get("path", "")).name == "cache.py"
                                         and frame.get("function") == "load_dino" for frame in stack))
            if temp_probe:
                if (args[1] is not None or not isinstance(args[2], int) or not args[2] & os.O_CREAT
                        or candidate_path.parent not in {Path("/tmp"), Path("/var/tmp"), Path("/usr/tmp"), ROOT}
                        or "test" in candidate_path.name.lower()):
                    return False
            elif dino_source_probe:
                if (args[1] != "r" or not isinstance(args[2], int)
                        or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)):
                    return False
            else:
                return False
    return True


def independent_metrics(labels, predictions, concepts, concept_predictions, classes=50):
    """Compute all five metrics from counts, without sklearn or metrics.py."""
    import numpy as np

    y = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(predictions, dtype=np.int64)
    target = np.asarray(concepts)
    concept_pred = np.asarray(concept_predictions)
    require(y.ndim == pred.ndim == 1 and y.shape == pred.shape and len(y) > 0,
            "task label/prediction shape mismatch")
    require(target.ndim == 2 and target.shape == concept_pred.shape and target.shape[0] == len(y),
            "concept label/prediction shape mismatch")
    require(set(np.unique(y).tolist()) == set(range(classes)), "VAL must contain all task classes")
    require(np.isin(pred, np.arange(classes)).all(), "task prediction outside fixed class set")
    require(np.isin(target, (0, 1)).all() and np.isin(concept_pred, (0, 1)).all(),
            "concept labels and thresholded predictions must be binary")

    confusion = np.bincount(y * classes + pred, minlength=classes * classes).reshape(classes, classes)
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    f1_denominator = predicted + support
    class_f1 = np.divide(2 * true_positive, f1_denominator,
                         out=np.zeros(classes, dtype=np.float64), where=f1_denominator > 0)
    recall = np.divide(true_positive, support, out=np.zeros(classes, dtype=np.float64), where=support > 0)

    target_bool = target.astype(bool, copy=False)
    pred_bool = concept_pred.astype(bool, copy=False)
    concept_tp = np.logical_and(target_bool, pred_bool).sum(axis=0, dtype=np.int64).astype(np.float64)
    concept_fp = np.logical_and(~target_bool, pred_bool).sum(axis=0, dtype=np.int64).astype(np.float64)
    concept_fn = np.logical_and(target_bool, ~pred_bool).sum(axis=0, dtype=np.int64).astype(np.float64)
    concept_denominator = 2 * concept_tp + concept_fp + concept_fn
    concept_f1 = np.divide(2 * concept_tp, concept_denominator,
                           out=np.zeros(target.shape[1], dtype=np.float64), where=concept_denominator > 0)

    scale = 100.0
    return {
        "Overall Accuracy": float(np.count_nonzero(y == pred) / len(y) * scale),
        "Task Macro-F1": float(class_f1.mean() * scale),
        "Balanced Accuracy": float(recall.mean() * scale),
        "Concept Accuracy": float(np.count_nonzero(target_bool == pred_bool) / target_bool.size * scale),
        "Concept Macro-F1": float(concept_f1.mean() * scale),
    }


def compare_arrays(reference, candidate, atol, rtol):
    """Summarize a fixed-tolerance elementwise comparison."""
    import numpy as np

    expected = np.asarray(reference)
    actual = np.asarray(candidate)
    require(expected.shape == actual.shape, "array comparison shape mismatch")
    require(np.isfinite(expected).all() and np.isfinite(actual).all(), "nonfinite values in array comparison")
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    allowed = atol + rtol * np.abs(expected.astype(np.float64))
    return {
        "shape": list(expected.shape),
        "max_abs": float(difference.max(initial=0.0)),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))) if difference.size else 0.0,
        "p99_abs": float(np.percentile(difference, 99)) if difference.size else 0.0,
        "outside_tolerance": int(np.count_nonzero(difference > allowed)),
        "allclose": bool(np.all(difference <= allowed)),
        "atol": float(atol),
        "rtol": float(rtol),
    }


def _read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _row_key(row: dict) -> tuple[int, str]:
    return int(row["seed"]), str(row["arm"])


def _verify_checkpoint_sidecar(checkpoint: Path, receipt: dict, epoch: int, updates: int) -> None:
    sidecar = read_json(checkpoint.with_suffix(".json"))
    require(sidecar.get("format") == "AWA2_FAST_FULL_STATE_V1"
            and sidecar.get("sha256") == receipt["checkpoint_sha256"]
            and sidecar.get("identity") == receipt["identity"]
            and sidecar.get("optimizer_updates") == updates
            and sidecar.get("sampler", {}).get("epoch") == epoch + 1
            and sidecar.get("sampler", {}).get("next_batch") == 0,
            f"checkpoint sidecar mismatch: {checkpoint}")


def _read_historical_results(five_run: Path, full_run: Path) -> tuple[dict, dict, list[dict]]:
    five_json = read_json(five_run / "evaluation" / "PROVISIONAL_RESULTS.json")
    full_json = read_json(full_run / "evaluation" / "RESULTS.json")
    full_complete = read_json(full_run / "evaluation" / "COMPLETE.json")
    full_seal_path = full_run / "evaluation" / "IDENTITY.json"
    full_results_path = full_run / "evaluation" / "RESULTS.json"
    full_metrics_csv = full_run / "evaluation" / "metrics_per_seed.csv"
    require(five_json.get("TEST_opened") is False and five_json.get("VAL_images") == 3700,
            "five-epoch historical result identity is invalid")
    require(full_json.get("concept_note", "").startswith("class-level attribute proxy")
            and len(full_json.get("per_seed", [])) == 16,
            "twenty-epoch historical result identity is invalid")
    require(full_complete.get("status") == "COMPLETE_ALL16_FIXED_FINAL_VAL"
            and full_complete.get("TEST_opened") is False
            and full_complete.get("final_models_seal_sha256") == file_sha256(full_seal_path)
            and full_complete.get("RESULTS_sha256") == file_sha256(full_results_path)
            and full_complete.get("output_sha256", {}).get("metrics_per_seed.csv") == file_sha256(full_metrics_csv),
            "twenty-epoch historical result completion hashes differ")

    five_rows = {_row_key(row): row for row in five_json["results"]}
    full_rows = {_row_key(row): row for row in full_json["per_seed"]}
    require(set(five_rows) == {(0, arm) for arm in ARMS}, "five-epoch metric rows are incomplete")
    require(set(full_rows) == {(seed, arm) for seed in range(4) for arm in ARMS},
            "twenty-epoch metric rows are incomplete")

    csv_sets = (
        (five_rows, _read_csv_rows(five_run / "evaluation" / "PROVISIONAL_metrics_per_method.csv")),
        (full_rows, _read_csv_rows(full_metrics_csv)),
    )
    for expected_rows, csv_rows in csv_sets:
        csv_by_key = {_row_key(row): row for row in csv_rows}
        require(set(csv_by_key) == set(expected_rows), "historical JSON/CSV keys differ")
        for key, expected in expected_rows.items():
            for metric in METRIC_NAMES:
                require(math.isclose(float(csv_by_key[key][metric]), float(expected[metric]),
                                     rel_tol=0.0, abs_tol=1e-12),
                        f"historical JSON/CSV metric mismatch at {key} {metric}")
    return five_rows, full_rows, [*five_json["results"], *full_json["per_seed"]]


def _build_model_manifest(five_run: Path, full_run: Path, five_rows: dict, full_rows: dict) -> list[dict]:
    five_seal = read_json(five_run / "PROVISIONAL_ALL_FOUR_SEALED.json")
    five_protocol = read_json(five_run / "PROVISIONAL_PROTOCOL.json")
    require(five_seal.get("seed") == 0 and five_seal.get("epochs") == 5
            and five_seal.get("updates_each") == 2330 and five_seal.get("no_performance_selection") is True,
            "five-epoch endpoint seal is invalid")
    require(set(five_seal.get("endpoints", {})) == set(ARMS), "five-epoch seal arms differ")

    full_seal = read_json(full_run / "evaluation" / "IDENTITY.json")
    require(full_seal.get("TEST_access") is False and len(full_seal.get("models", [])) == 16,
            "twenty-epoch endpoint seal is invalid")
    full_entries = {(_entry["seed"], _entry["arm"]): _entry for _entry in full_seal["models"]}
    require(set(full_entries) == {(seed, arm) for seed in range(4) for arm in ARMS},
            "twenty-epoch endpoint seal keys differ")

    manifest = []
    for arm in ARMS:
        directory = five_run / "finetune_seed0" / arm
        receipt_path = directory / "TRAINING_COMPLETE.json"
        checkpoint = directory / "final_epoch5.pt"
        receipt = read_json(receipt_path)
        expected_sha = five_seal["endpoints"][arm]
        identity = receipt["identity"]
        require(receipt["status"] == "COMPLETE_FIXED_FINAL_EPOCH" and receipt["epoch"] == 5
                and receipt["optimizer_updates"] == 2330 and receipt["checkpoint_sha256"] == expected_sha
                and identity.get("seed") == 0 and identity.get("arm") == arm and identity.get("epochs") == 5
                and identity.get("StageA100_sha256") == five_protocol.get("initialization")
                and receipt.get("VALIDATION_opened") is False and receipt.get("TEST_opened") is False,
                f"five-epoch receipt mismatch for {arm}")
        require(Path(five_rows[(0, arm)]["checkpoint"]).resolve() == checkpoint.resolve()
                and five_rows[(0, arm)]["checkpoint_sha256"] == expected_sha,
                f"five-epoch historical export points at a different endpoint for {arm}")
        _verify_checkpoint_sidecar(checkpoint, receipt, 5, 2330)
        manifest.append(dict(
            phase="five_epoch", seed=0, arm=arm, epoch=5, updates=2330,
            checkpoint=checkpoint.resolve(), checkpoint_sha256=expected_sha,
            receipt=receipt, historical=five_rows[(0, arm)],
        ))

    for seed in range(4):
        for arm in ARMS:
            entry = full_entries[(seed, arm)]
            receipt = entry["receipt"]
            checkpoint = Path(entry["path"]).resolve()
            identity = receipt["identity"]
            require(entry["seed"] == seed and entry["arm"] == arm
                    and checkpoint == (full_run / f"finetune_seed{seed}" / arm / "final_epoch20.pt").resolve()
                    and receipt["epoch"] == 20 and receipt["optimizer_updates"] == 9320
                    and receipt.get("VALIDATION_opened") is False and receipt.get("TEST_opened") is False
                    and identity.get("seed") == seed and identity.get("arm") == arm
                    and identity.get("epochs") == 20
                    and identity.get("StageA100_sha256") == full_seal.get("selected_StageA_sha256"),
                    f"twenty-epoch receipt mismatch for seed={seed}, arm={arm}")
            _verify_checkpoint_sidecar(checkpoint, receipt, 20, 9320)
            manifest.append(dict(
                phase="twenty_epoch", seed=seed, arm=arm, epoch=20, updates=9320,
                checkpoint=checkpoint, checkpoint_sha256=receipt["checkpoint_sha256"],
                receipt=receipt, historical=full_rows[(seed, arm)],
            ))
    require(len(manifest) == 20 and sum(item["phase"] == "five_epoch" for item in manifest) == 4,
            "unexpected checkpoint inventory")
    return manifest


def _dino_source_allowlist(protocol: dict) -> set[Path]:
    from awa2_c3t_generalization.common import resource_path

    spec = protocol["resources"]["dinov2_vitb14"]
    identity_path = resource_path(spec["identity"]).resolve()
    repo = resource_path(spec["repo"]).resolve()
    weight_path = resource_path(spec["path"]).resolve()
    require(file_sha256(identity_path) == spec["identity_sha256"], "DINO source identity hash mismatch")
    identity = read_json(identity_path)
    require(identity.get("commit") == spec["commit"] and isinstance(identity.get("source_sha256"), dict)
            and identity["source_sha256"], "DINO registered source manifest mismatch")
    assets = {identity_path, weight_path}
    for relative_path in identity["source_sha256"]:
        source_path = (repo / relative_path).resolve()
        require(source_path.is_relative_to(repo), "DINO source manifest path escaped pinned repository")
        assets.add(source_path)
    return assets


def _source_allowlist(guard, five_run: Path, full_run: Path, manifest: list[dict], protocol: dict) -> None:
    paths = {
        PREPARED / "PLAN_SEAL.json",
        PREPARED / "VAL.csv",
        five_run / "PROVISIONAL_PROTOCOL.json",
        five_run / "PROVISIONAL_ALL_FOUR_SEALED.json",
        five_run / "evaluation" / "PROVISIONAL_RESULTS.json",
        five_run / "evaluation" / "PROVISIONAL_metrics_per_method.csv",
        full_run / "evaluation" / "IDENTITY.json",
        full_run / "evaluation" / "COMPLETE.json",
        full_run / "evaluation" / "RESULTS.json",
        full_run / "evaluation" / "metrics_per_seed.csv",
    }
    for run in (five_run, full_run):
        cache = run / "evaluation" / "VAL_cache"
        paths.update(cache / name for name in (
            "COMPLETE.json", "RAW_VAL_HASHES.json", "pool.npy", "dino.npy"))
    for item in manifest:
        paths.add(item["checkpoint"])
        paths.add(item["checkpoint"].with_suffix(".json"))
        paths.add(item["checkpoint"].parent / "TRAINING_COMPLETE.json")
    paths.update(_dino_source_allowlist(protocol))
    guard.allowed.update(path.resolve() for path in paths)


def _install_replay_audit(guard, report_path: Path, report_can_be_replaced: bool) -> None:
    """Allow only the sealed VAL manifest and this named report beyond the base TRAIN guard."""
    base_audit = guard.audit
    val_manifest = (PREPARED / "VAL.csv").resolve()
    report_resolved = report_path.resolve()

    def replay_audit(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1:3]
            writing = (isinstance(mode, str) and any(character in mode for character in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if path == val_manifest and not writing and guard.phase == "EVALUATION_ONLY" and getattr(guard, "all_models_sealed", False):
                return
            if path == report_resolved:
                if writing and report_can_be_replaced:
                    return
                if not writing and getattr(guard, "report_check_open", False):
                    return
        return base_audit(event, args)

    guard.audit = replay_audit


def _load_val_contract(guard, contract):
    import numpy as np

    from awa2_c3t_fast.common import PREPARED, sha

    seal = read_json(PREPARED / "PLAN_SEAL.json")
    require(sha(PREPARED / "VAL.csv") == seal["artifacts_sha256"]["VAL.csv"],
            "fixed VAL manifest hash changed")
    rows = _read_csv_rows(PREPARED / "VAL.csv")
    require(len(rows) == 3700 and len({row["image_id"] for row in rows}) == 3700
            and all(row["split"] == "VAL" for row in rows), "fixed VAL inventory mismatch")
    require(all(len(row.get("file_sha256", "")) == 64 for row in rows),
            "VAL image SHA256 field missing or malformed")
    labels = np.asarray([int(row["class_id"]) for row in rows], dtype=np.int64)
    require(set(np.unique(labels).tolist()) == set(range(50)), "VAL must contain all 50 classes")
    concepts = contract["states"][labels].astype(np.uint8, copy=True)
    require(concepts.shape == (3700, 85) and contract["reliable"].all(),
            "TRAIN-L150 class proxy is incomplete")

    for row in rows:
        image_path = (guard.image_root / row["image_id"]).resolve()
        require(image_path.is_relative_to(guard.image_root), "VAL image path escaped approved image root")
        row["path"] = str(image_path)
    guard.images.update(Path(row["path"]) for row in rows)
    return rows, labels, concepts


def _load_and_check_caches(five_run: Path, full_run: Path, val_manifest_sha: str):
    import numpy as np

    caches = {}
    receipts = {}
    for phase, run in (("five_epoch", five_run), ("twenty_epoch", full_run)):
        directory = run / "evaluation" / "VAL_cache"
        receipt = read_json(directory / "COMPLETE.json")
        identity = receipt["identity"]
        seal_path = (run / "PROVISIONAL_ALL_FOUR_SEALED.json" if phase == "five_epoch"
                     else run / "evaluation" / "IDENTITY.json")
        require(receipt.get("TEST_opened") is False
                and identity.get("TEST") is False
                and identity.get("VAL_manifest_sha256") == val_manifest_sha
                and identity.get("final_models_seal_sha256") == file_sha256(seal_path)
                and identity.get("precision") == "FP32"
                and "CenterCrop299" in identity.get("crop", ""),
                f"{phase} VAL cache identity mismatch")
        arrays = {}
        for name, width in (("pool.npy", 512), ("dino.npy", 768)):
            path = directory / name
            require(file_sha256(path) == receipt["sha256"][name], f"{phase} {name} checksum mismatch")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            require(array.shape == (3700, width) and array.dtype == np.float32
                    and np.isfinite(array).all(), f"{phase} {name} shape/value mismatch")
            arrays[name] = array
        raw_hashes_path = directory / "RAW_VAL_HASHES.json"
        require(file_sha256(raw_hashes_path) == receipt["sha256"]["RAW_VAL_HASHES.json"],
                f"{phase} raw VAL hash manifest checksum mismatch")
        raw_hashes = read_json(raw_hashes_path)
        require(len(raw_hashes) == 3700, f"{phase} raw VAL hash inventory mismatch")
        caches[phase] = arrays
        receipts[phase] = dict(identity=identity, checksum=receipt["sha256"], raw_hashes=raw_hashes)
    require(receipts["five_epoch"]["raw_hashes"] == receipts["twenty_epoch"]["raw_hashes"],
            "five- and twenty-epoch cached VAL image identities differ")
    for name in ("pool.npy", "dino.npy", "RAW_VAL_HASHES.json"):
        require(receipts["five_epoch"]["checksum"][name] == receipts["twenty_epoch"]["checksum"][name],
                f"five- and twenty-epoch cache bytes differ for {name}")
    return caches, receipts


def _extract_raw_features(rows, protocol, contract, stagea_run, device, batch_size, output_dir):
    import numpy as np
    import torch

    from awa2_c3t_fast.cache import load_dino, load_stagea, pool_forward
    from awa2_c3t_fast.data import canonical_primary

    core, stagea_sha = load_stagea(protocol, contract, device, stagea_run)
    dino_model = load_dino(protocol, device)
    pool_features = np.empty((len(rows), 512), dtype=np.float32)
    dino_features = np.empty((len(rows), 768), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            for offset, row in enumerate(batch_rows, start):
                require(file_sha256(Path(row["path"])) == row["file_sha256"],
                        f"VAL image hash changed at index {offset}")
            images = [canonical_primary(row["path"]) for row in batch_rows]
            primary = torch.stack([views[0] for views in images]).to(device)
            dino_images = torch.stack([views[1] for views in images]).to(device)
            pooled = pool_forward(core.pre_concept_model, primary)
            cls = dino_model.forward_features(dino_images)["x_norm_clstoken"]
            require(torch.isfinite(pooled).all() and torch.isfinite(cls).all(),
                    "nonfinite raw-image encoder features")
            pool_features[start:start + len(batch_rows)] = pooled.cpu().numpy()
            dino_features[start:start + len(batch_rows)] = cls.cpu().numpy()
            if start % (batch_size * 10) == 0:
                print(f"RAW_VAL_FEATURES {start}/{len(rows)}", flush=True)

    features_dir = output_dir / "raw_features"
    features_dir.mkdir(exist_ok=False)
    np.save(features_dir / "pool.npy", pool_features, allow_pickle=False)
    np.save(features_dir / "dino.npy", dino_features, allow_pickle=False)
    del dino_model
    return pool_features, dino_features, stagea_sha, core


def _manual_model_forward(model, pool, dino_features):
    """Independently spell out adapter, concept-generator, probability and task-head paths."""
    import torch
    from torch.nn import functional as F

    core = model.core
    require(core.shared_prob_gen and len(core.concept_context_generators) == 85
            and len(core.concept_prob_generators) == 1,
            "AwA2 shared 85-concept probability generator layout changed")
    feature = core.pre_concept_model.fc(pool + model.adapter(dino_features))
    require(feature.shape[1] == 1000, "pre-concept feature dimension mismatch")
    require(torch.isfinite(feature).all(), "nonfinite post-adapter feature")
    manual_contexts = []
    module_contexts = []
    for generator in core.concept_context_generators:
        require(len(generator) == 2 and isinstance(generator[0], torch.nn.Linear)
                and generator[0].weight.shape == (64, 1000)
                and isinstance(generator[1], torch.nn.LeakyReLU)
                and math.isclose(generator[1].negative_slope, 0.01, rel_tol=0.0, abs_tol=0.0),
                "context generator Linear/LeakyReLU layout mismatch")
        linear_context = F.linear(feature, generator[0].weight, generator[0].bias)
        independent_context = F.leaky_relu(linear_context, negative_slope=generator[1].negative_slope)
        module_context = generator(feature)
        manual_contexts.append(independent_context)
        module_contexts.append(module_context)
    contexts = torch.stack(manual_contexts, dim=1)
    module_contexts = torch.stack(module_contexts, dim=1)
    require(contexts.shape[1:] == (85, 64), "context generator output shape mismatch")
    require(torch.isfinite(contexts).all() and torch.isfinite(module_contexts).all(),
            "nonfinite concept context generator output")
    probability_generator = core.concept_prob_generators[0]
    require(isinstance(probability_generator, torch.nn.Linear)
            and probability_generator.weight.shape == (1, 64), "concept probability generator shape mismatch")
    probability_logits = F.linear(contexts, probability_generator.weight, probability_generator.bias).squeeze(-1)
    probabilities = torch.sigmoid(probability_logits)
    module_probability_logits = probability_generator(contexts).squeeze(-1)
    module_probabilities = core.sigmoid(module_probability_logits)
    require(torch.isfinite(probabilities).all() and torch.isfinite(module_probabilities).all(),
            "nonfinite concept probability generator output")
    positive, negative = contexts[..., :32], contexts[..., 32:]
    embedded = positive * probabilities.unsqueeze(-1) + negative * (1 - probabilities.unsqueeze(-1))
    flat_embedding = embedded.reshape(len(pool), 85 * 32)

    require(len(core.c2y_model) == 1 and isinstance(core.c2y_model[0], torch.nn.Linear),
            "task head is not the expected single native linear layer")
    head = core.c2y_model[0]
    require(head.weight.shape == (50, 85 * 32), "task head class/concept layout mismatch")
    direct_logits = F.linear(flat_embedding, head.weight, head.bias)
    wrapped_logits = core.c2y_model(flat_embedding)
    native_embedding = core.compute_concept_embedding(positive, negative, probabilities)
    native_logits = core.predict_task_from_concept_embedding(native_embedding)[1]
    student_output = model(pool, dino_features)
    require(torch.isfinite(direct_logits).all() and torch.isfinite(student_output["logits"]).all()
            and torch.isfinite(student_output["p"]).all(), "nonfinite task-head or Student output")

    checks = {
        "context_generators_manual_vs_module": compare_arrays(contexts.detach().cpu().numpy(),
                                                               module_contexts.detach().cpu().numpy(),
                                                               OUTPUT_ATOL, OUTPUT_RTOL),
        "probability_generator_manual_vs_module": compare_arrays(
            probabilities.detach().cpu().numpy(), module_probabilities.detach().cpu().numpy(),
            OUTPUT_ATOL, OUTPUT_RTOL),
        "embedding_vs_native": compare_arrays(embedded.detach().cpu().numpy(),
                                               native_embedding.detach().cpu().numpy(),
                                               OUTPUT_ATOL, OUTPUT_RTOL),
        "probability_vs_student": compare_arrays(probabilities.detach().cpu().numpy(),
                                                  student_output["p"].detach().cpu().numpy(),
                                                  OUTPUT_ATOL, OUTPUT_RTOL),
        "head_linear_vs_wrapper": compare_arrays(direct_logits.detach().cpu().numpy(),
                                                  wrapped_logits.detach().cpu().numpy(),
                                                  OUTPUT_ATOL, OUTPUT_RTOL),
        "head_vs_native_task_path": compare_arrays(direct_logits.detach().cpu().numpy(),
                                                    native_logits.detach().cpu().numpy(),
                                                    OUTPUT_ATOL, OUTPUT_RTOL),
        "logits_vs_student": compare_arrays(direct_logits.detach().cpu().numpy(),
                                             student_output["logits"].detach().cpu().numpy(),
                                             OUTPUT_ATOL, OUTPUT_RTOL),
    }
    return direct_logits, probabilities, checks


def _evaluate_one(model_entry, core, raw_pool, raw_dino, cache_pool, cache_dino,
                  labels, concepts, rows, output_dir, device, batch_size):
    import numpy as np
    import torch
    import copy

    from awa2_c3t_fast.models import Student

    checkpoint = model_entry["checkpoint"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(payload.get("identity") == model_entry["receipt"]["identity"]
            and payload.get("precision") == "FP32" and payload.get("AMP") is False
            and payload.get("progress", {}).get("updates") == model_entry["updates"]
            and payload.get("sampler", {}).get("epoch") == model_entry["epoch"] + 1
            and payload.get("sampler", {}).get("next_batch") == 0,
            f"checkpoint payload identity/budget mismatch for {checkpoint}")
    model = Student(copy.deepcopy(core))
    model.load_state_dict(payload["model"], strict=True)
    del payload
    model.eval().requires_grad_(False).to(device)

    result_arrays = {}
    model_checks = {name: [] for name in (
        "context_generators_manual_vs_module", "probability_generator_manual_vs_module", "embedding_vs_native",
        "probability_vs_student", "head_linear_vs_wrapper", "head_vs_native_task_path",
        "logits_vs_student")}
    for source_name, pools, dino_values in (
        ("raw", raw_pool, raw_dino),
        ("cache", cache_pool, cache_dino),
    ):
        logits_parts, probability_parts = [], []
        with torch.inference_mode():
            for start in range(0, len(labels), batch_size):
                stop = min(start + batch_size, len(labels))
                pool_batch = torch.from_numpy(np.asarray(pools[start:stop]).copy()).to(device)
                dino_batch = torch.from_numpy(np.asarray(dino_values[start:stop]).copy()).to(device)
                logits, probabilities, checks = _manual_model_forward(model, pool_batch, dino_batch)
                logits_parts.append(logits.detach().cpu().numpy())
                probability_parts.append(probabilities.detach().cpu().numpy())
                for name, value in checks.items():
                    model_checks[name].append(value)
        logits_array = np.concatenate(logits_parts, axis=0).astype(np.float32, copy=False)
        probability_array = np.concatenate(probability_parts, axis=0).astype(np.float32, copy=False)
        prediction_array = logits_array.argmax(axis=1).astype(np.int64, copy=False)
        concept_prediction_array = (probability_array >= 0.5).astype(np.uint8)
        result_arrays[source_name] = dict(
            logits=logits_array,
            probabilities=probability_array,
            predictions=prediction_array,
            concept_predictions=concept_prediction_array,
            metrics=independent_metrics(labels, prediction_array, concepts, concept_prediction_array),
        )

    output_checks = {
        name: {
            "allclose": all(item["allclose"] for item in values),
            "max_abs": max(item["max_abs"] for item in values),
            "outside_tolerance": sum(item["outside_tolerance"] for item in values),
            "atol": OUTPUT_ATOL,
            "rtol": OUTPUT_RTOL,
        }
        for name, values in model_checks.items()
    }
    raw, cached = result_arrays["raw"], result_arrays["cache"]
    logit_comparison = compare_arrays(cached["logits"], raw["logits"], OUTPUT_ATOL, OUTPUT_RTOL)
    probability_comparison = compare_arrays(cached["probabilities"], raw["probabilities"], OUTPUT_ATOL, OUTPUT_RTOL)
    prediction_mismatches = int(np.count_nonzero(cached["predictions"] != raw["predictions"]))
    concept_mismatches = int(np.count_nonzero(cached["concept_predictions"] != raw["concept_predictions"]))
    task_mismatch_indices = np.flatnonzero(cached["predictions"] != raw["predictions"]).astype(int).tolist()
    concept_mismatch_by_image = np.count_nonzero(
        cached["concept_predictions"] != raw["concept_predictions"], axis=1).astype(int)
    concept_mismatch_indices = np.flatnonzero(concept_mismatch_by_image).astype(int).tolist()

    phase_slug = "ft5" if model_entry["phase"] == "five_epoch" else "ft20"
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    prediction_path = prediction_dir / f"{phase_slug}_seed{model_entry['seed']}_{model_entry['arm']}.npz"
    with prediction_path.open("xb") as stream:
        np.savez_compressed(
            stream,
            image_ids=np.asarray([row["image_id"] for row in rows], dtype="U"),
            task_labels=np.asarray(labels, dtype=np.int64),
            concept_labels=np.asarray(concepts, dtype=np.uint8),
            raw_logits=raw["logits"],
            raw_predictions=raw["predictions"],
            raw_concept_probabilities=raw["probabilities"],
            raw_concept_predictions=raw["concept_predictions"],
            cache_logits=cached["logits"],
            cache_predictions=cached["predictions"],
            cache_concept_probabilities=cached["probabilities"],
            cache_concept_predictions=cached["concept_predictions"],
        )

    historical = model_entry["historical"]
    require(file_sha256(checkpoint) == model_entry["checkpoint_sha256"],
            f"checkpoint changed during inference: {checkpoint}")
    metric_differences = {
        source_name: {metric: float(values["metrics"][metric] - float(historical[metric]))
                      for metric in METRIC_NAMES}
        for source_name, values in result_arrays.items()
    }
    metric_matches = {
        source_name: all(abs(value) <= METRIC_ATOL_PERCENT for value in metrics.values())
        for source_name, metrics in metric_differences.items()
    }
    prediction_receipt = dict(
        file=str(prediction_path.relative_to(output_dir)),
        sha256=file_sha256(prediction_path),
        bytes=prediction_path.stat().st_size,
        arrays={
            "task_labels": [3700], "concept_labels": [3700, 85],
            "raw_logits": [3700, 50], "raw_predictions": [3700],
            "raw_concept_probabilities": [3700, 85], "raw_concept_predictions": [3700, 85],
            "cache_logits": [3700, 50], "cache_predictions": [3700],
            "cache_concept_probabilities": [3700, 85], "cache_concept_predictions": [3700, 85],
        },
    )
    record = dict(
        phase=model_entry["phase"], seed=model_entry["seed"], arm=model_entry["arm"],
        method={"D": "Top-1", "M": "Top-3"}.get(model_entry["arm"], model_entry["arm"]),
        epoch=model_entry["epoch"], updates=model_entry["updates"],
        checkpoint=str(model_entry["checkpoint"]), checkpoint_sha256=model_entry["checkpoint_sha256"],
        checkpoint_sha256_after_inference=file_sha256(checkpoint),
        original_metrics={metric: float(historical[metric]) for metric in METRIC_NAMES},
        raw_image_metrics=raw["metrics"], cached_feature_metrics=cached["metrics"],
        raw_minus_original=metric_differences["raw"], cache_minus_original=metric_differences["cache"],
        raw_metrics_match_original=metric_matches["raw"], cache_metrics_match_original=metric_matches["cache"],
        raw_vs_cache_logits=logit_comparison,
        raw_vs_cache_concept_probabilities=probability_comparison,
        raw_vs_cache_task_prediction_mismatches=prediction_mismatches,
        raw_vs_cache_concept_threshold_mismatches=concept_mismatches,
        raw_vs_cache_task_mismatch_indices=task_mismatch_indices,
        raw_vs_cache_task_mismatch_image_ids=[rows[index]["image_id"] for index in task_mismatch_indices],
        raw_vs_cache_concept_mismatch_indices=concept_mismatch_indices,
        raw_vs_cache_concept_mismatch_image_ids=[rows[index]["image_id"] for index in concept_mismatch_indices],
        raw_vs_cache_concept_mismatch_counts_by_image=concept_mismatch_by_image.tolist(),
        forward_path_checks=output_checks,
        prediction_file=prediction_receipt,
    )
    del model
    return record


def _write_csv_new(path: Path, rows: list[dict]) -> None:
    columns = [
        "phase", "seed", "arm", "method", "epoch", "updates", "checkpoint_sha256",
        "raw_metrics_match_original", "cache_metrics_match_original",
        "raw_vs_cache_task_prediction_mismatches", "raw_vs_cache_concept_threshold_mismatches",
        "raw_logits_max_abs", "raw_concept_probability_max_abs",
        *[f"original_{metric}" for metric in METRIC_NAMES],
        *[f"raw_{metric}" for metric in METRIC_NAMES],
        *[f"cache_{metric}" for metric in METRIC_NAMES],
        *[f"raw_minus_original_{metric}" for metric in METRIC_NAMES],
        *[f"cache_minus_original_{metric}" for metric in METRIC_NAMES],
    ]
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {key: row[key] for key in (
                "phase", "seed", "arm", "method", "epoch", "updates", "checkpoint_sha256",
                "raw_metrics_match_original", "cache_metrics_match_original",
                "raw_vs_cache_task_prediction_mismatches", "raw_vs_cache_concept_threshold_mismatches")}
            out["raw_logits_max_abs"] = row["raw_vs_cache_logits"]["max_abs"]
            out["raw_concept_probability_max_abs"] = row["raw_vs_cache_concept_probabilities"]["max_abs"]
            for metric in METRIC_NAMES:
                out[f"original_{metric}"] = row["original_metrics"][metric]
                out[f"raw_{metric}"] = row["raw_image_metrics"][metric]
                out[f"cache_{metric}"] = row["cached_feature_metrics"][metric]
                out[f"raw_minus_original_{metric}"] = row["raw_minus_original"][metric]
                out[f"cache_minus_original_{metric}"] = row["cache_minus_original"][metric]
            writer.writerow(out)


def _render_report(output_dir: Path, metadata: dict, rows: list[dict], feature_checks: dict,
                   report_template: bool) -> str:
    count = len(rows)
    failures = []
    if count != 20:
        failures.append(f"expected 20 sealed checkpoints, received {count}")
    for phase, checks in feature_checks.items():
        for name, result in checks.items():
            if not result["allclose"]:
                failures.append(f"{phase} cache {name} exceeded its fixed feature tolerance")
    for row in rows:
        if not row["raw_metrics_match_original"]:
            failures.append(f"{row['phase']} seed={row['seed']} arm={row['arm']} raw-image metrics differ from archived metrics")
        if not row["cache_metrics_match_original"]:
            failures.append(f"{row['phase']} seed={row['seed']} arm={row['arm']} cached-feature metrics differ from archived metrics")
        if not row["raw_vs_cache_logits"]["allclose"] or not row["raw_vs_cache_concept_probabilities"]["allclose"]:
            failures.append(f"{row['phase']} seed={row['seed']} arm={row['arm']} raw/cache outputs exceed fixed tolerance")
        if row["raw_vs_cache_task_prediction_mismatches"]:
            failures.append(
                f"{row['phase']} seed={row['seed']} arm={row['arm']} has "
                f"{row['raw_vs_cache_task_prediction_mismatches']} task prediction differences; "
                f"first indices/IDs={list(zip(row['raw_vs_cache_task_mismatch_indices'][:20], row['raw_vs_cache_task_mismatch_image_ids'][:20]))}"
            )
        if row["raw_vs_cache_concept_threshold_mismatches"]:
            failures.append(
                f"{row['phase']} seed={row['seed']} arm={row['arm']} has "
                f"{row['raw_vs_cache_concept_threshold_mismatches']} concept threshold differences; "
                f"first affected sample indices/IDs={list(zip(row['raw_vs_cache_concept_mismatch_indices'][:20], row['raw_vs_cache_concept_mismatch_image_ids'][:20]))}"
            )
        for check_name, value in row["forward_path_checks"].items():
            if not value["allclose"]:
                failures.append(
                    f"{row['phase']} seed={row['seed']} arm={row['arm']} {check_name} differs "
                    f"(max_abs={value['max_abs']:.9g}, outside_tolerance={value['outside_tolerance']})"
                )

    status = "PASS_REPRODUCED" if not failures and count == 20 else "DIFFERENCE_FOUND"
    lines = [
        "# AwA2 独立评价复核报告",
        "",
        f"复核状态：**{status}**",
        "",
        f"输出目录：`{output_dir}`。评价模型数 {count}，其中五轮 FT0 为 4 个，二十轮四种子为 16 个。",
        "固定 VAL 为 3700 张图像、50 类和 85 个 TRAIN-L150 类级属性代理。没有访问 TEST，也没有训练、调整阈值、挑选 checkpoint 或修改模型参数。",
        "",
        "## 复核方式",
        "",
        "脚本从固定 VAL 原图重新前向计算 ResNet 池化特征和 DINO CLS 特征，并与五轮、二十轮各自封存的 VAL 缓存逐元素比较。随后对每个终点 checkpoint 分别执行原图特征推理和缓存特征推理。预测文件保留两条路径的逐样本 logits、task predictions、85 个概念概率、0.5 阈值概念预测、task labels、concept labels 和 image IDs。",
        "",
        "历史归档只保存聚合指标，没有旧版逐样本 logits/概率文件。因此逐样本比较以相应归档 cache 的独立重算输出作为参照，历史指标 JSON/CSV 则逐模型、逐五项直接对照。",
        "",
        "指标由本脚本的 NumPy 混淆计数实现计算，没有调用 `awa2_c3t_fast/metrics.py` 或 sklearn。Macro-F1 固定包含 50 个 task 类，零分母类别记 0；Concept Macro-F1 对 85 个属性逐列计算二元 F1 后求宏平均。概念阈值固定为 p≥0.5。",
        "",
        f"原图/缓存特征比较固定 atol={FEATURE_ATOL:g}, rtol={FEATURE_RTOL:g}。原图/缓存模型输出和实际前向路径比较固定 atol={OUTPUT_ATOL:g}, rtol={OUTPUT_RTOL:g}。聚合指标匹配容差固定为 {METRIC_ATOL_PERCENT:g} 个百分点。",
        "",
        "## 原图特征与缓存比较",
        "",
        "| Run | 特征 | 最大绝对差 | RMSE | 超容差元素 | 结果 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for phase, checks in feature_checks.items():
        for name, result in checks.items():
            lines.append(f"| {phase} | {name} | {result['max_abs']:.9g} | {result['rmse']:.9g} | {result['outside_tolerance']} | {'PASS' if result['allclose'] else 'FAIL'} |")
    lines += [
        "",
        "## 逐 checkpoint 指标",
        "",
        "| Run | Seed | Method | 指标源 | Task Acc | Task Macro-F1 | Balanced Acc | Concept Acc | Concept Macro-F1 | 与原结果一致 |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        for source, metric_key, matched in (
            ("原图前向", "raw_image_metrics", "raw_metrics_match_original"),
            ("缓存复算", "cached_feature_metrics", "cache_metrics_match_original"),
        ):
            values = row[metric_key]
            lines.append(
                f"| {row['phase']} | {row['seed']} | {row['method']} | {source} | "
                f"{values['Overall Accuracy']:.10f} | {values['Task Macro-F1']:.10f} | "
                f"{values['Balanced Accuracy']:.10f} | {values['Concept Accuracy']:.10f} | "
                f"{values['Concept Macro-F1']:.10f} | {'PASS' if row[matched] else 'FAIL'} |"
            )
    lines += [
        "",
        "## 前向路径与样本级差异",
        "",
        "每个模型均核查了 85 个 context generator、共享概念概率 Linear+sigmoid、概念 embedding 组合、50×2720 task head、head wrapper 与 Student 常规 forward。逐样本输出对比摘要如下。",
        "",
        "| Run | Seed | Method | Logits max abs | 概率 max abs | Task 预测差异数 | 概念阈值差异数 | 手动/模型路径 |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        path_ok = all(value["allclose"] for value in row["forward_path_checks"].values())
        lines.append(
            f"| {row['phase']} | {row['seed']} | {row['method']} | "
            f"{row['raw_vs_cache_logits']['max_abs']:.9g} | "
            f"{row['raw_vs_cache_concept_probabilities']['max_abs']:.9g} | "
            f"{row['raw_vs_cache_task_prediction_mismatches']} | "
            f"{row['raw_vs_cache_concept_threshold_mismatches']} | {'PASS' if path_ok else 'FAIL'} |"
        )
    lines += [
        "",
        "## 判定",
        "",
    ]
    if failures:
        lines.append("发现以下可定位差异。差异不会自动触发参数、阈值或历史结果修改。")
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("全部 20 个 checkpoint 的原图与缓存特征、独立前向、逐模型五项指标均通过固定容差复核。对当前审计范围，评价/导出代码差异排查完成。")
    lines += [
        "",
        f"原始图片数量为 {metadata['VAL_images']}，TEST 访问标记为 false。逐样本文件及其 SHA256 清单见 `{output_dir / 'REPLAY_RESULTS.json'}`。",
        "",
    ]
    if report_template:
        lines.insert(1, REPORT_GENERATED_MARKER)
    return "\n".join(lines)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--five-run-dir", type=Path, default=FIVE_DEFAULT)
    parser.add_argument("--full-run-dir", type=Path, default=FULL_DEFAULT)
    parser.add_argument("--stagea-run", type=Path, default=STAGEA_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    five_run = args.five_run_dir.resolve()
    full_run = args.full_run_dir.resolve()
    stagea_run = args.stagea_run.resolve()
    output_dir = args.output_dir.resolve()
    report_template = False
    report_template_sha256 = None
    retry_existing_output = output_dir.exists()

    require(five_run.is_relative_to(PACKAGE / "runs") and full_run.is_relative_to(PACKAGE / "runs")
            and stagea_run.is_relative_to(PACKAGE / "runs"), "input run directories must be inside package runs")
    require(output_dir.is_relative_to(PACKAGE / "runs")
            and len({five_run, full_run, stagea_run}) == 3
            and all(not output_dir.is_relative_to(source) and not source.is_relative_to(output_dir)
                    for source in (five_run, full_run, stagea_run))
            and (not retry_existing_output or _clean_startup_retry_directory(output_dir)),
            "output directory must be new or contain only a data-free failed startup audit")
    require(args.batch_size > 0, "batch size must be positive")
    require(not REPORT_PATH.is_symlink(), "report path must be a regular workspace file")
    if REPORT_PATH.exists():
        require(REPORT_PATH.is_file() and REPORT_PATH.stat().st_nlink == 1,
                "report path must be a standalone regular file")
        old_report = REPORT_PATH.read_text(encoding="utf-8")
        require(REPORT_TEMPLATE_MARKER in old_report,
                "report exists and is not the pending template; preserve it instead of overwriting")
        report_template = True
        report_template_sha256 = hashlib.sha256(old_report.encode("utf-8")).hexdigest()

    from awa2_c3t_fast.common import output_dir as validate_output_dir
    from awa2_c3t_fast.guard import guard_for
    from awa2_c3t_fast.lineage import completed_stagea
    from awa2_c3t_generalization.prepare_v2 import approved_protocol

    completed_stagea(stagea_run)
    pinned_protocol = approved_protocol()
    _dino_source_allowlist(pinned_protocol)
    five_rows, full_rows, _ = _read_historical_results(five_run, full_run)
    model_manifest = _build_model_manifest(five_run, full_run, five_rows, full_rows)
    for model_entry in model_manifest:
        require(file_sha256(model_entry["checkpoint"]) == model_entry["checkpoint_sha256"],
                f"sealed checkpoint SHA mismatch: {model_entry['checkpoint']}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if not retry_existing_output:
        output_dir.mkdir(exist_ok=False)
    output_dir = validate_output_dir(output_dir)
    guard = guard_for(output_dir, "independent_replay", stagea_run=stagea_run)
    _source_allowlist(guard, five_run, full_run, model_manifest, pinned_protocol)
    _install_replay_audit(guard, REPORT_PATH, report_template or not REPORT_PATH.exists())

    with guard:
        from awa2_c3t_fast.common import require as project_require, sha
        from awa2_c3t_fast.common import owner_device
        from awa2_c3t_fast.runtime import cpu_gate, load_inputs

        cpu_gate()
        _configure_private_runtime(output_dir)
        guard.all_models_sealed = True
        guard.phase = "EVALUATION_ONLY"
        device = owner_device(args.device, output_dir, stagea_run)
        protocol, _, contract = load_inputs(guard)
        project_require(protocol == pinned_protocol, "approved data/model protocol changed during replay")
        rows, labels, concepts = _load_val_contract(guard, contract)
        val_manifest_sha = sha(PREPARED / "VAL.csv")
        caches, cache_receipts = _load_and_check_caches(five_run, full_run, val_manifest_sha)
        expected_image_hashes = [
            {"image_id": row["image_id"], "sha256": row["file_sha256"]} for row in rows
        ]
        for phase, receipt in cache_receipts.items():
            project_require(receipt["raw_hashes"] == expected_image_hashes,
                            f"{phase} cached VAL sample order/hash differs from fixed manifest")

        raw_pool, raw_dino, stagea_sha, core = _extract_raw_features(
            rows, protocol, contract, stagea_run, device, args.batch_size, output_dir)
        selected_stagea = completed_stagea(stagea_run)
        project_require(stagea_sha == selected_stagea["sha256"], "raw features loaded a different StageA checkpoint")

        feature_checks = {}
        for phase in ("five_epoch", "twenty_epoch"):
            feature_checks[phase] = {
                "ResNet34 pooled feature": compare_arrays(caches[phase]["pool.npy"], raw_pool,
                                                           FEATURE_ATOL, FEATURE_RTOL),
                "DINO CLS feature": compare_arrays(caches[phase]["dino.npy"], raw_dino,
                                                   FEATURE_ATOL, FEATURE_RTOL),
            }

        core = core.eval().requires_grad_(False)
        records = []
        for model_entry in model_manifest:
            phase = model_entry["phase"]
            records.append(_evaluate_one(
                model_entry, core, raw_pool, raw_dino,
                caches[phase]["pool.npy"], caches[phase]["dino.npy"],
                labels, concepts, rows, output_dir, device, args.batch_size,
            ))
            print(f"REPLAY_DONE {phase} seed={model_entry['seed']} arm={model_entry['arm']}", flush=True)

        _write_csv_new(output_dir / "per_checkpoint_metrics.csv", records)
        prediction_files = [record["prediction_file"] for record in records]
        results = {
            "status": "COMPLETE_INDEPENDENT_VAL_REPLAY",
            "dataset": "AwA2_closedset_v2",
            "VAL_images": 3700,
            "classes": 50,
            "concepts": 85,
            "concept_threshold": 0.5,
            "concept_target": "TRAIN-L150-derived class-level proxy",
            "TEST_access": False,
            "optimizer_updates": 0,
            "checkpoint_count": len(records),
            "stagea_sha256": stagea_sha,
            "VAL_manifest_sha256": val_manifest_sha,
            "feature_tolerances": {"atol": FEATURE_ATOL, "rtol": FEATURE_RTOL},
            "output_tolerances": {"atol": OUTPUT_ATOL, "rtol": OUTPUT_RTOL},
            "metric_atol_percentage_points": METRIC_ATOL_PERCENT,
            "feature_comparisons": feature_checks,
            "cache_receipts": cache_receipts,
            "raw_feature_files": {
                "pool.npy": file_sha256(output_dir / "raw_features" / "pool.npy"),
                "dino.npy": file_sha256(output_dir / "raw_features" / "dino.npy"),
            },
            "prediction_files": prediction_files,
            "records": records,
        }
        write_json_new(output_dir / "REPLAY_RESULTS.json", results)
        metadata = {"VAL_images": len(rows), "TEST_access": False}
        report = _render_report(output_dir, metadata, records, feature_checks, report_template)
        run_report_path = output_dir / REPORT_PATH.name
        with run_report_path.open("x", encoding="utf-8") as stream:
            stream.write(report)
        if report_template:
            guard.report_check_open = True
            project_require(file_sha256(REPORT_PATH) == report_template_sha256,
                            "report template changed during replay; preserve it and review the run report")
            guard.report_check_open = False
        report_mode = "w" if report_template else "x"
        with REPORT_PATH.open(report_mode, encoding="utf-8") as stream:
            stream.write(report)
        print(f"REPLAY_REPORT {REPORT_PATH}", flush=True)
        print(f"REPLAY_OUTPUT {output_dir}", flush=True)

        all_pass = all(check["allclose"] for checks in feature_checks.values() for check in checks.values())
        all_pass = all_pass and all(
            row["raw_metrics_match_original"] and row["cache_metrics_match_original"]
            and row["raw_vs_cache_logits"]["allclose"]
            and row["raw_vs_cache_concept_probabilities"]["allclose"]
            and row["raw_vs_cache_task_prediction_mismatches"] == 0
            and row["raw_vs_cache_concept_threshold_mismatches"] == 0
            and all(value["allclose"] for value in row["forward_path_checks"].values())
            for row in records
        )
        return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

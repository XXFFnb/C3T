"""Standard-library utilities; importing this module performs no model/data execution."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-polarity-necessity-stagea0-ft0123-v1"
ARMS = ("FLIP", "SHUFFLE", "RANDOM_RIVAL")
CPU_FILES = ("__init__.py", "common.py", "method.py", "algebra.py", "check.py", "protocol.json")
FILES = CPU_FILES + ("runtime.py", "native.py", "train.py", "evaluate.py", "README_RUN_BY_OWNER.md", "PREFLIGHT_REVIEW.md")


def require(value, message):
    if not bool(value):
        raise RuntimeError("POLARITY_ABLATION_STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def stable_json(path, value):
    if Path(path).exists():
        require(read_json(path) == value, "registered artifact changed: " + str(path))
    else:
        json_new(path, value)


def csv_new(path, rows):
    rows = list(rows)
    require(bool(rows), "empty CSV has no schema")
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def setup():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["stagea_seed"] == 0 and p["finetune_seeds"] == [0, 1, 2, 3]
        and p["new_arms"] == list(ARMS) and (p["epochs"], p["steps_per_epoch"], p["total_updates"], p["batch_size"]) == (20, 75, 1500, 64)
        and p["extra_weight"] == .1 and p["top_k"] == 1 and p["new_parameters"] == 0
        and p["sample_std_ddof"] == 1 and p["duplicate_exclude_ids"] == ["3310"]
        and (p["CPU_algebra_atol"], p["CPU_algebra_rtol"], p["native_gradient_atol"], p["native_gradient_rtol"]) == (1e-10, 1e-10, 1e-6, 1e-5)
        and not p["TEST_access"] and not p["VAL_selection"] and not p["old_sources_modified"], "fixed protocol changed")
    require(p["output"] == "c3t_polarity_ablation/runs/stagea0_ft0123", "output path changed")
    out = ROOT / p["output"]
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"),
                           ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    sys.path.insert(0, str(ROOT / "cem"))
    return p, out


def cpu_sources():
    names = ["c3t_polarity_ablation/" + n for n in CPU_FILES] + ["c3t/method.py"]
    return {name: sha(ROOT / name) for name in names}


def verify_algebra(out):
    require(not (out / "FAIL_LOCK.json").exists(), "FAIL lock present; preserve records")
    record = read_json(out / "ALGEBRA_PASS.json")
    require(record["status"] == "PASS" and record["protocol"] == PROTOCOL and record["optimizer_updates"] == 0
        and record["real_models_loaded"] == 0 and record["CUDA_VISIBLE_DEVICES"] == ""
        and record["CPU_source_sha256"] == cpu_sources() and not record["TRAIN_opened"]
        and not record["VAL_opened"] and not record["TEST_opened"], "real unchanged CPU algebra PASS required")
    return record


def fail(out, stage, error):
    name = "FAIL_" + stage + "_" + str(time.time_ns()) + ".json"
    json_new(out / name, dict(status="FAIL_STOP", error=repr(error), traceback=traceback.format_exc(), no_automatic_retry=True))
    if not (out / "FAIL_LOCK.json").exists():
        json_new(out / "FAIL_LOCK.json", dict(status="STOP", first_failure=name, preserve_records=True))

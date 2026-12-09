"""Standard-library entry and immutable records. No numerical/model work at import."""
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback
from c3t_polarity_ablation.common import sha, read_json, json_new, stable_json, csv_new

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-random-rival-same-state-coverage-matched-stagea0-ft0123-v1"
CPU_FILES = ("__init__.py", "common.py", "protocol.json", "method.py", "algebra.py", "check.py")
FILES = CPU_FILES + ("runtime.py", "native.py", "train.py", "evaluate.py", "PREFLIGHT_REVIEW.md", "README_RUN_BY_OWNER.md")
DEPENDENCIES = ("c3t/method.py", "c3t_finetune_seeds/train.py", "c3t_polarity_ablation/common.py",
    "c3t_polarity_ablation/runtime.py", "c3t_polarity_ablation/evaluate.py", "c3t_stagea1_top3/common.py",
    "c3t_strong_teacher_kd/guard.py", "c3t_fixed_tta/import_boundary.py")


def require(value, message):
    if not bool(value):
        raise RuntimeError("RANDOM_MATCHED_STOP: " + message)


def setup():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["output"] == "c3t_random_matched/runs/stagea0_ft0123"
        and p["stagea_seed"] == 0 and p["finetune_seeds"] == [0, 1, 2, 3] and p["new_arm"] == "RANDOM_MATCHED"
        and (p["epochs"], p["steps_per_epoch"], p["total_updates"], p["batch_size"], p["extra_weight"]) == (20, 75, 1500, 64, .1)
        and p["new_parameters"] == 0 and p["same_state_only"] and not p["gradient_magnitude_matched"]
        and p["W_auxiliary_detached"] and p["sample_std_ddof"] == 1 and p["duplicate_exclude_ids"] == ["3310"]
        and not p["TEST_access"] and not p["VAL_selection"]
        and (p["CPU_finite_difference_step"], p["CPU_finite_difference_atol"], p["CPU_finite_difference_rtol"]) == (1e-6, 1e-8, 1e-5)
        and (p["CPU_algebra_atol"], p["CPU_algebra_rtol"], p["native_gradient_atol"], p["native_gradient_rtol"]) == (1e-10, 1e-10, 1e-6, 1e-5),
        "fixed registered protocol changed")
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
    names = ["c3t_random_matched/" + n for n in CPU_FILES] + list(DEPENDENCIES)
    return {name: sha(ROOT / name) for name in names}


def verify_algebra(out):
    require(not (out / "FAIL_LOCK.json").exists(), "failure lock present; preserve and stop")
    value = read_json(out / "ALGEBRA_PASS.json")
    require(value["status"] == "PASS" and value["protocol"] == PROTOCOL and value["CPU_source_sha256"] == cpu_sources()
        and value["optimizer_updates"] == 0 and value["real_models_loaded"] == 0 and value["CUDA_VISIBLE_DEVICES"] == ""
        and not value["TRAIN_opened"] and not value["VAL_opened"] and not value["TEST_opened"], "new unchanged real CPU PASS required")
    return value


def fail(out, stage, error):
    name = "FAIL_" + stage + "_" + str(time.time_ns()) + ".json"
    json_new(out / name, dict(status="FAIL_STOP", error=repr(error), traceback=traceback.format_exc(), no_automatic_retry=True))
    if not (out / "FAIL_LOCK.json").exists():
        json_new(out / "FAIL_LOCK.json", dict(status="STOP", first_failure=name, preserve_records=True))


def local_seed(seed, epoch, step):
    require(seed in (0, 1, 2, 3) and 1 <= epoch <= 20 and 1 <= step <= 75, "invalid fixed RNG coordinates")
    message = f"c3t-random-matched-v1|{seed}|{epoch}|{step}".encode("ascii")
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "little") % (2**63)

"""Small preparation utilities. No torch, dataset, model, or network side effects."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL_PATH = PACKAGE / "protocol.json"
REVIEW = ROOT / "AWa2_PROTOCOL_REVIEW.md"
REFERENCE_SOURCES = (
    "models/sscbm.py", "clean_baseline/construction.py", "clean_baseline/sscbm.py",
    "clean_baseline/cub.py", "c3t_stagea1/stagea.py", "c3t_stagea1/common.py",
    "dino_sscbe/method.py", "dino_sscbe/protocol.json", "c3t/method.py",
    "c3t_finetune_seeds/train.py", "multi_competitor_c3t/objective.py",
    "c3t_polarity_ablation/runtime.py", "data/awa2_loader.py", "data/split_manifest.py",
)


class StopError(RuntimeError):
    """A failed scientific contract; never silently repair or continue training."""


def require(condition, message):
    if not condition:
        raise StopError(message)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def protocol():
    p = read_json(PROTOCOL_PATH)
    require(p["protocol"] == "awa2-closedset-contentgroup-l150-v1"
            and not p["formal_training_ready"] and not p["codex_gpu_execution_allowed"],
            "This delivery is preparation only, never a formal training gate")
    return p


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def csv_new(path, rows, fields):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def new_directory(path):
    path = Path(path)
    require(not path.exists(), f"Immutable output already exists; will not overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    return path


def budget(ntrain, p=None):
    p = protocol() if p is None else p
    a, f = p["stagea"], p["finetune"]
    astep, fstep = ntrain // a["batch_size"], (ntrain + f["batch_size"] - 1) // f["batch_size"]
    require(astep > 0, "Too few TRAIN images for StageA drop_last budget")
    return dict(Ntrain=ntrain, stagea_steps_per_epoch=astep,
                stagea_epochs=a["epochs"], stagea_updates=a["epochs"] * astep,
                stagea_dropped_images_per_epoch=ntrain % a["batch_size"],
                finetune_steps_per_epoch=fstep, finetune_epochs=f["epochs"],
                finetune_updates_per_model=f["epochs"] * fstep,
                finetune_last_batch=ntrain % f["batch_size"] or f["batch_size"],
                finetune_model_count=len(f["seeds"]) * len(f["arms"]),
                all_finetune_updates=f["epochs"] * fstep * len(f["seeds"]) * len(f["arms"]),
                measured_wall_seconds=None, measured_GPU_memory_bytes=None,
                formal_training_ready=False)


def source_snapshot():
    paths = [REVIEW, *sorted(PACKAGE.glob("*.py")), *sorted(PACKAGE.glob("*.json")),
             *sorted(PACKAGE.glob("*.md")), PACKAGE / "metrics_template.csv",
             *(ROOT / n for n in REFERENCE_SOURCES)]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths if path.is_file()}


def resource_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path

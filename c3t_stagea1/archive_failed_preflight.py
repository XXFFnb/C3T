"""Owner-only archival of the failed L/U technical check; no model/data imports."""
import sys
sys.dont_write_bytecode = True
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "c3t_stagea1"
RUNS = PACKAGE / "runs"
SOURCE = RUNS / "stagea1_ft0"
OLD_STAGEA_SHA = "5bf4d39002fd299212affc89b1d037e828a3d93336bda5123361a3012cf8446d"
STAGEA_KEY = "c3t_stagea1/stagea.py"
FAIL_TEXT = "technical TRAIN batch needs both L/U"
MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}
ROOT_FILES = {"RUN.json", "resolved_protocol.json", "concept_order.json",
              "STAGEA_INPUTS.json", "TRAIN_identity.json", "TRAIN_manifest.csv"}
ROOT_DIRS = {".cache", "source_snapshot"}
TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".md"}


def require(value, message):
    if not value:
        raise RuntimeError("ARCHIVE_STOPPED: " + message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def walk_files(root):
    """Do not follow links or open files; reject checkpoints and special files."""
    require(root.is_dir() and not root.is_symlink(), "missing directory or symlink: " + str(root))
    files, directories = [], []
    def unreadable(error):
        raise error
    for current, dirs, names in os.walk(root, followlinks=False, onerror=unreadable):
        for name in dirs:
            path = Path(current) / name
            require(not path.is_symlink(), "symlink directory: " + str(path))
            directories.append(path.relative_to(root).as_posix())
        for name in names:
            path = Path(current) / name
            require(not path.is_symlink() and stat.S_ISREG(path.stat().st_mode),
                    "symlink/special file: " + str(path))
            require(not MODEL_SUFFIXES.intersection(suffix.lower() for suffix in path.suffixes),
                    "possible model/checkpoint found; do not re-register: " + str(path))
            files.append(path)
    return sorted(files), sorted(directories)


def inspect():
    require(SOURCE.is_dir() and not SOURCE.is_symlink() and not RUNS.is_symlink(), "original run absent or linked")
    # Inspect all endpoints in this experiment's runs namespace, not just a final filename.
    walk_files(RUNS)
    for endpoint in RUNS.iterdir():
        if endpoint.is_dir():
            for name in ("stagea", "B", "D", "evaluation"):
                require(not (endpoint / name).exists(), "formal/partial training directory exists: " + str(endpoint / name))
    for path in SOURCE.iterdir():
        if path.is_dir():
            require(path.name in ROOT_DIRS, "unregistered directory: " + str(path))
        else:
            require(path.name in ROOT_FILES or path.name.startswith("FAIL_stagea_") and path.suffix == ".json",
                    "non-failed-preflight artifact exists: " + str(path))
    run = read_json(SOURCE / "RUN.json")
    require(run["protocol"] == "c3t-independent-stagea1-ft0-fixed-v1"
            and run["stagea_seed"] == 1 and run["finetune_seed"] == 0, "wrong registered experiment")
    mapping = run["source_sha256"]
    require(mapping[STAGEA_KEY] == OLD_STAGEA_SHA, "not the reviewed failing source version")
    failures = sorted(SOURCE.glob("FAIL_stagea_*.json"))
    require(bool(failures), "original FAIL record missing")
    require(any(FAIL_TEXT in read_json(path).get("error", "")
                and "technical_check" in read_json(path).get("traceback", "") for path in failures),
            "reviewed L/U technical failure not found")
    for name, expected in mapping.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and relative.suffix in TEXT_SUFFIXES and "test" not in name.lower(),
                "non-source/unsafe registry entry: " + name)
        snapshot = SOURCE / "source_snapshot" / relative
        require(sha(snapshot) == expected, "original source snapshot differs: " + name)
        if name != STAGEA_KEY:
            require(sha(ROOT / relative) == expected, "another registered source changed: " + name)
    require(sha(ROOT / STAGEA_KEY) != OLD_STAGEA_SHA, "batch fix has not been installed")
    files, dirs = walk_files(SOURCE)
    manifest = {path.relative_to(SOURCE).as_posix(): dict(bytes=path.stat().st_size, sha256=sha(path)) for path in files}
    return dict(original_RUN_sha256=sha(SOURCE / "RUN.json"), original_stagea_sha256=OLD_STAGEA_SHA,
                repaired_stagea_sha256=sha(ROOT / STAGEA_KEY), files=manifest, directories=dirs,
                no_model_or_checkpoint_files_in_experiment_runs=True,
                no_formal_or_partial_training_directories=True,
                original_FAIL_records=[p.name for p in failures])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true",
                        help="move the complete failed run to a separate evidence archive after checks")
    args = parser.parse_args()
    evidence = inspect()
    if not args.archive:
        print("SAFE_TO_ARCHIVE_NO_TRAINING_ARTIFACTS", SOURCE)
        print("No files moved. Use --archive only with all experiment processes stopped.")
        return 0
    parent = PACKAGE / "archives"
    require(not parent.is_symlink(), "archive parent is linked")
    parent.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    container = parent / ("stagea1_failed_lu_batch_" + stamp + "_" + uuid.uuid4().hex[:8])
    container.mkdir(exist_ok=False)
    print("ARCHIVE_CONTAINER", container, flush=True)
    target = container / "old_run"
    intent = dict(status="ARCHIVE_INTENT_ONLY", original_path=SOURCE.relative_to(ROOT).as_posix(),
                  target_path=target.relative_to(ROOT).as_posix(), evidence=evidence,
                  archive_tool_sha256=sha(Path(__file__).resolve()),
                  only_owner_executed=True, new_RUN_not_created=True)
    write_new(container / "ARCHIVE_INTENT.json", intent)
    # Recheck immediately before the same-filesystem rename; never merge/overwrite/delete.
    require(inspect() == evidence, "old records or sources changed before archive")
    require(not target.exists(), "archive target already exists")
    SOURCE.rename(target)
    files, dirs = walk_files(target)
    after = {path.relative_to(target).as_posix(): dict(bytes=path.stat().st_size, sha256=sha(path)) for path in files}
    require(after == evidence["files"] and dirs == evidence["directories"],
            "archive bytes/tree differ; preserve archive and stop, do not re-register")
    require(not SOURCE.exists(), "canonical run was recreated concurrently; stop")
    walk_files(RUNS)
    for endpoint in RUNS.iterdir():
        if endpoint.is_dir():
            for name in ("stagea", "B", "D", "evaluation"):
                require(not (endpoint / name).exists(), "training directory appeared during archive")
    write_new(container / "ARCHIVE_COMPLETE.json", dict(
        status="FAILED_CHECK_ARCHIVED_NO_TRAINING_ARTIFACTS", **{k: v for k, v in intent.items() if k != "status"},
        all_original_bytes_verified_after_move=True, original_RUN_and_FAIL_unchanged=True,
        repaired_source_requires_fresh_preflight=True))
    print("FAILED_CHECK_ARCHIVED_NO_TRAINING_ARTIFACTS", target)
    print("ARCHIVE_RECEIPT", container / "ARCHIVE_COMPLETE.json")
    print("CANONICAL_RUN_ABSENT_READY_FOR_FRESH_PREFLIGHT", SOURCE)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(str(error), file=sys.stderr)
        print("Archive failed; keep existing records and stop before new preflight.", file=sys.stderr)
        raise SystemExit(2)

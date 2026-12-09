"""Owner-only preservation of the interrupted AF_UNIX startup attempt; no model imports."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import uuid

from .archive_failed_preflight import (
    ROOT, PACKAGE, RUNS, SOURCE, require, sha, read_json, write_new, walk_files, TEXT_SUFFIXES)

REPAIR_FILES = {"c3t_stagea1/common.py", "c3t_stagea1/stagea.py"}
ROOT_FILES = {"RUN.json", "resolved_protocol.json", "concept_order.json", "STAGEA_INPUTS.json",
              "STAGEA_TECHNICAL_PASS.json", "IPC_TRANSPORT_PASS.json", "TRAIN_identity.json", "TRAIN_manifest.csv"}
ROOT_DIRS = {".cache", "source_snapshot", "stagea"}


def no_saved_training():
    walk_files(RUNS)  # Reject every model/partial-model file, including unexpected filenames.
    for endpoint in RUNS.iterdir():
        if not endpoint.is_dir():
            continue
        for name in ("B", "D", "evaluation"):
            require(not (endpoint / name).exists(), "later-stage artifact exists: " + str(endpoint / name))
        stagea = endpoint / "stagea"
        if stagea.exists():
            require(endpoint == SOURCE and stagea.is_dir() and not stagea.is_symlink(),
                    "another formal/partial StageA directory exists")
            entries = list(stagea.iterdir())
            require(all(p.name == "batch_receipts.csv" and p.is_file() and not p.is_symlink()
                        and p.stat().st_size == 0 for p in entries),
                    "StageA has persisted update records or other artifacts; stop for separate review")


def inspect():
    require(SOURCE.is_dir() and not SOURCE.is_symlink() and not RUNS.is_symlink(),
            "canonical interrupted run is absent or linked")
    no_saved_training()
    for path in SOURCE.iterdir():
        if path.is_dir():
            require(path.name in ROOT_DIRS, "unknown run directory: " + str(path))
        else:
            require(path.name in ROOT_FILES or path.name.startswith("FAIL_") and path.suffix == ".json",
                    "unknown/completed run artifact: " + str(path))
    registered = read_json(SOURCE / "RUN.json")
    require(registered["protocol"] == "c3t-independent-stagea1-ft0-fixed-v1"
            and registered["stagea_seed"] == 1 and registered["finetune_seed"] == 0,
            "not the intended StageA1/FT0 run")
    differences = {}
    for name, expected in registered["source_sha256"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and relative.suffix in TEXT_SUFFIXES and "test" not in name.lower(),
                "unsafe/non-source registry entry: " + name)
        require(sha(SOURCE / "source_snapshot" / relative) == expected, "old snapshot/registry mismatch: " + name)
        current = sha(ROOT / relative)
        if current != expected:
            require(name in REPAIR_FILES, "unrelated registered file changed: " + name)
            differences[name] = dict(registered=expected, current=current)
    require("c3t_stagea1/common.py" in differences, "short-path repair has not been installed")
    previous_pass = SOURCE / "STAGEA_TECHNICAL_PASS.json"
    history = read_json(previous_pass) if previous_pass.is_file() else None
    files, dirs = walk_files(SOURCE)
    manifest = {p.relative_to(SOURCE).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in files}
    return dict(original_RUN_sha256=sha(SOURCE / "RUN.json"), files=manifest, directories=dirs,
        source_differences= differences, previous_technical_pass_preserved_not_reused=True,
        previous_PASS_RUN_binding_matches=None if history is None else
            history.get("RUN_sha256") == sha(SOURCE / "RUN.json"),
        no_checkpoint_or_persisted_training_receipts=True,
        prior_actual_optimizer_steps="NOT_INFERRED_FROM_THREAD_ERROR_OR_EMPTY_RECEIPT",
        reason="owner-reported AF_UNIX path too long; cold restart with new source certification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    evidence = inspect()
    if not args.archive:
        print("IPC_ATTEMPT_ARCHIVE_READY_STOP_ALL_RUN_PROCESSES_FIRST", SOURCE)
        return 0
    parent = PACKAGE / "archives"
    require(not parent.is_symlink(), "archive parent is linked")
    parent.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    container = parent / ("stagea1_failed_ipc_" + stamp + "_" + uuid.uuid4().hex[:8])
    container.mkdir(exist_ok=False)
    target = container / "old_run"
    print("ARCHIVE_CONTAINER", container, flush=True)
    intent = dict(status="ARCHIVE_INTENT_ONLY", original_path=str(SOURCE.relative_to(ROOT)),
        target_path=str(target.relative_to(ROOT)), evidence=evidence, archive_tool_sha256=sha(Path(__file__)),
        original_records_not_rewritten=True, new_RUN_not_created=True)
    write_new(container / "ARCHIVE_INTENT.json", intent)
    require(inspect() == evidence and not target.exists(), "old run changed before archive")
    SOURCE.rename(target)
    files, dirs = walk_files(target)
    after = {p.relative_to(target).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in files}
    require(after == evidence["files"] and dirs == evidence["directories"], "archive differs; preserve and stop")
    require(not SOURCE.exists(), "canonical run was recreated concurrently")
    no_saved_training()
    write_new(container / "ARCHIVE_COMPLETE.json", dict(
        **{k: v for k, v in intent.items() if k != "status"},
        status="IPC_STARTUP_ATTEMPT_ARCHIVED", all_original_bytes_verified_after_move=True))
    print("IPC_STARTUP_ATTEMPT_ARCHIVED", target)
    print("ARCHIVE_RECEIPT", container / "ARCHIVE_COMPLETE.json")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(str(error), file=sys.stderr)
        print("Stop before new registration; keep every old record.", file=sys.stderr)
        raise SystemExit(2)

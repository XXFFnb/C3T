"""Create a small preparation archive; never label it an experiment-results ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .common import (PACKAGE, ROOT, REVIEW, StopError, canonical, protocol, read_json,
                     require, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--cpu-report", type=Path)
    parser.add_argument("--metadata-report", type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), f"ZIP output already exists: {args.out}")
    entries = {"AWa2_PROTOCOL_REVIEW.md": REVIEW.read_bytes()}
    for path in sorted(PACKAGE.iterdir()):
        if path.is_file() and (path.suffix in (".py", ".md") or path.name in ("protocol.json", "metrics_template.csv")):
            entries["awa2_c3t_generalization/" + path.name] = path.read_bytes()
    if args.metadata_report:
        report = read_json(args.metadata_report)
        require(report["status"] == "METADATA_ONLY_NOT_DUPLICATE_OR_NATIVE_PASS"
                and report["listed_images"] == 37322 and report["local_reviewed_identity_verified"]
                and not report["image_hashes_verified"] and not report["formal_training_ready"], "Wrong metadata-only report")
        require(report["official_metadata_sha256"] == protocol()["dataset"]["reviewed_local_metadata_sha256"],
                "Metadata report source identity mismatch")
        entries["evidence/METADATA_ONLY.json"] = args.metadata_report.read_bytes()
    if args.cpu_report:
        report = read_json(args.cpu_report)
        require(report["status"] == "PASS_CPU_SYNTHETIC_ONLY" and not report["formal_training_ready"], "Not a CPU-only preparation report")
        for name, expected in report["source_sha256"].items():
            path = (ROOT / name).resolve()
            require(path.is_relative_to(ROOT) and sha(path) == expected, f"CPU report source changed: {name}")
        entries["evidence/CPU_REPORT.json"] = args.cpu_report.read_bytes()
    if args.prepared:
        root = args.prepared.resolve()
        require(not (root / "FAILED.json").exists(), "Failed preparation output")
        seal = read_json(root / "MANIFEST_COMPLETE.json")
        require(seal["status"] == "PASS_DATA_PREPARATION_ONLY" and not seal["fixture_only"]
                and not seal["formal_training_ready"], "Only real data-preparation seals allowed")
        require(seal["protocol_sha256"] == sha(PACKAGE / "protocol.json"), "Prepared protocol changed")
        for name, expected in seal["artifacts_sha256"].items():
            path = (root / name).resolve()
            require(path.parent == root and path.suffix in (".csv", ".json") and sha(path) == expected,
                    "Changed/non-whitelisted preparation artifact: " + name)
            entries["prepared/" + name] = path.read_bytes()
        sources = read_json(root / "SOURCE_SNAPSHOT.json")
        for name, expected in sources.items():
            path = (ROOT / name).resolve()
            require(path.is_relative_to(ROOT) and sha(path) == expected, "Prepared source identity changed: " + name)
        entries["prepared/MANIFEST_COMPLETE.json"] = (root / "MANIFEST_COMPLETE.json").read_bytes()
    audit = dict(status="PREPARATION_ONLY_NOT_EXPERIMENT_RESULTS", protocol=protocol()["protocol"],
                 files_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in entries.items()},
                 GPU_executed=False, actual_experiment_metrics_included=False,
                 formal_training_ready=False, TEST_predictions_included=False)
    entries["DELIVERY_AUDIT.json"] = json.dumps(audit, indent=2, sort_keys=True).encode() + b"\n"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as stream:
        with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, raw in sorted(entries.items()):
                archive.writestr(name, raw)
    with zipfile.ZipFile(args.out) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(entries), "ZIP integrity failure")
        for name, raw in entries.items():
            require(archive.read(name) == raw, "ZIP readback mismatch")
    print("AWA2_PREPARATION_ZIP_ONLY", args.out, "sha256=" + sha(args.out), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (StopError, OSError, ValueError) as error:
        raise SystemExit(f"AWA2_PACKAGE_STOP: {error}")

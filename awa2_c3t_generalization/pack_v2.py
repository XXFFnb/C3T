"""Package approved v2 preparation/evidence; no model files or performance results."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .common import PACKAGE, ROOT, StopError, read_json, require, sha
from .prepare_v2 import (DIAGNOSTIC, PLAN_FILES, PRESERVED_FAILURE, PROPOSAL, V2_PATH,
                         approved_protocol, check_plan, fixed_evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=PACKAGE / "prepared" / "closedset_v2")
    parser.add_argument("--cpu-report", type=Path)
    parser.add_argument("--stagea-cpu-report", type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Immutable ZIP already exists: " + str(args.out))
    p = approved_protocol()
    fixed_evidence(p)
    prepared = args.prepared.resolve()
    check_plan(prepared, p)
    entries = {}

    def add(path, name=None):
        path = Path(path)
        entries[name or path.relative_to(ROOT).as_posix()] = path.read_bytes()

    for name in ("AWa2_PROTOCOL_REVIEW.md", "AWa2_PROTOCOL_REVIEW_V2.md"):
        add(ROOT / name)
    for path in sorted(PACKAGE.iterdir()):
        if path.is_file() and (path.suffix in (".py", ".md", ".json") or path.name == "metrics_template.csv"):
            add(path)
    add(PRESERVED_FAILURE)
    for directory, seal_name in ((DIAGNOSTIC, "DIAGNOSTIC_SEAL.json"), (PROPOSAL, "PROPOSAL_SEAL.json")):
        add(directory / seal_name)
        for name in read_json(directory / seal_name)["artifacts_sha256"]:
            add(directory / name)
    for name in (*PLAN_FILES, "PLAN_SEAL.json"):
        add(prepared / name, "awa2_c3t_generalization/prepared/closedset_v2/" + name)
    receipt = prepared / "MANIFEST_COMPLETE.json"
    if receipt.exists():
        value = read_json(receipt)
        require(value["status"] == "PASS_V2_REAL_DATA_HASH_REVERIFIED"
                and value["protocol_sha256"] == sha(V2_PATH)
                and value["plan_seal_sha256"] == sha(prepared / "PLAN_SEAL.json"), "Wrong v2 data receipt")
        add(receipt, "awa2_c3t_generalization/prepared/closedset_v2/MANIFEST_COMPLETE.json")
    if args.cpu_report:
        report = read_json(args.cpu_report)
        require(report["status"] == "PASS_V2_CPU_MATH_AND_MANIFEST_CONTRACT_ONLY"
                and report["protocol_sha256"] == sha(V2_PATH) and not report["formal_training_ready"], "Wrong v2 CPU report")
        for name, expected in report["source_sha256"].items():
            path = (ROOT / name).resolve()
            require(path.is_relative_to(ROOT) and sha(path) == expected, "CPU report source changed: " + name)
        add(args.cpu_report, "awa2_c3t_generalization/checks/V2_CPU_REPORT.json")
    if args.stagea_cpu_report:
        from .stagea_runtime import CPU_REPORT as canonical_stagea_report, source_pins
        report = read_json(args.stagea_cpu_report)
        require(report["status"] == "PASS_CPU_STAGEA_SYNTHETIC_ONLY"
                and report["source_sha256"] == source_pins() and not report["GPU_used"]
                and report["optimizer_updates"] == 0, "Wrong/stale StageA CPU report")
        add(args.stagea_cpu_report, canonical_stagea_report.relative_to(ROOT).as_posix())
    audit = dict(status="V2_PREPARATION_EVIDENCE_NOT_EXPERIMENT_RESULTS", protocol=p["protocol"],
                 protocol_sha256=sha(V2_PATH), raw_image_verification_receipt_included=receipt.exists(),
                 cached_manifest_is_not_raw_reverification=True, excluded_images=84, eligible_images=37238,
                 original_v1_failure_preserved=True, raw_images_or_checkpoints_included=False,
                 performance_results_included=False, GPU_executed=False, formal_training_ready=False,
                 StageA_CPU_report_included=args.stagea_cpu_report is not None,
                 files_sha256={name: hashlib.sha256(value).hexdigest() for name, value in entries.items()})
    entries["DELIVERY_AUDIT.json"] = json.dumps(audit, indent=2, sort_keys=True).encode() + b"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, value in sorted(entries.items()):
                archive.writestr(name, value)
    with zipfile.ZipFile(args.out) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(entries), "ZIP integrity error")
        require(all(archive.read(name) == value for name, value in entries.items()), "ZIP contents changed")
    print("AWA2_V2_PREPARATION_ZIP", args.out, "sha256=" + sha(args.out),
          "raw_reverification_receipt=" + str(receipt.exists()), "formal_training_ready=False", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (StopError, OSError, ValueError) as error:
        raise SystemExit(f"AWA2_V2_PACKAGE_STOP: {error}")

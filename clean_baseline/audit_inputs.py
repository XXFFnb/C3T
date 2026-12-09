"""Read-only data/source audit. No model, trainer, image decoding or test data."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import platform
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clean_baseline/evidence"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory():
    # Stat-only for large legacy trees; full byte hashes below for key evidence.
    paths = []
    for directory in ("checkpoints", "diagnostic_results", "run_logs", "paper_tables",
                      "experiment_records", "final_evaluation_results"):
        paths.extend((ROOT / directory).rglob("*"))
    paths.extend(ROOT.glob("*.md"))
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(paths) if p.is_file() and not p.name.startswith("SSCBM_CLEAN_")}


def snapshot():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [ROOT / "models/sscbm.py", ROOT / "models/cbm.py", ROOT / "models/construction.py",
             ROOT / "data/cub_loader.py", ROOT / "train/training.py", ROOT / "train/utils.py",
             ROOT / "configs/CUB-200-2011.yaml", ROOT / "main.py", ROOT / "utils.py",
             ROOT / "cem/cem/metrics/accs.py"]
    files.extend(ROOT.glob("DCGFS_*.md"))
    files.extend(ROOT.glob("PHASE*.md"))
    files.extend(ROOT.glob("phase_rc*.py"))
    files.extend(ROOT.glob("rc*_protocol.json"))
    files.extend((ROOT / "clean_baseline/reference").rglob("*"))
    files.extend((ROOT / "checkpoints/phase1_protocol_fixed").glob("*"))
    for seed in range(5):
        files.extend((ROOT / f"checkpoints/CUB-200-2011_seed{seed}").glob("*"))
    for directory in (ROOT / "diagnostic_results").glob("rc*"):
        files.extend(directory.rglob("*.pt"))
        files.extend(directory.rglob("*.json"))
    # Metadata/GT inspection is strictly restricted to train + validation.
    files.extend((ROOT / "data/CUB_200_2011/class_attr_data_10" / name)
                 for name in ("train.pkl", "val.pkl"))
    records = {}
    for split in ("train", "val"):
        with (ROOT / f"data/CUB_200_2011/class_attr_data_10/{split}.pkl").open("rb") as f:
            records[split] = pickle.load(f)
    classes = Counter(row["class_label"] for row in records["train"])
    import math
    quota = math.ceil(0.1 * len(records["train"]) / 200)
    chosen, count = [], Counter()
    for i, row in enumerate(records["train"]):
        label = row["class_label"]
        if count[label] < quota:
            chosen.append(i)
            count[label] += 1
    vectors = {}
    for split, rows in records.items():
        per_class = defaultdict(set)
        for row in rows:
            per_class[row["class_label"]].add(tuple(row["attribute_label"]))
            rel = row["img_path"].split("/images/")[-1]
            files.append(ROOT / "data/CUB_200_2011/images" / rel)
        vectors[split] = {str(k): len(v) for k, v in sorted(per_class.items())}
    archived = {}
    for seed in range(5):
        path = ROOT / f"checkpoints/CUB-200-2011_seed{seed}/codes.zip"
        with zipfile.ZipFile(path) as archive:
            archived[str(seed)] = {}
            for source in ("models/sscbm.py", "data/cub_loader.py"):
                candidates = [info for info in archive.infolist() if info.filename.endswith(source)]
                archived[str(seed)][source] = [
                    dict(member=info.filename, header_offset=info.header_offset,
                         sha256=hashlib.sha256(archive.read(info)).hexdigest(),
                         equals_current=archive.read(info) == (ROOT / source).read_bytes())
                    for info in candidates]
    positive_all = [sum(row["attribute_label"][j] for row in records["train"])
                    for j in range(112)]
    positive_l = [sum(records["train"][i]["attribute_label"][j] for i in chosen)
                  for j in range(112)]
    weights_all = [len(records["train"]) / n - 1 for n in positive_all]
    weights_l = [len(chosen) / n - 1 for n in positive_l]
    manifest = dict(
        scope="read-only train/validation metadata and byte hashes; no test.pkl read",
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=platform.python_version(), immutable_stat_inventory=inventory(),
        sha256={str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(files)) if p.is_file()},
        dataset=dict(train_count=len(records["train"]), val_count=len(records["val"]),
                     train_class_count=len(classes), train_class_size_range=[min(classes.values()), max(classes.values())],
                     n_concepts=len(records["train"][0]["attribute_label"]), quota=quota,
                     labeled_count=len(chosen), unlabeled_count=len(records["train"])-len(chosen),
                     labeled_ratio_actual=len(chosen)/len(records["train"]),
                     local_global_mismatch_count=sum(i != g for i, g in enumerate(chosen)),
                     chosen_global_indices=chosen, unique_vectors_per_class=vectors,
                     weights_all=weights_all, weights_labeled_only=weights_l),
        archived_source_comparison=archived,
        upstream_commit="unresolved; inherited branch snapshots bound by byte hashes, not an asserted commit",
    )
    (OUT / "input_provenance.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"hashed_files":len(manifest["sha256"]),
                      "immutable_inventory":len(manifest["immutable_stat_inventory"]),
                      "dataset":{k:v for k,v in manifest["dataset"].items()
                                 if k not in ("chosen_global_indices", "unique_vectors_per_class", "weights_all", "weights_labeled_only")},
                      "archives":archived}, ensure_ascii=False))


def verify():
    manifest = json.loads((OUT / "input_provenance.json").read_text())
    current = inventory()
    assert current == manifest["immutable_stat_inventory"], "Legacy artifact size/mtime inventory changed"
    mismatches = [name for name, expected in manifest["sha256"].items() if sha256(ROOT/name) != expected]
    assert not mismatches, mismatches
    result = dict(status="PASS", byte_hashes_verified=len(manifest["sha256"]),
                  immutable_stat_entries_verified=len(current), test_data_read=False)
    (OUT / "immutability_verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


def details():
    records, per_class = {}, {}
    for split in ("train", "val"):
        with (ROOT/f"data/CUB_200_2011/class_attr_data_10/{split}.pkl").open("rb") as f:
            records[split] = pickle.load(f)
        vectors = defaultdict(set)
        for row in records[split]:
            vectors[row["class_label"]].add(tuple(row["attribute_label"]))
        per_class[split] = vectors
    manifest = json.loads((OUT/"input_provenance.json").read_text())
    old = manifest["dataset"]["weights_all"]
    new = manifest["dataset"]["weights_labeled_only"]
    counts = Counter(row["class_label"] for row in records["val"])
    result = dict(schema_keys=sorted(records["train"][0]),
                  all_concepts_binary=all(set(row["attribute_label"]) <= {0, 1}
                                         for rows in records.values() for row in rows),
                  train_val_class_vector_match_count=sum(per_class["train"][k] == per_class["val"][k]
                                                         for k in per_class["train"]),
                  class_count=len(per_class["train"]),
                  concept_weight_changed_count=sum(abs(a-b) > 1e-12 for a, b in zip(old, new)),
                  maximum_absolute_concept_weight_change=max(abs(a-b) for a, b in zip(old, new)),
                  labeled_weight_range=[min(new), max(new)],
                  validation_class_size_range=[min(counts.values()), max(counts.values())])
    (OUT/"data_audit_details.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("snapshot", "verify", "details"))
    args = parser.parse_args()
    {"snapshot": snapshot, "verify": verify, "details": details}[args.action]()

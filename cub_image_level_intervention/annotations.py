"""Verified native-slot mapping and byte-range access to original VAL-only MTurk responses."""
import hashlib
import mmap
import os
import re
from pathlib import Path

import numpy as np
from image_specific_concept_pilot.annotations import concept_mapping
from .common import DATA, ORIGIN, PACKAGE, ROOT, SENSITIVITY, TOP3, read_json, read_rows, require, sha

SOURCE = DATA / "attributes/image_attribute_labels.txt"
INDEX = PACKAGE / "val1196_annotation_ranges.csv"
INDEX_SHA = "47b68eb15135891b2ecced5f8aaca51fd267fea0ac8418e164389bab8680e145"
MASK_SHA = "daaab316a8eddcbf87103933017e06a7bb34527a49efda388481c6a9d90399a1"
ORDER_SHA = "cc958839cf3e9c74d83a0995f755786b59dd1499beb05aab0eadb1ee1fd4dd82"
SOURCE_SIZE = 73132180
SOURCE_RECEIPT = ROOT / "image_specific_concept_pilot/runs/seed0_retry1/evaluation/evaluation_audit.json"
RECEIPT_SHA = "44ff3237ed490bfaa6089b6eac812e4ccfb3481f6833f9c4dca7089dd883421e"
ID_PREFIX = re.compile(rb"(?m)^([0-9]+)[ \t]")
PINS = {
    DATA / "README": "561ab3afb035368f4fc369b249740326a476085933854e55ba1e6e5e98fecd15",
    DATA / "attributes.txt": "d5b158c197a8548071114150b2384c55cbd8881b32e57816c6ccc1437e946a1a",
    DATA / "attributes/certainties.txt": "219c52fbf28945796b0dda505765754c5f7116e883f911366ee11fb0e7714984",
    DATA / "images.txt": "e1cfc5ed1f4bd1b838040784b6f75c44f7a25d9b31707a3adab49ec694618c1f",
    DATA / "train_test_split.txt": "8bbbfcc09b4d3c9c6e3e40c9874bd863eb6658f4f456e472df1b33d3403d2600",
    TOP3 / "evaluation/image_manifest.csv": "ab411ba7b902dca3e339cad6a7e751ba7905dde48ffea04226091dae38152f45",
}


def metadata():
    for path, expected in PINS.items():
        require(sha(path) == expected, "source metadata changed: " + str(path))
    mask_path = SENSITIVITY / "VAL1196_mask.csv"
    require(sha(mask_path) == MASK_SHA == read_json(SENSITIVITY / "RUN_COMPLETE.json")["artifact_sha256"][mask_path.name],
            "VAL1196 mask receipt")
    official = read_rows(TOP3 / "evaluation/image_manifest.csv")
    mask = read_rows(mask_path)
    require(len(official) == len(mask) == 1198, "VAL1198 inventory")
    for i, (m, v) in enumerate(zip(mask, official)):
        require(i == int(m["val_order"]) == int(v["index"]) and m["image_id"] == v["image_id"]
                and m["class_id"] == v["class_id"] and m["include_VAL1196"] in ("True","False"), "VAL order")
    require({v["image_id"] for v in mask if v["include_VAL1196"] == "False"} == {"3310","10474"}, "exclusions")
    keep = np.array([v["include_VAL1196"] == "True" for v in mask])
    active = [r for r,k in zip(official, keep) if k]
    allowed = {int(v["image_id"]) for v in active}
    require(len(active) == len(allowed) == 1196, "VAL1196 distinct image IDs")
    # These two registries contain only image identities/paths and official split membership.
    paths = dict(line.rstrip().split(maxsplit=1) for line in (DATA / "images.txt").read_text().splitlines())
    splits = dict(line.split() for line in (DATA / "train_test_split.txt").read_text().splitlines())
    require(all(splits[r["image_id"]] == "1" and paths[r["image_id"]] == r["physical_key"] for r in active),
            "VAL IDs must match the official non-test split and relative paths")
    source_order = ORIGIN / "concept_order.json"
    require(sha(source_order) == ORDER_SHA == read_json(ORIGIN/"TRAIN_ONLY_PREFLIGHT.json")["concept_order_sha256"],
            "missing or changed checkpoint-era concept mapping")
    order = read_json(source_order)
    require(order["runtime_column_reordering"] is False and sha(ROOT/"data/cub_loader.py") == order["source_sha256"],
            "native concept order/loader changed")
    mapping = concept_mapping()  # checks all 312 official names against the literal training-loader list
    frozen = [(x["native_slot"], x["raw_attribute_index_zero_based"]+1, x["raw_attribute_id_one_based"], x["name"])
              for x in order["slots"]]
    require(frozen == [(i,x["raw_attribute_id"],x["raw_attribute_id"],x["name"]) for i,x in enumerate(mapping)],
            "model112 vs official312 mapping")
    cert = dict(line.split(maxsplit=1) for line in (DATA/"attributes/certainties.txt").read_text().splitlines())
    require(cert == {"1":"not visible","2":"guessing","3":"probably","4":"definitely"}, "certainty codebook")
    doc = (DATA/"README").read_text()
    require("MTurk image attribute labels" in doc and "<image_id> <attribute_id> <is_present> <certainty_id> <time>" in doc
            and "<is_present> is 0 or 1" in doc, "unverified original annotation schema")
    require(sha(SOURCE_RECEIPT) == RECEIPT_SHA, "original-annotation provenance receipt changed")
    archived = read_json(SOURCE_RECEIPT)["image_annotation_audit"]
    require(archived["source"] == SOURCE.relative_to(ROOT).as_posix()
            and archived["source_bytes"] == SOURCE.stat().st_size == SOURCE_SIZE
            and allowed.issubset(map(int, archived["authorized_image_ids"])), "raw source or VAL provenance")
    return official, keep, mapping


def index_authorized_ranges(path, allowed):
    """Index preparation only. Inspect line-leading image IDs, never a non-VAL response field."""
    spans = {}
    with Path(path).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mem:
        previous = None
        start = 0
        for match in ID_PREFIX.finditer(mem):
            image_id = int(match[1])
            if image_id != previous:
                if previous in allowed:
                    require(previous not in spans, "noncontiguous authorized image block")
                    spans[previous] = (start, match.start())
                previous, start = image_id, match.start()
        if previous in allowed:
            require(previous not in spans, "noncontiguous final image")
            spans[previous] = (start,len(mem))
        require(set(spans) == allowed, "missing authorized image range")
        return [{"image_id": i, "offset": lo, "length": hi-lo,
                 "sha256": hashlib.sha256(os.pread(f.fileno(), hi-lo, lo)).hexdigest()}
                for i, (lo,hi) in sorted(spans.items())]


def parse_responses(block, image_id, slots):
    # Only authorized bytes reach this parser. Multiple workers can contribute one image-slot.
    votes = np.zeros((len(slots),2), dtype=bool)
    for record in block.splitlines():
        fields = record.split()
        require(len(fields) == 5 and int(fields[0]) == image_id, "image boundary or MTurk schema mismatch")
        raw_id = int(fields[1])
        require(1 <= raw_id <= 312, "invalid raw attribute ID")
        if raw_id in slots:
            presence, certainty = map(int,fields[2:4])
            duration = float(fields[4])
            require(certainty in (1,2,3,4) and presence in (0,1) and np.isfinite(duration) and duration >= 0,
                    "illegal raw response")
            if certainty == 4:
                votes[slots[raw_id],presence] = True
    conflict = votes.all(1)
    valid = votes.any(1) & ~conflict
    truth = np.full(len(slots), -1, dtype=np.int8)
    truth[valid] = votes[valid,1]
    return truth, valid, int(conflict.sum())


def verified_ranges(active_ids):
    require(sha(INDEX) == INDEX_SHA, "VAL-only range index checksum mismatch")
    ranges = read_rows(INDEX)
    by_id = {int(r["image_id"]): r for r in ranges}
    ids = [int(i) for i in active_ids]
    require(len(by_id) == len(ranges) == len(set(ids)) == len(ids) == 1196 and set(ids) == set(by_id),
            "annotation reader accepts only the exact sealed VAL1196 IDs")
    return by_id


def read_annotated_image(stream, ranges, image_id, slots):
    require(image_id in ranges, "image outside authorized validation ranges")
    r = ranges[image_id]
    block = os.pread(stream.fileno(), int(r["length"]), int(r["offset"]))
    require(hashlib.sha256(block).hexdigest() == r["sha256"], f"authorized VAL block changed for {image_id}")
    return parse_responses(block, image_id, slots)


def load_annotations(active_ids, mapping):
    ids = [int(i) for i in active_ids]
    by_id = verified_ranges(ids)
    slots = {m["raw_attribute_id"]:m["model_slot"] for m in mapping}
    truth = np.empty((len(ids),112),np.int8)
    valid = np.empty_like(truth,dtype=bool)
    conflicts = 0
    with SOURCE.open("rb", buffering=0) as f:
        for row,i in enumerate(ids):
            truth[row],valid[row],count = read_annotated_image(f, by_id, i, slots)
            conflicts += count
    access = {"authorized_image_blocks":len(by_id), "decoded_image_blocks":len(ids),
              "source_bytes_read":sum(int(r["length"]) for r in by_id.values()),
              "image_order_sha256":hashlib.sha256("\n".join(map(str,ids)).encode("ascii")).hexdigest()}
    return truth, valid, conflicts, access

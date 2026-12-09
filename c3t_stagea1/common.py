"""Isolated owner-run orchestration; no executable model/data work on import."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
from unittest.mock import patch

from rced.method import sha, read_json, json_new, csv_new, npz_new

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-independent-stagea1-ft0-fixed-v1"
STAGEA_PROTOCOL = "clean-sscbm-stagea-seed1-v1"
OWN_FILES = ("__init__.py", "common.py", "stagea.py", "finetune.py", "evaluate.py", "protocol.json")


def require(value, message):
    if not bool(value):
        raise RuntimeError("INDEPENDENT_STAGEA1 STOP: " + message)


def stable_json(path, value):
    path = Path(path)
    if path.exists():
        require(read_json(path) == value, "registered record changed: " + str(path))
    else:
        json_new(path, value)


def stable_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            actual = list(csv.DictReader(stream))
        expected = [{k: str(v) for k, v in row.items()} for row in rows]
        require(actual == expected, "registered CSV changed: " + str(path))
    else:
        csv_new(path, rows)


def prepare_short_ipc_tmp(out):
    """Short AF_UNIX pathname; actual temporary files remain in this run's cache."""
    import stat
    import tempfile
    from multiprocessing.util import get_temp_dir
    physical = out / ".cache" / "tmp"
    physical.mkdir(parents=True, exist_ok=True)
    require(physical.resolve().is_relative_to(out), "temporary cache escapes this run")
    key = hashlib.sha256(str(out).encode("utf-8")).hexdigest()[:12]
    private = Path("/tmp") / ("c3t1-" + str(os.getuid()) + "-" + key)
    require(not private.is_symlink(), "short IPC directory must not be a symlink")
    private.mkdir(mode=0o700, exist_ok=True)
    info = private.stat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and (stat.S_IMODE(info.st_mode) & 0o077) == 0, "short IPC directory must be private and owner-controlled")
    alias = private / "t"
    if alias.is_symlink():
        require(os.readlink(alias) == str(physical), "short IPC alias points to another run")
    else:
        require(not alias.exists(), "short IPC alias is occupied")
        alias.symlink_to(physical, target_is_directory=True)
    # Do not resolve this pathname: the short spelling is what socket.bind needs.
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(alias)
    tempfile.tempdir = str(alias)
    cached = get_temp_dir()
    require(str(cached).startswith(str(alias) + os.sep)
            and len(os.fsencode(str(Path(cached) / "listener-xxxxxxxx"))) <= 96,
            "multiprocessing cached an unsuitable socket path; use a fresh owner process")
    require(Path(cached).resolve().is_relative_to(physical.resolve()), "IPC cache escaped this run")
    print("SHORT_IPC_TMPDIR", alias, "physical", physical, flush=True)
    return alias


def settings():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["stagea_seed"] == 1 and p["finetune_seed"] == 0
            and p["arms"] == ["B", "D"] and not p["TEST_access"] and not p["VAL_selection"],
            "only independently trained StageA1 with paired FT0 B/D is registered")
    a, f = p["stagea"], p["finetune"]
    require((a["epochs"], a["steps_per_epoch"], a["total_updates"], a["batch_size"], a["num_workers"])
            == (100, 74, 7400, 64, 4) and a["drop_last"]
            and (a["lr"], a["momentum"], a["weight_decay"]) == (.01, .9, 5e-6),
            "StageA budget/optimizer changed")
    require((f["epochs"], f["steps_per_epoch"], f["total_updates"], f["batch_size"], f["num_workers"])
            == (20, 75, 1500, 64, 0) and not f["drop_last"]
            and (f["native_lr"], f["head_lr"], f["adapter_lr"], f["teacher_weight"],
                 f["concept_weight"], f["extra_C3T_weight"]) == (1e-5, 1e-4, 1e-4, .05, .1, .1),
            "original B/C3T budget changed")
    c = read_json(ROOT / "dino_sscbe/protocol.json")
    base = read_json(ROOT / "concept_consistent_reweight/reference/F0_protocol.json")
    require(all(c.get(k) == v for k, v in base.items() if k not in {"protocol", "arms"}),
            "authenticated original F0 contract changed")
    for key in ("epochs", "batch_size", "steps_per_epoch", "total_updates", "num_workers",
                "drop_last", "native_lr", "head_lr", "adapter_lr", "teacher_weight",
                "teacher_temperature", "concept_weight", "betas", "eps", "weight_decay"):
        require(f[key] == c[key], "B/C3T protocol mismatch: " + key)
    out = (ROOT / p["output"]).resolve()
    require(out == PACKAGE / "runs/stagea1_ft0", "output path changed")
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    prepare_short_ipc_tmp(out)
    sys.path.insert(0, str(ROOT / "cem"))
    return p, c, out


class Guard:
    """Explicit TRAIN/metadata reads; VAL becomes legal only after both endpoints."""
    def __init__(self, p, c, out):
        self.out, self.phase, self.events = out, "TRAIN_ONLY", []
        self.images = set()
        self.image_root = (ROOT / c["images"]).resolve()
        pins = p["pins"]
        names = [c["train"], c["image_reference"], pins["stagea0_provenance"], pins["permission"],
                 "dino_sscbe/protocol.json", "c3t/protocol.json",
                 "concept_consistent_reweight/reference/F0_protocol.json"]
        origin = pins["dino_source"]
        names += [origin + "/" + n for n in ("TRAIN_manifest.csv", "TRAIN_DINO_views.npz",
                  "TRAIN_DINO_cache_audit.json", "TRAIN_schedule.npz", "TRAIN_schedule_audit.json",
                  "B/training_audit.json", "B/batch_receipts.csv")]
        names += [pins["knn_source"] + "/" + n for n in ("knn_sources.json", "knn_provenance.npz")]
        names += ["rced/runs/seed0/teacher/assets/official_identity.json"]
        self.allowed = {(ROOT / n).resolve() for n in names}
        self.final = {(ROOT / c["val"]).resolve()}
        self.final.update((ROOT / origin / "evaluation" / n).resolve() for n in
                          ("VAL_DINO_features.npz", "VAL_DINO_cache_audit.json"))
        sys.addaudithook(self.audit)

    def deny(self, path):
        self.events.append(str(path))
        raise PermissionError("StageA1 unregistered read/write: " + str(path))

    def audit(self, event, args):
        if event == "socket.connect":
            # DataLoader tensor IPC may use an AF_UNIX socket in this run's TMPDIR.
            address = args[1] if len(args) > 1 else None
            if isinstance(address, str) and address.startswith("/") and Path(address).resolve().is_relative_to(self.out):
                return
            self.deny("network/" + repr(address))
        if event == "socket.getaddrinfo":
            self.deny("network/name_resolution")
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = isinstance(mode, str) and any(x in mode for x in "wax+")
        writing = writing or isinstance(flags, int) and bool(flags & (
            os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            if path != Path(os.devnull) and not path.is_relative_to(self.out):
                self.deny(path)
            return
        if path.is_relative_to(self.out):
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images:
                self.deny(path)
            return
        if path in self.allowed:
            return
        if path in self.final:
            if self.phase != "EVALUATION_ONLY":
                self.deny(path)
            return
        if path.is_relative_to(ROOT):
            rel = path.relative_to(ROOT)
            if path.suffix.lower() in {".py", ".pyc", ".so", ".yaml", ".yml"}:
                return
            if path.is_relative_to(ROOT / ".venv"):
                return
            if ("runs" in rel.parts or "data" in rel.parts or "test" in str(rel).lower()
                    or path.suffix.lower() in {".pt", ".pth", ".pkl", ".npy", ".npz", ".joblib"}):
                self.deny(path)

    def clean(self):
        require(not self.events, "prohibited access was attempted")


def initialize(p, c, out, guard):
    pins = p["pins"]
    require(sha(ROOT / pins["stagea0_provenance"]) == pins["stagea0_provenance_sha256"],
            "original clean StageA provenance changed")
    require(sha(ROOT / pins["permission"]) == pins["permission_sha256"], "L identity reference changed")
    require(sha(ROOT / "c3t/protocol.json") == pins["c3t_protocol_sha256"]
            and sha(ROOT / "c3t/method.py") == pins["c3t_method_sha256"], "original Top1 C3T changed")
    old = read_json(ROOT / pins["stagea0_provenance"])
    plan = read_json(ROOT / "c3t/protocol.json")
    source_pins = dict(plan["source_pins"])
    guard.allowed.update((ROOT / n).resolve() for n in source_pins)
    for name in ("clean_baseline/construction.py", "clean_baseline/pretrained_verification.py",
                 "clean_baseline/stagea_metrics.py", "clean_baseline/stagea_seed0.py"):
        source_pins[name] = old["source_hashes"][name]
    permission = read_json(ROOT / pins["permission"])
    for name in ("models/construction.py", "configs/CUB-200-2011.yaml"):
        source_pins[name] = permission["sha256"][name]
    source_pins.update({"c3t/method.py": pins["c3t_method_sha256"],
                        "c3t/protocol.json": pins["c3t_protocol_sha256"]})
    for name, expected in source_pins.items():
        require(sha(ROOT / name) == expected, "frozen dependency changed: " + name)
    mapping = {**source_pins, **{str((PACKAGE / n).relative_to(ROOT)): sha(PACKAGE / n) for n in OWN_FILES}}
    record = dict(protocol=PROTOCOL, source_sha256=mapping, stagea_seed=1, finetune_seed=0)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json")
                == dict(plan=p, original_B=c), "registered source/protocol changed; no auto repair")
    else:
        require(all(x.name == ".cache" for x in out.iterdir()), "unregistered partial output")
        json_new(out / "resolved_protocol.json", dict(plan=p, original_B=c))
        for name in mapping:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "RUN.json", record)
    guard.clean()
    return record


def train_inputs(p, c, out, guard):
    import numpy as np
    from concept_consistent_reweight.data import identity, check_unique
    from data.cub_loader import SELECTED_CONCEPTS, CONCEPT_SEMANTICS
    require(sha(ROOT / c["train"]) == c["train_sha256"], "TRAIN file changed")
    ref = read_json(ROOT / p["pins"]["permission"])
    chosen = list(map(int, ref["dataset"]["chosen_global_indices"]))
    require(len(chosen) == len(set(chosen)) == 600, "invalid certified TRAIN-L membership")
    chosen_set = set(chosen)
    with (ROOT / c["train"]).open("rb") as stream:
        raw = pickle.load(stream)
    require(len(raw) == 4796, "original TRAIN count changed")
    rows = [identity(row, i, c, i in chosen_set) for i, row in enumerate(raw)]
    check_unique(rows)
    labels = np.asarray([row["label"] for row in rows], np.int64)
    legal = np.asarray([row["concept_L"] for row in rows], bool)
    targets = np.full((4796, 112), np.nan, np.float32)
    first, counts = [], {}
    for i, row in enumerate(raw):
        y = int(labels[i])
        counts[y] = counts.get(y, 0) + 1
        if counts[y] <= 3:
            first.append(i)
        if i in chosen_set:
            value = np.asarray(row["attribute_label"], np.float32)
            require(value.shape == (112,) and np.isfinite(value).all() and np.isin(value, [0, 1]).all(),
                    "invalid legal-L concept target")
            targets[i] = value
    del raw
    require(first == chosen and set(counts) == set(range(200)) and int(legal.sum()) == 600
            and all(int((legal & (labels == y)).sum()) == 3 for y in range(200)), "L identity/quota changed")
    require(np.isnan(targets[~legal]).all(), "U concept GT extracted")
    guard.images = {Path(r["path"]).resolve() for r in rows}
    expected = read_json(ROOT / c["image_reference"])["input_sha256"]
    for row in rows:
        key = Path(row["path"]).relative_to(ROOT).as_posix()
        row["image_sha256"] = sha(row["path"])
        require(expected.get(key) == row["image_sha256"], "original TRAIN image bytes changed")
    stable_csv(out / "TRAIN_manifest.csv", (
        dict(global_index=i, image_id=r["image_id"], class_id=r["label"], physical_key=r["physical_key"],
             image_sha256=r["image_sha256"], concept_L=bool(legal[i])) for i, r in enumerate(rows)))
    require(len(SELECTED_CONCEPTS) == len(set(SELECTED_CONCEPTS)) == 112
            and len(CONCEPT_SEMANTICS) == 312, "concept ordering changed")
    stable_json(out / "concept_order.json", dict(
        source="data/cub_loader.py:SELECTED_CONCEPTS", runtime_column_reordering=False,
        slots=[dict(native_slot=k, raw_attribute_id_one_based=int(v) + 1,
                    name=CONCEPT_SEMANTICS[v]) for k, v in enumerate(SELECTED_CONCEPTS)]))
    stable_json(out / "TRAIN_identity.json", dict(images=4796, legal_L=600, classes=200,
        manifest_sha256=sha(out / "TRAIN_manifest.csv"), TRAIN_U_concept_GT_extracted=0,
        L_membership=chosen, VAL_opened=False, TEST_opened=False))
    return rows, labels, legal, targets, {y: next(r["class_name"] for r in rows if r["label"] == y) for y in range(200)}


def pretrained_files():
    return dict(resnet34=Path.home() / ".cache/torch/hub/checkpoints/resnet34-b627a593.pth",
                resnet50=Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth")


def knn_cache(p, c, rows, legal):
    import numpy as np
    from clean_baseline.run_context import array_digest
    pins = p["pins"]
    origin = ROOT / pins["knn_source"]
    require(sha(origin / "knn_sources.json") == pins["knn_manifest_sha256"]
            and sha(origin / "knn_provenance.npz") == pins["knn_npz_sha256"], "certified KNN cache changed")
    meta = read_json(origin / "knn_sources.json")
    require(meta["input_sha256"][c["train"]] == c["train_sha256"], "KNN ordered TRAIN pickle differs")
    for name, path in pretrained_files().items():
        require(sha(path) == meta["pretrained_weights"][name]["sha256"], "original ImageNet file absent/changed")
    require(meta["knn_preprocessing"] ==
            "legacy nearest_neighbors_resnet: Resize(256), CenterCrop(224), ToTensor, ImageNet Normalize; eval/no_grad",
            "KNN feature protocol differs")
    order_hash = hashlib.sha256(json.dumps([r["physical_key"] for r in rows]).encode()).hexdigest()
    with np.load(origin / "knn_provenance.npz", allow_pickle=False) as archive:
        names = {"features", "reference_features", "distances", "local_indices", "reference_global_indices",
                 "global_indices", "normalized_weights"}
        require(set(archive.files) == names, "KNN array layout changed")
        arrays = {name: archive[name].copy() for name in names}
    for name in names - {"normalized_weights"}:
        require(array_digest(arrays[name]) == meta[name + "_sha256"], "KNN tensor hash mismatch: " + name)
    reference = np.flatnonzero(legal)
    np.testing.assert_array_equal(arrays["reference_global_indices"], reference)
    np.testing.assert_array_equal(arrays["global_indices"], reference[arrays["local_indices"]])
    np.testing.assert_array_equal(arrays["reference_features"], arrays["features"][reference])
    require(arrays["features"].shape == (4796, 1000) and arrays["global_indices"].shape == (4796, 3)
            and np.isin(arrays["global_indices"], reference).all(), "KNN reference permission/shape mismatch")
    weights = 1 / (arrays["distances"] + 1e-6)
    weights /= weights.sum(1, keepdims=True)
    np.testing.assert_array_equal(weights, arrays["normalized_weights"])
    for row in rows:
        key = Path(row["path"]).relative_to(ROOT).as_posix()
        require(meta["input_sha256"].get(key) == row["image_sha256"], "KNN query image identity mismatch")
    return arrays, dict(source=pins["knn_source"], seed_independent_frozen_ImageNet50=True,
        no_C0_learned_feature_reused=True, source_npz_sha256=pins["knn_npz_sha256"],
        same_legal_L600=True, original_weights_preserved=True, K=3, physical_order_digest=order_hash)


def source1(p, out):
    directory = out / "stagea"
    provenance_path = directory / "PROVENANCE.json"
    v = read_json(provenance_path)
    require(v["status"] == "COMPLETE" and v["protocol"] == STAGEA_PROTOCOL and v["seed"] == 1
            and v["completed_epochs"] == 100 and v["optimizer_steps"] == 7400
            and not v["test_accessed"] and not v["historical_checkpoint_loaded"]
            and v["initial_state_hash"] != p["pins"]["stagea0_initial_state_sha256"],
            "independent StageA1 is not complete")
    path = directory / "clean_sscbm_seed1_final_epoch100.pt"
    digest = sha(path)
    require(v["final_checkpoint"] == dict(path=path.relative_to(ROOT).as_posix(), sha256=digest)
            and digest != p["pins"]["stagea0_checkpoint_sha256"]
            and v["final_state_hash"] != p["pins"]["stagea0_final_state_sha256"],
            "StageA1 identity differs from completion record or relabels StageA0")
    return dict(checkpoint=path.relative_to(ROOT).as_posix(), checkpoint_sha256=digest,
        provenance=provenance_path.relative_to(ROOT).as_posix(), permission_reference=p["pins"]["permission"],
        permission_reference_sha256=p["pins"]["permission_sha256"])


def make_student1(c, source, device):
    """Call the unchanged B factory; redirect ONLY its hard-coded seed argument to generic strict Seed1 restore."""
    from concept_consistent_reweight.native import restore_clean
    from dino_sscbe.method import make_student
    def restore_stagea1(config, actual_source, legacy_seed, actual_device):
        require(legacy_seed == 0 and actual_source == source, "unexpected legacy factory restore request")
        return restore_clean(config, actual_source, 1, actual_device)
    # A scoped dependency injection; no state/metadata is relabelled and no existing file is edited.
    with patch("concept_consistent_reweight.native.restore_clean", restore_stagea1):
        return make_student(c, source, "B", device)


def owner_device(name, seed):
    import torch
    from concept_consistent_reweight.run import configure_numeric
    require(torch.cuda.is_available(), "CUDA is required; no CPU fallback")
    d = torch.device(name)
    require(d.type == "cuda", "CUDA device required")
    d = torch.device("cuda", 0 if d.index is None else d.index)
    torch.cuda.set_device(d)
    configure_numeric(seed)
    return d


def fail(out, stage, error):
    import time
    import traceback
    json_new(out / ("FAIL_" + stage + "_" + str(time.time_ns()) + ".json"),
             dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
                  no_auto_repair=True, TEST_opened=False))

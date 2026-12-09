"""TRAIN-only StageA identities and access boundary; numerical imports are lazy."""
import hashlib
import json
import os
from pathlib import Path
import sys

from .common import PACKAGE, ROOT, csv_rows, json_new, read_json, require, resource_path, sha
from .prepare_v2 import APPROVAL_PATH, PRESERVED_FAILURE, V2_PATH, approved_protocol
from c3t_strong_teacher_kd.guard import Guard

PREPARED = PACKAGE / "prepared" / "closedset_v2"
DEFAULT_RUN = PACKAGE / "runs" / "v2_stagea0"
CPU_REPORT = PACKAGE / "checks" / "stagea_cpu_delivery_v3" / "CPU_REPORT.json"
STAGEA_FILES = ("stagea_runtime.py", "stagea_model.py", "stagea.py", "stagea_cpu.py", "objective.py", "preflight.py",
                "STAGEA_IMPLEMENTATION_REVIEW.md")
CORE_FILES = ("models/sscbm.py", "models/cbm.py", "models/construction.py", "train/utils.py",
              "clean_baseline/construction.py", "clean_baseline/sscbm.py",
              "clean_baseline/pretrained_verification.py", "c3t_strong_teacher_kd/guard.py",
              "c3t_fixed_tta/import_boundary.py")


def source_pins():
    paths = [PACKAGE / name for name in STAGEA_FILES]
    paths.extend(ROOT / name for name in CORE_FILES)
    paths.extend(PACKAGE / name for name in ("common.py", "labels.py", "prepare_v2.py", "prepare.py",
                 "protocol.json", "protocol_v2.json", "APPROVAL_V2.json"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def stable_json(path, value):
    if Path(path).exists():
        require(read_json(path) == value, "Immutable identity changed: " + str(path))
    else:
        json_new(path, value)


def tensor_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def array_digest(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def npz_new(path, **arrays):
    import numpy as np
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def torch_new(path, value):
    import torch
    with Path(path).open("xb") as stream:
        torch.save(value, stream)


def guard_for(out, stage):
    p = approved_protocol()
    allowed = {PACKAGE / name for name in ("protocol.json", "protocol_v2.json", "APPROVAL_V2.json")}
    allowed.update(PREPARED / name for name in ("MANIFEST_COMPLETE.json", "PLAN_SEAL.json", "SOURCE_SNAPSHOT.json",
                     "TRAIN.csv", "TRAIN_L_concepts.csv", "BUDGET.json", "SPLIT_AUDIT.json", "POPULATION_AUDIT.json"))
    snapshot = read_json(PREPARED / "SOURCE_SNAPSHOT.json")
    allowed.update(ROOT / name for name in snapshot)
    allowed.update(ROOT / name for name in source_pins())
    allowed.update((PRESERVED_FAILURE, CPU_REPORT))
    for spec in p["resources"].values():
        if isinstance(spec, dict):
            allowed.add(resource_path(spec["path"]))
    class StageAGuard(Guard):
        def audit(self, event, args):
            if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(args[0])).resolve()
                mode, flags = args[1:3]
                writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                    isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
                if not writing:
                    if path.name.lower() in ("val.csv", "test.csv", "predicate-matrix-binary.txt", "predicate-matrix-continuous.txt"):
                        self.deny(event, args)
                    if path.suffix.lower() in (".pth", ".pt", ".ckpt", ".pkl", ".npz", ".npy", ".csv"):
                        if not (path in self.allowed or path.is_relative_to(self.out) or path.is_relative_to(ROOT / ".venv")):
                            self.deny(event, args)
            return super().audit(event, args)
    image_root = ROOT / p["dataset"]["root"] / "JPEGImages"
    return StageAGuard(out, stage, allowed, {PREPARED / "VAL.csv", PREPARED / "TEST.csv"}, image_root)


def train_inputs(guard):
    import numpy as np
    from .prepare_v2 import verified_train_contract
    contract = verified_train_contract(PREPARED)
    rows = csv_rows(PREPARED / "TRAIN.csv")
    require(len(rows) == 29773 and int(contract["legal"].sum()) == 150, "Wrong verified AwA2 TRAIN/L150")
    for row in rows:
        path = (guard.image_root / row["image_id"]).resolve()
        require(path.is_relative_to(guard.image_root) and row["split"] == "TRAIN", "Non-TRAIN image path")
        row["path"] = str(path)
    guard.images = {Path(r["path"]) for r in rows}
    require(np.isnan(contract["targets"][~contract["legal"]]).all(), "TRAIN-U concept GT leak")
    return rows, contract


def initialize_run(out):
    p = approved_protocol()
    require(not (out / "FAILED.json").exists(), "Failed StageA run cannot continue; preserve evidence")
    report = read_json(CPU_REPORT)
    require(report["status"] == "PASS_CPU_STAGEA_SYNTHETIC_ONLY" and report["source_sha256"] == source_pins(),
            "Current StageA CPU smoke report required")
    require(read_json(PREPARED / "MANIFEST_COMPLETE.json")["status"] == "PASS_V2_REAL_DATA_HASH_REVERIFIED", "Owner data PASS required")
    identity = dict(protocol=p["protocol"], stagea_seed=0, epochs=100, batch_size=64, drop_last=True,
        expected_updates=46500, TRAIN_manifest_sha256=sha(PREPARED / "TRAIN.csv"),
        TRAIN_L_sha256=sha(PREPARED / "TRAIN_L_concepts.csv"), data_PASS_sha256=sha(PREPARED / "MANIFEST_COMPLETE.json"),
        protocol_sha256=sha(V2_PATH), CPU_report_sha256=sha(CPU_REPORT), source_sha256=source_pins(),
        frozen_visual_from_StageA=True, VAL_access=False, TEST_access=False)
    stable_json(out / "RUN.json", identity)
    return identity


def owner_device(name, out):
    require(name.startswith("cuda:"), "Owner StageA GPU actions require explicit cuda:N")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    import PIL
    device = torch.device(name)
    require(torch.cuda.is_available() and device.index is not None, "Requested GPU unavailable")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    env = dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
               pillow=PIL.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               device=name, GPU=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)),
               deterministic=True, FP32=True, TF32=False, AMP=False)
    stable_json(out / "environment.json", env)
    return device


def fail(out, error):
    import traceback
    if not (out / "FAILED.json").exists():
        json_new(out / "FAILED.json", dict(status="FAIL_STOPPED", error=repr(error),
            traceback=traceback.format_exc(), no_auto_repair=True, VAL_opened=False, TEST_opened=False))

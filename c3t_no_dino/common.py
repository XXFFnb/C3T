"""Frozen F0/C3T identities and explicit no-DINO data-access boundary."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
from rced.method import sha, read_json, json_new, csv_new, npz_new

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-no-dino-stagea0-ft0-fixed-v1"
OWN = ("__init__.py", "common.py", "method.py", "run.py", "evaluate.py", "protocol.json")


def require(value, message):
    if not bool(value):
        raise RuntimeError("C3T NO-DINO STOP: " + message)


def stable(path, value):
    if path.exists():
        require(read_json(path) == value, "registered metadata changed: " + str(path))
    else:
        json_new(path, value)


def settings():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["arms"] == ["A", "B", "C"]
            and (p["stagea_seed"], p["finetune_seed"], p["epochs"], p["total_updates"], p["extra_weight"])
            == (0, 0, 20, 1500, .1) and p["historical_A_reused"] is False
            and p["no_DINO"] and p["no_visual_adapter"] and p["new_parameters"] == 0
            and not p["TEST_access"] and not p["VAL_selection"], "fixed three-arm protocol changed")
    require(sha(ROOT / p["baseline_reference"]) == p["baseline_reference_sha256"], "original F0 protocol changed")
    require(sha(ROOT / p["permission"]) == p["permission_sha256"], "L600 permission changed")
    require(sha(ROOT / "c3t/method.py") == p["c3t_method_sha256"], "original Top1 C3T changed")
    require(sha(ROOT / "c3t/protocol.json") ==
            "e52c91de6a60a1c34e8d3241b6d332f1c1529c1e583e3d5a693f0998f6a3ac1f", "original C3T protocol changed")
    base = read_json(ROOT / p["baseline_reference"])
    source = base["seed_sources"]["0"]
    require(sha(ROOT / source["checkpoint"]) == source["checkpoint_sha256"], "clean C0 checkpoint missing/changed")
    require(sha(ROOT / "c3t_stagea1/common.py") ==
            "c9aeedd048c881c3ac43084f8d5db632a1d55b8c72f25e68efb2f745bddccff8", "reviewed TRAIN identity helper changed")
    require(sha(ROOT / source["provenance"]) == p["stagea_provenance_sha256"], "clean C0 provenance changed")
    require(sha(ROOT / base["image_reference"]) == p["image_reference_sha256"], "image identity reference changed")
    c = dict(base, protocol=PROTOCOL, arms=p["arms"])
    out = (ROOT / p["output"]).resolve()
    require(out == PACKAGE / "runs/stagea0_ft0", "unexpected output")
    out.mkdir(parents=True, exist_ok=True)
    for name, subdir in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"),
                         ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = out / ".cache" / subdir
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    sys.path.insert(0, str(ROOT / "cem"))
    return p, c, source, out


class Guard:
    def __init__(self, p, c, source, out):
        self.out, self.phase, self.images, self.events = out, "TRAIN_ONLY", set(), []
        self.image_root = (ROOT / c["images"]).resolve()
        origin = ROOT / p["historical_F0"]["run"]
        self.allowed = {(origin / name).resolve() for name in p["historical_F0"]["files"]}
        self.allowed.update((ROOT / name).resolve() for name in
            (c["train"], c["image_reference"], source["checkpoint"], source["provenance"],
             p["permission"], p["baseline_reference"]))
        self.val = (ROOT / c["val"]).resolve()
        sys.addaudithook(self.audit)

    def deny(self, path):
        self.events.append(str(path))
        raise PermissionError("No-DINO unregistered access: " + str(path))

    def audit(self, event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            self.deny("network")
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = isinstance(mode, str) and any(ch in mode for ch in "wax+")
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
        if path == self.val:
            if self.phase != "EVALUATION_ONLY":
                self.deny(path)
            return
        if path.suffix.lower() in {".py", ".pyc", ".so"} or path.is_relative_to(ROOT / ".venv"):
            return
        if "test" in path.name.lower() or path.suffix.lower() in {".pkl", ".pickle", ".pt", ".pth", ".npz", ".npy", ".joblib"}:
            self.deny(path)
        if path.is_relative_to(ROOT) and "runs" in path.relative_to(ROOT).parts:
            self.deny(path)

    def clean(self):
        require(not self.events, "forbidden access was attempted")


def register(p, c, source, out, guard):
    plan = read_json(ROOT / "c3t/protocol.json")
    pinned = {name:digest for name,digest in plan["source_pins"].items() if "/runs/" not in name}
    for name, digest in pinned.items():
        require(sha(ROOT / name) == digest, "frozen F0/C3T source changed: " + name)
    names = set(pinned) | {"c3t/method.py", "c3t/protocol.json", "c3t_stagea1/common.py",
        "nacr_concept_faithful/native.py", "nacr_concept_faithful/data.py", "nacr_concept_faithful/audit.py"}
    names.update(str((PACKAGE / name).relative_to(ROOT)) for name in OWN)
    mapping = {name:sha(ROOT / name) for name in sorted(names)}
    record = dict(protocol=PROTOCOL, stagea_seed=0, finetune_seed=0, source_sha256=mapping,
                  initial_checkpoint_sha256=source["checkpoint_sha256"])
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json")
                == dict(plan=p, F0=c, source=source), "source/config changed; no automatic re-registration")
        for name, digest in mapping.items():
            require(sha(out / "source_snapshot" / name) == digest, "snapshot changed: " + name)
    else:
        require(all(path.name == ".cache" for path in out.iterdir()), "unregistered partial output")
        json_new(out / "resolved_protocol.json", dict(plan=p, F0=c, source=source))
        for name in mapping:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "RUN.json", record)
    guard.clean()
    return record


def inputs(p, c, source, out, guard):
    import numpy as np
    from c3t_stagea1.common import train_inputs
    delegated = dict(pins=dict(permission=p["permission"]))
    rows, labels, legal, targets, names = train_inputs(delegated, c, out, guard)
    origin = ROOT / p["historical_F0"]["run"]
    for name, digest in p["historical_F0"]["files"].items():
        require(sha(origin / name) == digest, "certified historical F0 artifact changed: " + name)
    historical = read_json(origin / "resolved_protocol.json")["config"]
    base = read_json(ROOT / p["baseline_reference"])
    require(all(historical.get(k) == v for k,v in base.items() if k not in {"protocol", "arms"}),
            "historical F0 differs from original base protocol")
    for name in ("frozen_train_weights.npz", "teacher_train_native.npz"):
        target = out / name
        expected = p["historical_F0"]["files"][name]
        if not target.exists():
            with target.open("xb") as stream:
                stream.write((origin / name).read_bytes())
        require(sha(target) == expected, "copied original TRAIN compatibility artifact changed")
    # No CW/RW masks, teacher predictions or sample-selection values are read from arrays.
    with np.load(out / "frozen_train_weights.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["labels"], labels)
        np.testing.assert_array_equal(archive["concept_L"], legal)
        unit, schedule = archive["weights_f0"], archive["schedule"]
    require(unit.shape == (4796,) and unit.dtype == np.float32 and (unit == 1).all(), "not ordinary F0 weights")
    require(schedule.shape == (20,4796) and schedule.dtype == np.int64, "wrong frozen schedule")
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order), np.arange(4796))
    old = read_json(origin / "F0/training_audit.json")
    require(old["initial_state_sha256"] == "219612b598b33f877279b1b53a646250fbe47403498b37b2ede42f293ead2556"
            and old["trainable_count"] == 7892233 and old["optimizer_steps"] == 1500
            and old["physical_image_exposures"] == 95920 and old["augmented_view_exposures"] == 191840
            and old["legal_L_BCE_exposures"] == 12000 and old["actual_weight2_exposures"] == 0,
            "historical F0 budget/identity mismatch")
    from c3t.method import attributes
    attribute, meta = attributes(out, c, source, rows, labels, legal, targets)
    plan = dict(schedule=schedule, **{"weights_" + arm.lower():unit.copy() for arm in p["arms"]})
    stable(out / "NO_DINO_INPUTS.json", dict(protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"),
        TRAIN_manifest_sha256=sha(out / "TRAIN_manifest.csv"), attributes_sha256=meta["attributes_sha256"],
        F0_compatibility_artifact_sha256={name:p["historical_F0"]["files"][name] for name in
            ("frozen_train_weights.npz", "teacher_train_native.npz")},
        training_weights="all-one aliases of original weights_f0; no CW/RW selection used",
        teacher_cache_use="original TRAIN C0 artifact copied only for unchanged runner integrity checks; training KL recomputes same-view C0 logits",
        historical_A_reused=False, new_parameters=0, DINO_features_or_weights_used=False,
        VAL_opened=False, TEST_opened=False))
    guard.clean()
    return rows, labels, legal, targets, names, plan, attribute, meta, old


def numeric(device_name, p):
    from rced.method import environment
    from concept_consistent_reweight.run import configure_numeric
    import torch
    require(torch.cuda.is_available(), "CUDA required; no fallback")
    device = torch.device(device_name)
    require(device.type == "cuda", "CUDA required")
    device = torch.device("cuda", 0 if device.index is None else device.index)
    torch.cuda.set_device(device)
    configure_numeric(0)
    current = environment(device)
    old = read_json(ROOT / p["historical_F0"]["run"] / "environment.json")
    keys = dict(CUDA="cuda", cuDNN="cudnn")
    for key in ("python", "executable", "torch", "torchvision", "numpy", "CUDA", "cuDNN", "GPU",
                "CPU_threads", "cudnn_benchmark", "cudnn_deterministic", "matmul_tf32", "cudnn_tf32", "AMP"):
        require(current[key] == old[keys.get(key,key)], "historical F0 backend mismatch: " + key)
    return device, current


def failure(out, stage, error):
    import time
    import traceback
    json_new(out / ("FAIL_" + stage + "_" + str(time.time_ns()) + ".json"), dict(
        status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
        no_auto_repair=True, TEST_opened=False))

"""Shared metadata and data-permission boundary for the single external CEM run."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-external-cem-cub-L600-r34-e32-fixed-v1"
OWN = ("__init__.py", "common.py", "method.py", "run.py", "evaluate.py", "protocol.json")
DEPENDENCIES = (
    "cem/cem/__init__.py", "cem/cem/models/cem.py", "cem/cem/models/cbm.py",
    "cem/cem/models/__init__.py", "cem/cem/train/__init__.py", "cem/cem/metrics/__init__.py",
    "cem/cem/train/utils.py", "cem/cem/metrics/accs.py", "cem/README.md", "cem/LICENSE",
    "cem/experiments/configs/cub.yaml", "cem/experiments/configs/cub_incomplete.yaml",
)


def require(value, message):
    if not bool(value):
        raise RuntimeError("EXTERNAL CEM STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csv_new(path, values):
    values = iter(values)
    first = next(values)
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(values)


def stable_json(path, value):
    if path.exists():
        require(read_json(path) == value, "registered metadata changed: " + str(path))
    else:
        json_new(path, value)


def settings():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["seed"] == 0
            and (p["classes"], p["concepts"], p["embedding_size"]) == (200, 112, 32)
            and (p["epochs"], p["steps_per_epoch"], p["total_updates"], p["batch_size"], p["num_workers"])
            == (100, 74, 7400, 64, 4) and p["drop_last"], "fixed baseline/budget changed")
    require(not any(p[k] for k in ("pseudo_loss", "DINO", "KNN", "Teacher_KL"))
            and p["initial_checkpoint"] is None, "not the registered single ImageNet-only CEM")
    require((p["learning_rate"], p["momentum"], p["weight_decay"], p["concept_weight"],
             p["task_weight"], p["training_intervention_probability"]) == (.01, .9, 5e-6, 1, 1, .25)
            and p["scheduler"] == dict(type="ReduceLROnPlateau", factor=.1, patience=10,
                                       monitor="last_TRAIN_batch_loss", min_lr=0), "fixed objective/optimizer changed")
    for name in ("permission", "base_protocol"):
        require(sha(ROOT / p["pins"][name]) == p["pins"][name + "_sha256"], "reference changed: " + name)
    for name, expected in p["pins"]["source_sha256"].items():
        require(sha(ROOT / name) == expected, "authenticated reused source changed: " + name)
    c = read_json(ROOT / p["pins"]["base_protocol"])
    require(sha(ROOT / c["image_reference"]) == p["pins"]["image_reference_sha256"], "original image identity manifest changed")
    out = (ROOT / p["output"]).resolve()
    require(out == PACKAGE / "runs/seed0", "unexpected output path")
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    # Reuse only the previously repaired short IPC engineering helper.
    from c3t_stagea1.common import prepare_short_ipc_tmp
    prepare_short_ipc_tmp(out)
    sys.path.insert(0, str(ROOT / "cem"))
    return p, c, out


def pretrained_file():
    return Path.home() / ".cache/torch/hub/checkpoints/resnet34-b627a593.pth"


class Guard:
    def __init__(self, p, c, out):
        self.out, self.phase, self.images, self.events = out, "TRAIN_ONLY", set(), []
        self.image_root = (ROOT / c["images"]).resolve()
        self.allowed = {(ROOT / p["pins"][n]).resolve() for n in ("permission", "base_protocol")}
        self.allowed.update((ROOT / c[n]).resolve() for n in ("train", "image_reference"))
        self.allowed.add(pretrained_file().resolve())
        self.val = (ROOT / c["val"]).resolve()
        sys.addaudithook(self.audit)

    def deny(self, path):
        self.events.append(str(path))
        raise PermissionError("External CEM unregistered access: " + str(path))

    def audit(self, event, args):
        if event == "socket.connect":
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
        if "test" in path.name.lower() or path.suffix.lower() in {".pkl", ".pt", ".pth", ".ckpt", ".npz", ".npy", ".joblib"}:
            self.deny(path)
        if path.is_relative_to(ROOT) and "runs" in path.relative_to(ROOT).parts:
            self.deny(path)

    def clean(self):
        require(not self.events, "prohibited access was attempted")


def register(p, c, out, guard):
    names = set(p["pins"]["source_sha256"]) | set(DEPENDENCIES)
    names.update(str((PACKAGE / name).relative_to(ROOT)) for name in OWN)
    mapping = {name: sha(ROOT / name) for name in sorted(names)}
    record = dict(protocol=PROTOCOL, seed=0, source_sha256=mapping,
                  pretrained_weights_sha256=p["pins"]["resnet34_sha256"])
    require(sha(pretrained_file()) == record["pretrained_weights_sha256"], "strict local ImageNet weights missing/changed; no download")
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json")
                == dict(plan=p, data_protocol=c), "registered source/config changed; preserve old records, no automatic re-registration")
        for name, expected in mapping.items():
            require(sha(out / "source_snapshot" / name) == expected, "source snapshot changed: " + name)
    else:
        require(all(path.name == ".cache" for path in out.iterdir()), "unregistered partial run")
        json_new(out / "resolved_protocol.json", dict(plan=p, data_protocol=c))
        for name in mapping:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "RUN.json", record)
    guard.clean()
    return record


def train_inputs(p, c, out, guard):
    # Existing helper extracts GT ONLY at the certified L indices; no SSCBM model/KNN calls.
    from c3t_stagea1.common import train_inputs as certified_train_inputs
    return certified_train_inputs(p, c, out, guard)


def failure(out, stage, error):
    import time
    import traceback
    json_new(out / ("FAIL_" + stage + "_" + str(time.time_ns()) + ".json"),
             dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
                  no_auto_repair=True, TEST_opened=False))

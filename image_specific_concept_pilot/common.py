"""File identities, fixed settings and access boundaries. No executable work on import."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
DATA = ROOT / "data/CUB_200_2011"
F0_REFERENCE = ROOT / "concept_consistent_reweight/reference/F0_protocol.json"
PROTOCOL = "image-specific-concept-supervision-cub-seed0-fixed-v1"
PINS = {
    "concept_consistent_reweight/native.py": "90ae8cc97e1a220dc01d54f4413190a0b256c7801d508afc2556e51b2d834740",
    "concept_consistent_reweight/data.py": "36827b68790d51623c84965d36fa045bd49e98a791f94f22dc1d95328774ce10",
    "concept_consistent_reweight/audit.py": "1a7aca931a1c4bef6bd795a4221044c02cbeb1c3d594ed4d379efcb07638a1d3",
    "concept_consistent_reweight/run.py": "8ac8742e8ab248e0111e1e058a0a6ed948cdc8406a091b9cbc4548f461ac6081",
    "concept_consistent_reweight/evaluation.py": "b5ab8bb934a562b7903588856d54f9ed443c179bc798efbf01ec6935208be1fb",
    "concept_consistent_reweight/reference/F0_protocol.json": "496dd3184b311ffb50828c94eddce5b73bb526e0b939562a691656f16c7aa753",
    "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json": "2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c",
    "models/sscbm.py": "b392ce469babdc23f73e6d5a4d9d29badb8ce7a20966dc5d1e57ef5ef8a06bac",
    "models/cbm.py": "b146fcf94803bf7612b5404a2982a7455ccda1b2db7a7011c4da0e4f88a59d3e",
    "clean_baseline/sscbm.py": "8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924",
    "clean_baseline/cub.py": "72cf9ab49cf1175d4fa8486ee55ef1d6323a877b5e32812efb3490305d674f44",
    "data/cub_loader.py": "53d5d9245f580d10f1e89651c7f9727db14b1192fc8a8480af2fcae4895385f0",
    "train/utils.py": "c9339ad0aded2f24008906945456e6eaf02378ae36423fd13e2d710d14664411",
    "utils.py": "d9de9b9e434773f4834f3902ff736c1b739c1b951c2ddd16cb7fed2ea19b0756",
    "cem/cem/metrics/accs.py": "09a0719c75f3db4dbc20f82468273f80aaca3a963d6495a67152d35ecd85d358",
}


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("IMAGE-SPECIFIC PILOT STOP: " + message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def csv_new(path, rows):
    rows = list(rows)
    require(bool(rows), "CSV has no rows/schema: " + str(path))
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def npz_new(path, **values):
    import numpy as np
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **values)


def load_protocol():
    for name, digest in PINS.items():
        require(sha(ROOT / name) == digest, "F0/native training source identity changed: " + name)
    config = read_json(PACKAGE / "fixed_config.json")
    baseline = read_json(F0_REFERENCE)
    changed = {"protocol", "arms", "bce_views"}
    for key, value in baseline.items():
        if key not in changed:
            require(config.get(key) == value, "F0 fixed setting changed: " + key)
    fixed = dict(protocol=PROTOCOL, arms=["FM", "FI"], bce_views="masked_primary_L_only",
                 seed=0, steps_per_epoch=75, total_steps=1500, accepted_certainties=[3, 4],
                 masked_BCE_reduction="sum_valid_elements_divided_by_valid_element_count",
                 zero_valid_image_policy="skip_concept_BCE_keep_task_CE_and_KL",
                 decision_alpha=.05, primary_paired_test_family=2)
    require(all(config.get(k) == v for k, v in fixed.items()), "Undeclared pilot protocol change")
    require(set(config) == set(baseline) | set(fixed) | {"historical_F0"}, "Undeclared configuration keys")
    ref = config["historical_F0"]
    require(ref == dict(
        checkpoint="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt",
        checkpoint_sha256="95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5",
        protocol="concept-consistent-reweight-cub-fixed-v1",
        predictions="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0_VAL_predictions.npz",
        predictions_sha256="89661f3c46c41d060e6c63e22cf50bf3afbdf76fbb51bdfb76e44984ef4490ce",
        training_audit="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json",
        training_audit_sha256="2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c"),
        "Historical F0 reference changed; no alternative model is allowed")
    require((config["train_count"] + 63) // 64 == 75
            and config["epochs"] * config["steps_per_epoch"] == 1500,
            "Budget must be 75 steps/epoch and 1500 total, not 1500/epoch")
    return config, config["seed_sources"]["0"]


def source_hashes():
    files = [PACKAGE / "fixed_config.json", PACKAGE / "README.md"]
    files += list(PACKAGE.glob("*.py"))
    files += [ROOT / name for name in PINS]
    return {str(path.relative_to(ROOT)): sha(path) for path in files}


def snapshot_sources(output, identities):
    for name, expected in identities.items():
        target = output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        require(sha(ROOT / name) == expected, "Source changed during snapshot: " + name)
        with target.open("xb") as stream:
            stream.write((ROOT / name).read_bytes())


def configure_output(output):
    output = Path(output).resolve()
    require(output.is_relative_to((PACKAGE / "runs").resolve())
            and output != (PACKAGE / "runs").resolve(), "Output must be a new pilot/runs subdirectory")
    output.mkdir(parents=True, exist_ok=False)
    for variable, folder in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                             ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                             ("TMPDIR", "tmp")):
        path = output / ".cache" / folder
        path.mkdir(parents=True)
        os.environ[variable] = str(path)
    sys.dont_write_bytecode = True
    if str(ROOT / "cem") not in sys.path:
        sys.path.insert(1, str(ROOT / "cem"))
    return output


class AccessGuard:
    """Only TRAIN-L image attributes may be interpreted before both arms finish."""
    def __init__(self, config, source, output):
        self.output, self.config = Path(output).resolve(), config
        self.phase, self.images = "TRAIN_ONLY", set()
        self.L_ids, self.val_ids = set(), set()
        self.events, self.annotation_receipts = {}, []
        self.allowed_metadata = {
            (ROOT / config["train"]).resolve(), (ROOT / config["val"]).resolve(),
            (DATA / "images.txt").resolve(), (DATA / "image_class_labels.txt").resolve(),
            (DATA / "attributes.txt").resolve(), (DATA / "attributes/certainties.txt").resolve(),
            (DATA / "attributes/image_attribute_labels.txt").resolve(),
        }
        self.c0 = (ROOT / source["checkpoint"]).resolve()
        self.f0 = (ROOT / config["historical_F0"]["checkpoint"]).resolve()
        self.eval_arrays = {(ROOT / source["reference_predictions"]).resolve(),
                            (ROOT / config["historical_F0"]["predictions"]).resolve()}
        sys.addaudithook(self.audit)

    def deny(self, reason, path):
        key = reason + ": " + str(path)
        self.events[key] = self.events.get(key, 0) + 1
        raise RuntimeError("IMAGE-SPECIFIC PILOT forbidden access: " + key)

    def audit(self, event, args):
        if event == "socket.connect":
            self.deny("network", args)
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(v in mode for v in "wax+")) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            if path != Path(os.devnull).resolve() and not path.is_relative_to(self.output):
                self.deny("write outside isolated run", path)
            return
        if path.is_relative_to(self.output):
            return
        if path.is_relative_to(DATA / "images"):
            if path not in self.images:
                self.deny("image outside permitted split", path)
        elif path.is_relative_to(DATA) and path not in self.allowed_metadata:
            self.deny("undeclared CUB data, TEST or class-attribute proxy", path)
        if path == (ROOT / self.config["val"]).resolve() and self.phase != "EVALUATION_ONLY":
            self.deny("VAL before both final checkpoints", path)
        if path.suffix.lower() in {".pkl", ".pickle"} and path not in {
                (ROOT / self.config["train"]).resolve(), (ROOT / self.config["val"]).resolve()}:
            self.deny("undeclared pickle/TEST", path)
        if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
            if path != self.c0 and not (path == self.f0 and self.phase == "EVALUATION_ONLY"):
                self.deny("checkpoint outside C0 initialization or post-training F0 reference", path)
        if path.suffix.lower() in {".npz", ".npy"} and path.is_relative_to(ROOT):
            if path not in self.eval_arrays or self.phase != "EVALUATION_ONLY":
                self.deny("historical feature/prediction cache before evaluation", path)
        forbidden = (ROOT / "diagnostic_results", ROOT / "synthesis_gradient_final", ROOT / "data/D-CGFS_Auxiliary")
        if any(path.is_relative_to(root) for root in forbidden):
            self.deny("Oracle/auxiliary/pair data is not a training input", path)

    def clean(self):
        require(not self.events, "A forbidden access was attempted: " + repr(self.events))


def number_or_none(value):
    import numpy as np
    return float(value) if np.isfinite(value) else None

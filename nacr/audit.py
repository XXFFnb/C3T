"""File-only static gates and runtime receipts, invoked only by the user's command."""
import ast
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
TRAINABLE_PREFIXES = ("concept_context_generators.", "concept_prob_generators.", "c2y_model.")


def require(condition, message):
    if not condition:
        raise RuntimeError("NACR STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def csv_new(path, rows):
    rows = list(rows)
    require(bool(rows), "empty CSV without schema: " + str(path))
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def npz_new(path, **arrays):
    import numpy as np
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def torch_new(path, value):
    import torch
    with Path(path).open("xb") as stream:
        torch.save(value, stream)


def array_sha(value):
    value = value.copy(order="C")
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def tensor_sha(value):
    return array_sha(value.detach().cpu().numpy())


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor_sha(value).encode())
    return digest.hexdigest()


def verify_state(model, reference, frozen_only=False):
    import torch
    actual = model.state_dict()
    require(set(actual) == set(reference), "state keys changed")
    for name, before in reference.items():
        if frozen_only and name.startswith(TRAINABLE_PREFIXES):
            continue
        after = actual[name].detach().cpu()
        require(after.dtype == before.dtype and after.shape == before.shape
                and torch.equal(after, before), "changed/not restored tensor: " + name)


def source_hashes():
    paths = list(PACKAGE.glob("*.py")) + [PACKAGE / "protocol.json", PACKAGE / "README.md"]
    paths += [ROOT / name for name in ("models/sscbm.py", "models/cbm.py", "clean_baseline/sscbm.py",
                                      "train/utils.py", "utils.py", "cem/cem/metrics/accs.py")]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def static_checks():
    """AST parse + scope contracts. No imports of experiment/model/data modules."""
    trees = {path.name: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
             for path in PACKAGE.glob("*.py")}
    for name, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    require(not (kw.arg == "strict" and isinstance(kw.value, ast.Constant)
                                 and kw.value.value is False), "strict=False in " + name)
                if isinstance(node.func, ast.Attribute):
                    require(node.func.attr != "predict_from_features", "synthetic path in " + name)
                    require(node.func.attr not in ("system", "Popen"), "shell execution in " + name)
    functions = {node.name: node for node in trees["native.py"].body if isinstance(node, ast.FunctionDef)}
    for name in ("native_forward", "masked_vectors", "rival_contrast"):
        for node in ast.walk(functions[name]):
            require(not (isinstance(node, ast.Attribute) and node.attr in ("detach", "data")),
                    "detached student graph in " + name)
    restore = functions["restore_clean"]
    strict_loads = [node for node in ast.walk(restore) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == "load_state_dict"]
    require(len(strict_loads) == 1 and any(kw.arg == "strict" and isinstance(kw.value, ast.Constant)
            and kw.value.value is True for kw in strict_loads[0].keywords), "missing explicit strict restore")
    native_text = ast.unparse(functions["native_forward"])
    for name in ("pre_concept_model", "concept_context_generators", "concept_prob_generators",
                 "compute_concept_embedding", "predict_task_from_concept_embedding"):
        require(name in native_text, "missing native module: " + name)
    require("unlabeled_image_encoder" not in native_text, "spatial branch in native training")
    return dict(status="PASS", files_parsed=sorted(trees), strict_restore=True,
                student_embedding_not_detached=True, no_synthetic_task_input=True,
                executed_by="user command; never executed by assistant")


class AccessGuard:
    """No TEST, no VAL before all training finishes, no historical artifact writes."""
    def __init__(self, config, source, output):
        self.output = output.resolve()
        self.train_meta = (ROOT / config["train"]).resolve()
        self.val_meta = (ROOT / config["val"]).resolve()
        self.checkpoint = (ROOT / source["checkpoint"]).resolve()
        self.reference = (ROOT / source["reference_predictions"]).resolve()
        self.image_root = (ROOT / config["images"]).resolve()
        self.images = set()
        self.phase = "TRAIN_ONLY"
        self.events = Counter()
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if event == "socket.connect":
            self.events["network_attempt"] += 1
            raise RuntimeError("NACR STOP: network access")
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = isinstance(mode, str) and any(c in mode for c in "wax+")
        writing = writing or (isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
        violation = None
        if writing and path.is_relative_to(ROOT) and not path.is_relative_to(self.output):
            violation = "write_outside_new_run"
        elif not writing:
            if path.name.lower() == "test.pkl":
                violation = "TEST_access"
            elif path.suffix.lower() in (".pkl", ".pickle") and path not in (self.train_meta, self.val_meta):
                violation = "undeclared_metadata"
            elif path == self.val_meta and self.phase != "EVALUATION_ONLY":
                violation = "VAL_before_all_training_finished"
            elif path.suffix.lower() in (".pt", ".pth", ".ckpt") and path != self.checkpoint and not path.is_relative_to(self.output):
                violation = "undeclared_checkpoint"
            elif path == self.reference and self.phase != "EVALUATION_ONLY":
                violation = "VAL_reference_before_training_finished"
            elif path.suffix.lower() in (".npz", ".npy") and path.is_relative_to(ROOT) and path != self.reference and not path.is_relative_to(self.output):
                violation = "undeclared_cached_features_or_predictions"
            elif path.is_relative_to(self.image_root) and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp") and path not in self.images:
                violation = "image_outside_current_split"
        if violation:
            self.events[violation] += 1
            raise RuntimeError("NACR STOP: " + violation + ": " + str(path))

    def clean(self):
        require(not self.events, "forbidden access attempted: " + str(self.events))

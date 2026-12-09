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
        raise RuntimeError("CCRW STOP: " + message)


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
    paths = list(PACKAGE.glob("*.py")) + [PACKAGE / "protocol.json", PACKAGE / "README.md", PACKAGE / "STATIC_REVIEW.md"]
    paths += [path for path in (PACKAGE / "reference").iterdir() if path.is_file()]
    paths += [ROOT / name for name in ("models/sscbm.py", "models/cbm.py", "clean_baseline/sscbm.py", "clean_baseline/cub.py",
                                      "train/utils.py", "utils.py", "cem/cem/metrics/accs.py")]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def static_checks():
    """User-run, file-only gates. The assistant does not execute this function."""
    trees = {path.name: ast.parse(path.read_text(encoding="utf-8"), filename=str(path)) for path in PACKAGE.glob("*.py")}
    def functions(tree):
        return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    def same(a, b):
        return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    def assignment(function, name):
        return next(node.value for node in function.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))
    old_native = functions(ast.parse((PACKAGE / "reference/F0_native.py.txt").read_text(encoding="utf-8")))
    native = functions(trees["native.py"])
    require(set(native) == set(old_native), "new/removed native module or additional loss mechanism")
    for name in set(native) - {"base_objective"}:
        require(same(native[name], old_native[name]), "Concept-Faithful F0 native implementation changed: " + name)
    for name in ("t", "teacher_kl", "total"):
        require(same(assignment(native["base_objective"], name), assignment(old_native["base_objective"], name)),
                "KL/coefficient/total contract changed: " + name)
    old_bce_if = next(node for node in old_native["base_objective"].body if isinstance(node, ast.If))
    new_bce_if = next(node for node in native["base_objective"].body if isinstance(node, ast.If))
    require(same(old_bce_if, new_bce_if), "primary-view concept-L BCE changed")
    # Raw weights may only occur in the task reweighting/normalization portion.
    expected_ce = ast.parse("((ce_primary * normalized).mean() + (ce_secondary * normalized).mean()) / 2", mode="eval").body
    require(same(assignment(native["base_objective"], "ce"), expected_ce), "both views must use the same task sample weights")
    for name in ("ce_primary", "ce_secondary"):
        call = assignment(native["base_objective"], name)
        require(isinstance(call, ast.Call) and any(kw.arg == "reduction" and isinstance(kw.value, ast.Constant)
                and kw.value.value == "none" for kw in call.keywords), "CE must be per-image before weighting")
    expected_norm = ast.parse("raw_weights / raw_weights.mean()", mode="eval").body
    require(same(assignment(native["base_objective"], "normalized"), expected_norm), "batch weights must have mean one")
    data = functions(trees["data.py"])
    old_data_tree = ast.parse((PACKAGE / "reference/F0_data.py.txt").read_text(encoding="utf-8"))
    old_data = functions(old_data_tree)
    unchanged_data = ("provenance_membership", "identity", "check_unique", "load_train", "eval_transform", "make_views",
                      "view_seed", "seeded_view", "training_loader", "load_val_for_evaluation")
    for name in unchanged_data:
        require(same(data[name], old_data[name]), "F0 data/permission/augmentation contract changed: " + name)
    for name in ("TrainViews", "EvalImages"):
        actual = next(node for node in trees["data.py"].body if isinstance(node, ast.ClassDef) and node.name == name)
        reference = next(node for node in old_data_tree.body if isinstance(node, ast.ClassDef) and node.name == name)
        require(same(actual, reference), "F0 image-view implementation changed: " + name)
    weights = trees["weights.py"]
    for node in ast.walk(weights):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            require(node.func.attr not in ("open", "read_text", "load", "load_state_dict"),
                    "weight construction must consume only sanitized TRAIN arguments, not external files/models")
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                require(not any("nacr" in name.lower() for name in modules), "active import of a retired contrastive experiment")
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    require(not (kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is False), "strict=False is forbidden")
                if isinstance(node.func, ast.Attribute):
                    require(node.func.attr not in ("predict_from_features", "system", "Popen"), "synthetic/shell path is forbidden")
                if isinstance(node.func, ast.Name):
                    require(node.func.id not in ("rival_contrast", "matched_mask_probe", "masked_vectors"), "retired contrastive mechanism invoked")
    for node in ast.walk(native["native_forward"]):
        require(not (isinstance(node, ast.Attribute) and node.attr in ("detach", "data")), "detached native training graph")
    config = json.loads((PACKAGE / "protocol.json").read_text(encoding="utf-8"))
    baseline = json.loads((PACKAGE / "reference/F0_protocol.json").read_text(encoding="utf-8"))
    for key, value in baseline.items():
        if key not in ("protocol", "arms", "seed_sources"):
            require(config[key] == value, "F0 training protocol changed: " + key)
    require(config["arms"] == ["F0", "RW", "CW"] and config["hard_margin_quantile"] == .25
            and config["upweight"] == 2 and config["ordinary_weight"] == 1,
            "fixed three-arm/quantile/weight protocol changed")
    require(not {"rho", "rival_weight", "contrast_temperature", "report_pairs_zero_based"}.intersection(config),
            "contrastive or VAL-selected class parameters are forbidden")
    return dict(status="PASS", files_parsed=sorted(trees), native_architecture_and_scope_identical_to_F0=True,
        ConceptFaithful_views_identical=True, only_task_CE_reweighted=True, KL_and_primary_L_BCE_unchanged=True,
        no_contrastive_mechanism=True, no_trainable_weight_generator=True, fixed_q25_and_raw_weights_1_2=True,
        constructed_by="user command only; assistant did not execute checks")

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
            raise RuntimeError("CCRW STOP: network access")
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
            raise RuntimeError("CCRW STOP: " + violation + ": " + str(path))

    def clean(self):
        require(not self.events, "forbidden access attempted: " + str(self.events))



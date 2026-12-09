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
    paths = list(PACKAGE.glob("*.py")) + [PACKAGE / "protocol.json", PACKAGE / "README.md", PACKAGE / "STATIC_REVIEW.md"]
    paths += list((PACKAGE / "history_reference").glob("*.txt"))
    paths += [ROOT / name for name in ("models/sscbm.py", "models/cbm.py", "clean_baseline/sscbm.py", "clean_baseline/cub.py",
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
    faithful = concept_faithful_static_contracts(trees)
    return dict(status="PASS", files_parsed=sorted(trees), strict_restore=True,
                student_embedding_not_detached=True, no_synthetic_task_input=True,
                concept_faithful_contracts=faithful,
                executed_by="user command; never executed by assistant")


def concept_faithful_static_contracts(trees):
    """File-only contracts, executed by the user before the first optimizer step.

    Compare the retained implementation and C0 preprocessing source without
    importing models, opening image/label data or evaluating Python source.
    """
    def functions(tree):
        return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    def same_ast(left, right):
        return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)

    def assignment(function, name):
        return next(node.value for node in function.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))

    reference_native = functions(ast.parse((PACKAGE / "history_reference/native.py.txt").read_text(encoding="utf-8")))
    actual_native = functions(trees["native.py"])
    require(set(actual_native) == set(reference_native), "new/removed native network or loss function")
    unchanged = sorted(set(actual_native) - {"base_objective"})
    for name in unchanged:
        require(same_ast(actual_native[name], reference_native[name]), "historical native/contrast implementation changed: " + name)
    for name in ("t", "teacher_kl", "total"):
        require(same_ast(assignment(actual_native["base_objective"], name), assignment(reference_native["base_objective"], name)),
                "base objective changed beyond concept supervision view: " + name)
    expected_ce = ast.parse("(F.cross_entropy(primary, labels) + F.cross_entropy(secondary, labels)) / 2", mode="eval").body
    require(same_ast(assignment(actual_native["base_objective"], "ce"), expected_ce), "CE must cover both views equally")
    bce_calls = [node for node in ast.walk(actual_native["base_objective"]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "binary_cross_entropy"]
    expected_bce = ast.parse("F.binary_cross_entropy(p[:n][concept_L], target)", mode="eval").body
    require(len(bce_calls) == 1 and same_ast(bce_calls[0], expected_bce), "BCE must be primary-view TRAIN-L only")

    reference_data = functions(ast.parse((PACKAGE / "history_reference/data.py.txt").read_text(encoding="utf-8")))
    actual_data = functions(trees["data.py"])
    for name in ("eval_transform", "identity", "load_train", "provenance_membership", "view_seed", "training_loader",
                 "cache_train_teacher", "build_frozen_train", "load_val_for_evaluation"):
        require(same_ast(actual_data[name], reference_data[name]), "unchanged TRAIN permissions/prototypes/C0 eval contract changed: " + name)
    c0_tree = ast.parse((ROOT / "clean_baseline/cub.py").read_text(encoding="utf-8"))
    c0_loader = functions(c0_tree)["load_clean_data"]
    training_if = next(node for node in c0_loader.body if isinstance(node, ast.If)
                       and isinstance(node.test, ast.Name) and node.test.id == "training")
    c0_eval = next(node.value for node in training_if.orelse if isinstance(node, ast.Assign))
    expected_c0 = ast.parse("transforms.Compose([transforms.CenterCrop(299), transforms.ToTensor(), "
                            "transforms.Normalize(mean=[0.5] * 3, std=[2] * 3)])", mode="eval").body
    require(same_ast(c0_eval, expected_c0), "original C0 inference preprocessing changed")
    for node in ast.walk(actual_data["make_views"]):
        if isinstance(node, ast.Attribute):
            require(node.attr not in ("RandomResizedCrop", "ColorJitter", "RandomGrayscale", "GaussianBlur", "Resize"),
                    "appearance/content-changing augmentation in repaired views")
    make_views_text = ast.unparse(actual_data["make_views"])
    require("eval_transform(config)" in make_views_text and "inference.transforms[0]" in make_views_text
            and "inference.transforms[1:]" in make_views_text and "RandomHorizontalFlip" in make_views_text,
            "views must reuse C0 crop and normalization components")
    train_views = next(node for node in trees["data.py"].body if isinstance(node, ast.ClassDef) and node.name == "TrainViews")
    getitem = next(node for node in train_views.body if isinstance(node, ast.FunctionDef) and node.name == "__getitem__")
    item_text = ast.unparse(getitem)
    require("cropped = self.crop(image)" in item_text and "self.primary(cropped.copy())" in item_text
            and "seeded_view(cropped, self.secondary, seeds[1])" in item_text, "views must share a single CenterCrop")

    baseline = json.loads((PACKAGE / "history_reference/protocol.json.txt").read_text(encoding="utf-8"))
    config = json.loads((PACKAGE / "protocol.json").read_text(encoding="utf-8"))
    allowed_changes = {"protocol", "ce_views", "kl_views", "bce_views", "contrast_view", "weak_augmentation",
                       "strong_augmentation", "primary_augmentation", "secondary_augmentation", "anchor_policy", "seed_sources"}
    for key in (set(baseline) | set(config)) - allowed_changes:
        require(key in baseline and key in config and baseline[key] == config[key], "non-authorized protocol change: " + key)
    require(config["protocol"] == "nacr-concept-faithful-cub-fixed-v1" and "rho" not in config,
            "wrong repaired protocol/no rho is permitted")
    require(config["eval_crop_size"] == 299 and config["normalization_mean"] == [.5] * 3
            and config["normalization_std"] == [2.] * 3, "primary normalization must match original C0, not ImageNet defaults")
    require(config["primary_augmentation"] == dict(type="C0_eval_CenterCrop299_ToTensor_Normalize", randomness=False)
            and config["secondary_augmentation"] == dict(same_primary_center_crop=True, flip_p=.5)
            and "weak_augmentation" not in config and "strong_augmentation" not in config,
            "only shared CenterCrop and secondary flip(p=.5) are allowed")
    require(config["ce_views"] == "mean_primary_secondary" and config["kl_views"] == "mean_same_view_teacher_primary_secondary"
            and config["bce_views"] == "unweighted_primary_L_only" and config["contrast_view"] == "secondary_only",
            "incorrect loss supervision view contract")
    execute = functions(trees["run.py"])["execute"]
    calls = {node.func.id for node in ast.walk(execute) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    require("reuse_frozen_train_plan" in calls and not {"cache_train_teacher", "build_frozen_train"}.intersection(calls),
            "must preserve original numerical prototypes/masks/rivals/schedule without rebuilding")
    return dict(original_C0_source_pipeline="CenterCrop299 -> ToTensor -> Normalize(mean=.5,std=2)",
        C0_eval_transform_AST_identical=True, native_network_and_rival_loss_AST_identical_to_history=True,
        immutable_native_functions=unchanged, BCE_primary_L_only=True, KL_same_view_and_CE_two_views=True,
        original_TRAIN_definition_AST_identical=True, only_secondary_flip_probability=.5,
        original_frozen_TRAIN_plan_required=True, optimizer_weights_temperatures_and_training_budget_unchanged=True,
        original_C0_model_modified=False, image_or_model_program_executed_by_this_check=False)


class AccessGuard:
    """No TEST, no VAL before all training finishes, no historical artifact writes."""
    def __init__(self, config, source, output):
        self.output = output.resolve()
        self.train_meta = (ROOT / config["train"]).resolve()
        self.val_meta = (ROOT / config["val"]).resolve()
        self.checkpoint = (ROOT / source["checkpoint"]).resolve()
        self.reference = (ROOT / source["reference_predictions"]).resolve()
        self.historical_train_plan = (ROOT / source["anchor_run"] / "frozen_train_plan.npz").resolve()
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
            elif path.suffix.lower() in (".npz", ".npy") and path.is_relative_to(ROOT) and path not in (self.reference, self.historical_train_plan) and not path.is_relative_to(self.output):
                violation = "undeclared_cached_features_or_predictions"
            elif path.is_relative_to(self.image_root) and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp") and path not in self.images:
                violation = "image_outside_current_split"
        if violation:
            self.events[violation] += 1
            raise RuntimeError("NACR STOP: " + violation + ": " + str(path))

    def clean(self):
        require(not self.events, "forbidden access attempted: " + str(self.events))

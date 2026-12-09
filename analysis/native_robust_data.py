"""Isolated fixed NR-DCS preparation. Never constructs a test/KNN loader."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
from collections import Counter

import numpy as np
import torch
import yaml

from models.dcgfs_native_robust import require

ROOT = Path(__file__).resolve().parents[1]
OUT_REL = "diagnostic_results/nr_dcs_cub_seed0_v1"
CONFIG_REL = "configs/nr_dcs_cub.yaml"
CKPT = "clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt"
SOURCES = ("native_rival_robust.py", "analysis/native_robust_data.py",
           "analysis/native_robust_evaluation.py", "analysis/native_robust_checks.py",
           "models/dcgfs_native_robust.py", CONFIG_REL, "models/sscbm.py",
           "models/cbm.py", "clean_baseline/sscbm.py", "train/utils.py", "utils.py",
           "cem/cem/metrics/accs.py")
FIXED = dict(
    protocol="nr-dcs-cub-seed0-fixed-v1", seed=0, classes=200, concepts=112,
    embedding_size=32, train_count=4796, val_count=1198, concept_labeled_count=600,
    quota_per_class=3, topk=10, rho=.5, lambda_robust=.5, epochs=20, batch_size=64,
    steps_per_epoch=74, learning_rate=1e-4, betas=[.9, .999], eps=1e-8,
    weight_decay=0., teacher_weight=.05, base_weight=.15, temperature=2.,
    class_chunk=32, random_d_seed=730021, shuffle_seed=0,
    snapshot_epochs=[0, 1, 5, 10, 20],
    report_pairs=[[117, 84], [102, 101], [120, 126], [173, 42], [38, 154]],
    replay_logits_atol=3e-4, replay_logits_rtol=1e-5, replay_p_atol=3e-6,
    signal_macro_pp=2., checkpoint=CKPT,
    checkpoint_sha256="84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c",
    train="data/CUB_200_2011/class_attr_data_10/train.pkl",
    train_sha256="442e22efbfdd655b5929792c8cf4af79a38585337c1300e57052e9bf25dcfa2c",
    val="data/CUB_200_2011/class_attr_data_10/val.pkl",
    val_sha256="af8974727cdf58bf94182a7d8e0edb78128fbde360071529461329ea4674800a",
    images="data/CUB_200_2011/images",
    historical_sources="clean_baseline/runs/stagea_seed0_numeric_repair/knn_sources.json",
    historical_membership="clean_baseline/evidence/input_provenance.json",
    reference_predictions="clean_baseline/runs/stageb_seed0_selected_class_replay/C0_validation_epoch00.npz",
    output=OUT_REL)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text())


def json_new(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def csv_new(path, rows):
    rows = list(rows)
    require(bool(rows), "Refuse an empty report without schema")
    with Path(path).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def npz_new(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def torch_new(path, value):
    with Path(path).open("xb") as f:
        torch.save(value, f)


def configure_numeric(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False  # Historical clean C0 backend.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


class AccessGuard:
    """Process-wide, non-removable test/old-artifact access guard."""
    def __init__(self):
        self.images = set()
        self.events = Counter()
        self.out = (ROOT / OUT_REL).resolve()
        self.meta = {(ROOT / FIXED[k]).resolve() for k in ("train", "val")}
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+"))
        writing = writing or (isinstance(flags, int)
                              and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
        if path.name.lower() == "test.pkl" or (path.suffix == ".pkl" and path not in self.meta):
            self.events["test_or_undeclared_pickle_attempts"] += 1
            raise RuntimeError("STOP: test/undeclared pickle access: " + str(path))
        if writing and path.is_relative_to(ROOT) and not path.is_relative_to(self.out):
            self.events["old_project_write_attempts"] += 1
            raise RuntimeError("STOP: write outside isolated NR-DCS output: " + str(path))
        if not writing and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            if path.is_relative_to(ROOT / "data") and path not in self.images:
                self.events["undeclared_image_attempts"] += 1
                raise RuntimeError("STOP: image outside train/val manifest: " + str(path))
        if not writing and path.suffix in {".pt", ".pth", ".ckpt"}:
            if path != (ROOT / CKPT).resolve() and not path.is_relative_to(self.out):
                self.events["undeclared_checkpoint_attempts"] += 1
                raise RuntimeError("STOP: undeclared checkpoint: " + str(path))

    def clean(self):
        require(not any(self.events.values()), "Forbidden access was attempted")


def load_config(path):
    require(Path(path).resolve() == (ROOT / CONFIG_REL).resolve(), "Only the fixed config is allowed")
    c = yaml.safe_load(Path(path).read_text())
    require(c == FIXED, "Configuration differs from the one-shot approved settings")
    return c


def verify_state(model, expected, exclude_head=False):
    actual = model.state_dict()
    require(set(actual) == set(expected), "Complete state key mismatch")
    for key, ref in expected.items():
        if exclude_head and key.startswith("c2y_model."):
            continue
        value = actual[key].detach().cpu()
        require(value.dtype == ref.dtype and value.shape == ref.shape
                and torch.equal(value, ref), "State changed or not strictly restored: " + key)


def state_fingerprint(state, exclude_head=False):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        if exclude_head and name.startswith("c2y_model."):
            continue
        v = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def load_frozen_source(c, device):
    from torchvision.models import resnet34
    from clean_baseline.sscbm import CleanSSCBM
    from models.dcgfs_native_robust import linear_head
    require(sha(ROOT / c["checkpoint"]) == c["checkpoint_sha256"], "C0 checkpoint SHA mismatch")
    packed = torch.load(ROOT / c["checkpoint"], map_location="cpu", weights_only=True)
    require(packed["epoch"] == 100 and packed["global_step"] == 7400, "Unexpected C0 endpoint")
    state = packed["state_dict"]
    require(len(state) == 450 and all(isinstance(v, torch.Tensor) for v in state.values()),
            "Expected the complete historical 450-tensor state_dict")
    # Architecture-only construction. No ImageNet download or partial load.
    def architecture(output_dim=None):
        require(output_dim is None, "C0 backbone must retain its 1000-way final layer")
        return resnet34(weights=None)
    model = CleanSSCBM(n_concepts=112, n_tasks=200, emb_size=32,
                      c_extractor_arch=architecture, shared_prob_gen=True,
                      embedding_activation="leakyrelu", training_intervention_prob=.25,
                      concept_loss_weight_labeled=1, concept_loss_weight_unlabeled=.1,
                      weight_loss=state["loss_concept_labeled.weight"].clone(),
                      task_class_weights=state.get("loss_task.weight"),
                      optimizer="sgd", learning_rate=.01, weight_decay=5e-6, momentum=.9)
    for key, ref in state.items():
        present = model.state_dict().get(key)
        require(present is not None and present.shape == ref.shape and present.dtype == ref.dtype,
                "State schema mismatch: " + key)
    model.load_state_dict(state, strict=True)
    verify_state(model, state)
    head = linear_head(model)
    require(model.pre_concept_model.fc.out_features == 1000
            and len(model.concept_context_generators) == 112
            and len(model.concept_prob_generators) == 1, "Unexpected C0 native structure")
    require(head.bias is not None, "Original head bias missing")
    model.eval().requires_grad_(False)
    return model.to(device), state


def sanitize_rows(raw, split, chosen=()):
    """Never indexes attribute_label on train-U or any validation row."""
    chosen = set(map(int, chosen))
    clean, permitted = [], {}
    image_root = (ROOT / FIXED["images"]).resolve()
    for i, row in enumerate(raw):
        label = int(row["class_label"])
        require(0 <= label < 200, "Task label outside original zero-based mapping")
        old = str(row["img_path"])
        rel = old.split("CUB_200_2011/images/")[-1] if "CUB_200_2011/images/" in old else old.split("/images/")[-1]
        path = (image_root / rel).resolve()
        require(path.is_relative_to(image_root), "Image path escapes CUB image root")
        clean.append(dict(global_index=i, image_id=str(row["id"]), label=label,
                          physical_key=path.relative_to(image_root).as_posix(),
                          path=str(path), concept_L=(split == "train" and i in chosen)))
        if split == "train" and i in chosen:
            values = np.asarray(row["attribute_label"], dtype=np.float32)
            require(values.shape == (112,) and np.isfinite(values).all()
                    and np.isin(values, [0, 1]).all(), "Invalid authorized concept vector")
            permitted[i] = values
    return clean, permitted


def build_train_support(p, labels, logits, permitted, topk=10, seed=730021):
    require(p.shape == (4796, 112) and logits.shape == (4796, 200), "Wrong train cache")
    require(np.isfinite(p).all() and np.isfinite(logits).all(), "Nonfinite train statistics")
    require(((p >= 0) & (p <= 1)).all(), "Native p outside [0,1]")
    require(len(permitted) == 600, "Expected exactly 600 authorized concepts")
    proto = np.empty((200, 112), np.float64)
    variances = []
    for y in range(200):
        rows = np.flatnonzero(labels == y)
        legal = [permitted[int(i)] for i in rows if int(i) in permitted]
        require(len(legal) == 3, "Expected original first3/class concept permission")
        proto[y] = np.asarray(legal, dtype=np.float64).mean(0)
        cls_p = p[rows].astype(np.float64)
        variances.append(((cls_p - cls_p.mean(0)) ** 2).mean(0))
    sigma = np.sqrt(np.asarray(variances).mean(0))
    competing = logits.copy()
    competing[np.arange(len(labels)), labels] = -np.inf
    rivals = competing.argmax(1)  # np.argmax resolves ties by ascending class ID.
    mask = np.zeros_like(p, dtype=bool)
    random_mask = np.zeros_like(mask)
    radii_hn, radii_hr = np.zeros_like(p), np.zeros_like(p)
    rng = np.random.default_rng(seed)
    for i, (y, rival) in enumerate(zip(labels, rivals)):
        gap = proto[y] - proto[rival]
        candidates = np.flatnonzero(gap > 0)
        selected = candidates[np.lexsort((candidates, -gap[candidates]))[:topk]]
        random = rng.choice(112, len(selected), replace=False)
        halfwidths = (.5 * sigma[selected]).astype(np.float32)
        mask[i, selected], random_mask[i, random] = True, True
        radii_hn[i, selected], radii_hr[i, random] = halfwidths, halfwidths
    require(np.array_equal(mask.sum(1), random_mask.sum(1)), "D cardinality mismatch")
    require(np.array_equal(np.sort(radii_hn, axis=1), np.sort(radii_hr, axis=1)),
            "Random-D half-width multisets differ")
    return dict(prototypes=proto, sigma=sigma, rival=rivals, mask_hn=mask, mask_hr=random_mask,
                radii_hn=radii_hn, radii_hr=radii_hr)


def cache_native_states(model, rows, device):
    from PIL import Image
    from torchvision import transforms
    transform = transforms.Compose([transforms.CenterCrop(299), transforms.ToTensor(),
                                    transforms.Normalize([.5] * 3, [2] * 3)])
    buffers = {k: [] for k in ("p", "z", "d", "logits")}
    with torch.no_grad():
        for start in range(0, len(rows), 64):
            images = []
            for row in rows[start:start + 64]:
                with Image.open(row["path"]) as image:
                    images.append(transform(image.convert("RGB")))
            x = torch.stack(images).to(device)
            out = model._forward(x, output_embeddings=True)
            p, z, logits = out[0], out[1].reshape(-1, 112, 32), out[3]
            positive, negative = out[-2], out[-1]
            require(positive.shape == negative.shape == z.shape, "Native context shape mismatch")
            torch.testing.assert_close(z, positive * p[..., None] + negative * (1 - p[..., None]),
                                       atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(model.c2y_model(z.flatten(1)), logits, atol=1e-5, rtol=1e-5)
            if start == 0:
                native = model(x)
                torch.testing.assert_close(native[0], p, atol=3e-6, rtol=0)
                torch.testing.assert_close(native[3], logits, atol=3e-4, rtol=1e-5)
            for key, value in dict(p=p, z=z, d=positive - negative, logits=logits).items():
                require(torch.isfinite(value).all(), "Nonfinite cached native state")
                buffers[key].append(value.cpu().numpy())
            print("CACHE", start + len(x), "/", len(rows), flush=True)
    return {**{k: np.concatenate(v) for k, v in buffers.items()},
            "labels": np.asarray([r["label"] for r in rows], np.int64),
            "image_ids": np.asarray([r["image_id"] for r in rows]),
            "physical_keys": np.asarray([r["physical_key"] for r in rows]),
            "global_indices": np.arange(len(rows)),
            "concept_L": np.asarray([r["concept_L"] for r in rows], bool)}


def read_cache(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def verify_manifest(c, guard=None):
    out = ROOT / c["output"]
    m = json_read(out / "manifest.json")
    require(m["config"] == c, "Manifest config differs")
    for group in ("sources", "artifacts", "inputs"):
        if group == "inputs" and guard is not None:
            identities = json_read(out / "identities.json")
            guard.images = {Path(r["path"]).resolve() for split in ("train", "val")
                            for r in identities[split]}
        for name, digest in m[group].items():
            require(sha(ROOT / name) == digest, "Sealed artifact changed: " + name)
    return out, m



# The sole inherited exact-byte collision verified by the user's diagnostic.
# This is an identity-specific data limitation, not a general duplicate bypass.
KNOWN_OVERLAP_SHA = "96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4"
KNOWN_OVERLAP_IDENTITIES = {
    "train": (4458, "3340", 57, "058.Pigeon_Guillemot/Pigeon_Guillemot_0081_40339.jpg", False),
    "val": (732, "3310", 57, "058.Pigeon_Guillemot/Pigeon_Guillemot_0018_40195.jpg", False),
}


def verify_known_content_overlap(train_rows, val_rows):
    groups = {"train": {}, "val": {}}
    for split, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            groups[split].setdefault(row["image_sha256"], []).append(row)
    shared = set(groups["train"]).intersection(groups["val"])
    require(shared == {KNOWN_OVERLAP_SHA}, "Unexpected or changed cross-split content overlap")
    for split, expected in KNOWN_OVERLAP_IDENTITIES.items():
        rows = groups[split][KNOWN_OVERLAP_SHA]
        require(len(rows) == 1, "Known overlap multiplicity changed: " + split)
        row = rows[0]
        actual = (row["global_index"], row["image_id"], row["label"],
                  row["physical_key"], row["concept_L"])
        require(actual == expected, "Known overlap identity/label/permission changed: " + split)
    return dict(sha256=KNOWN_OVERLAP_SHA, shared_groups=1, cross_split_pairs=1,
        train_image_id="3340", val_image_id="3310", class_id=57,
        inherited_from_C0=True, identity_disjoint=True, content_disjoint=False,
        dataset_unchanged=True, primary_validation_count=1198,
        sensitivity_excluded_val_ids=["3310"])


def start_pre_model_recovery(out, c):
    expected_files = {"prepare_failure.json", "train_val_byte_overlap.json", "train_val_byte_overlap.csv"}
    require(out.is_dir() and {p.name for p in out.iterdir()} == expected_files,
            "Recovery requires exactly the original pre-model STOP plus its diagnostic, no caches/training")
    failure = json_read(out / "prepare_failure.json")
    audit = json_read(out / "train_val_byte_overlap.json")
    require(failure.get("stage") == "prepare"
            and failure.get("error") == "ValueError('TRAIN/VAL duplicate image bytes')",
            "Recovery only handles this exact observed pre-model failure")
    require(sha(out / "prepare_failure.json") == audit["prior_failure_sha256"]
            == "4420ef26de99197e4a68fd74f89320fa96f7db415da4c8da10c9383eddb72128",
            "Original failure receipt changed")
    require(audit["status"] == "STOP_CONTENT_OVERLAP_CONFIRMED"
            and audit["shared_sha256_groups"] == audit["cross_split_duplicate_pairs"] == 1
            and audit["affected_train_images"] == audit["affected_val_images"] == 1
            and audit["multi_label_groups"] == 0 and not audit["model_loaded"]
            and audit["optimizer_steps"] == 0 and not audit["test_accessed"],
            "Diagnostic is not the observed one-pair pre-model case")
    require(sha(ROOT / c["historical_sources"]) == audit["historical_sources_sha256"],
            "Historical C0 source manifest changed since diagnosis")
    for split in ("train", "val"):
        require(audit["split_sha256"][split] == c[split + "_sha256"],
                "Diagnostic split differs from approved original split")
    group = audit["groups"]
    require(len(group) == 1 and group[0]["sha256"] == KNOWN_OVERLAP_SHA,
            "Unexpected diagnostic collision group")
    # The actual source rows and current file bytes are rechecked below in prepare.
    json_new(out / "prepare_recovery_started.json", dict(
        status="EXPLICIT_PRE_MODEL_RECOVERY", original_failure_preserved=True,
        failure_sha256=sha(out / "prepare_failure.json"),
        diagnostic_sha256=sha(out / "train_val_byte_overlap.json"),
        diagnostic_csv_sha256=sha(out / "train_val_byte_overlap.csv"),
        policy="Allow only the verified inherited 3340/3310 same-class content duplicate; reject any other overlap",
        data_changed=False, algorithm_or_hyperparameters_changed=False,
        primary_validation_count=1198, secondary_sensitivity_exclusion=["3310"],
        concept_permission_source="Reconstruct first3/class and match historical 600-L membership; do not infer permissions from diagnostic flags",
        automatic_training=False))

def prepare(c, device, guard, recovery=False):
    from models.dcgfs_native_robust import probability_intervals
    out = ROOT / c["output"]
    if recovery:
        start_pre_model_recovery(out, c)
    else:
        out.mkdir(parents=True, exist_ok=False)  # No overwrite or silent resume.
    inputs = {}
    for key in ("train", "val", "checkpoint"):
        path = ROOT / c[key]
        require(sha(path) == c[key + "_sha256"], "Input SHA mismatch: " + key)
        inputs[c[key]] = c[key + "_sha256"]
    for key in ("historical_sources", "historical_membership", "reference_predictions"):
        inputs[c[key]] = sha(ROOT / c[key])
    historical = json_read(ROOT / c["historical_sources"])["input_sha256"]
    membership = json_read(ROOT / c["historical_membership"])["dataset"]["chosen_global_indices"]
    with (ROOT / c["train"]).open("rb") as f:
        raw = pickle.load(f)
    require(len(raw) == 4796, "Unexpected TRAIN count")
    seen, chosen = Counter(), []
    for i, row in enumerate(raw):
        y = int(row["class_label"])
        if seen[y] < 3:
            chosen.append(i)
            seen[y] += 1
    require(chosen == membership and len(chosen) == 600, "Historical concept-L membership mismatch")
    train_rows, permitted = sanitize_rows(raw, "train", chosen)
    del raw
    with (ROOT / c["val"]).open("rb") as f:
        raw = pickle.load(f)
    require(len(raw) == 1198, "Unexpected VAL count")
    val_rows, val_concepts = sanitize_rows(raw, "val")
    require(not val_concepts, "Validation concepts leaked into training preparation")
    del raw, val_concepts
    for field in ("image_id", "physical_key", "path"):
        left, right = [r[field] for r in train_rows], [r[field] for r in val_rows]
        require(len(set(left)) == 4796 and len(set(right)) == 1198
                and not set(left).intersection(right), "TRAIN/VAL identity overlap: " + field)
    guard.images = {Path(r["path"]).resolve() for r in train_rows + val_rows}
    hashes = {}
    for row in train_rows + val_rows:
        name = str(Path(row["path"]).relative_to(ROOT))
        digest = sha(row["path"])
        require(name in historical and historical[name] == digest, "Historical image SHA mismatch: " + name)
        hashes[name] = digest
        row["image_sha256"] = digest
    shared_bytes = {r["image_sha256"] for r in train_rows}.intersection(
        r["image_sha256"] for r in val_rows)
    overlap = None
    if recovery:
        overlap = verify_known_content_overlap(train_rows, val_rows)
    else:
        require(not shared_bytes, "TRAIN/VAL duplicate image bytes")
    inputs.update(hashes)
    model, state = load_frozen_source(c, device)
    positive = np.asarray(list(permitted.values()), np.float64).sum(0)
    require((positive > 0).all(), "Invalid L-only BCE support")
    np.testing.assert_allclose(state["loss_concept_labeled.weight"].numpy(),
                               600 / positive - 1, atol=1e-6, rtol=1e-6)
    train = cache_native_states(model, train_rows, device)
    val = cache_native_states(model, val_rows, device)
    verify_state(model, state)
    with np.load(ROOT / c["reference_predictions"], allow_pickle=False) as ref:
        ids = [str(x) for x in ref["image_ids"]]
        require(len(set(ids)) == 1198 and set(ids) == set(val["image_ids"]), "C0 replay ID mismatch")
        positions = {name: i for i, name in enumerate(ids)}
        order = [positions[name] for name in val["image_ids"]]
        np.testing.assert_array_equal(val["labels"], ref["labels"][order])
        ref_logits, ref_p = ref["logits"][order], ref["native"][order]
        np.testing.assert_allclose(val["logits"], ref_logits, atol=c["replay_logits_atol"],
                                   rtol=c["replay_logits_rtol"])
        np.testing.assert_allclose(val["p"], ref_p, atol=c["replay_p_atol"], rtol=0)
        np.testing.assert_array_equal(val["logits"].argmax(1), ref_logits.argmax(1))
        replay_error = float(np.max(np.abs(val["logits"] - ref_logits)))
    support = build_train_support(train["p"], train["labels"], train["logits"], permitted)
    budget_rows = []
    for arm in ("hn", "hr"):
        ell, upper = probability_intervals(torch.from_numpy(train["p"]),
                                          torch.from_numpy(support["radii_" + arm]))
        support["ell_" + arm], support["upper_" + arm] = ell.numpy(), upper.numpy()
    widths_hn = support["upper_hn"] - support["ell_hn"]
    widths_hr = support["upper_hr"] - support["ell_hr"]
    np.testing.assert_allclose(np.sort(widths_hn, 1), np.sort(widths_hr, 1), atol=2e-7, rtol=0)
    np.testing.assert_array_equal((widths_hn > 0).sum(1), (widths_hr > 0).sum(1))
    for i, row in enumerate(train_rows):
        budget_rows.append(dict(global_index=i, image_id=row["image_id"], label=row["label"],
            rival=int(support["rival"][i]), D_count=int(support["mask_hn"][i].sum()),
            active_hn=int((widths_hn[i] > 0).sum()), active_hr=int((widths_hr[i] > 0).sum()),
            hn_width_sum=float(widths_hn[i].sum()), hr_width_sum=float(widths_hr[i].sum()),
            hn_width_l2=float(np.linalg.norm(widths_hn[i])), hr_width_l2=float(np.linalg.norm(widths_hr[i])),
            hn_max_one_sided=float(np.maximum(-support["ell_hn"][i], support["upper_hn"][i]).max()),
            hr_max_one_sided=float(np.maximum(-support["ell_hr"][i], support["upper_hr"][i]).max())))
    generator = torch.Generator().manual_seed(0)
    schedule = np.stack([torch.randperm(4796, generator=generator)[:4736].numpy().reshape(74, 64)
                         for _ in range(20)])
    npz_new(out / "train_native.npz", **train)
    npz_new(out / "val_native.npz", **val)
    npz_new(out / "support.npz", **support, schedule=schedule)
    json_new(out / "identities.json", {"train": train_rows, "val": val_rows,
                                     "authorized_L_global_indices": chosen})
    csv_new(out / "interval_budgets.csv", budget_rows)
    json_new(out / "preparation_checks.json", dict(status="PASS", strict_state_tensors=len(state),
        frozen_state=state_fingerprint(state, True), C0_replay_max_logit_error=replay_error,
        C0_top1_replayed=1198, concept_L=600, concept_U=4196,
        train_val_identity_disjoint=True, train_val_content_disjoint=not bool(shared_bytes),
        inherited_content_overlap=overlap, recovery=recovery, U_or_val_concepts_used=False,
        backend=dict(cudnn_benchmark=False, cudnn_deterministic=False,
                     matmul_tf32=False, cudnn_tf32=True),
        versions=dict(torch=torch.__version__, numpy=np.__version__),
        access_events=dict(guard.events)))
    artifacts = {str(p.relative_to(ROOT)): sha(p) for p in out.iterdir() if p.is_file()}
    sources = {name: sha(ROOT / name) for name in SOURCES}
    guard.clean()
    json_new(out / "manifest.json", dict(config=c, inputs=inputs, sources=sources, artifacts=artifacts,
        inherited_content_overlap=overlap,
        caveat="Robust upper bound is not the exact common-perturbation CE maximum",
        authorization="One fixed CUB seed0 pilot, no test, no hyperparameter search"))
    print("PREPARE_COMPLETE", out, flush=True)


def audit_duplicate_bytes(c, guard):
    """Diagnose this exact pre-model STOP; do not weaken or resume prepare."""
    out = ROOT / c["output"]
    failure_path = out / "prepare_failure.json"
    require(failure_path.is_file(), "Requires the preserved original prepare failure")
    failure = json_read(failure_path)
    require(failure.get("stage") == "prepare"
            and failure.get("error") == "ValueError('TRAIN/VAL duplicate image bytes')",
            "Only the observed pre-model duplicate-byte STOP may be diagnosed")
    require(not (out / "manifest.json").exists()
            and not (out / "train_native.npz").exists()
            and not (out / "training_started.json").exists(),
            "Do not run this diagnostic over completed preparation or training")
    report = out / "train_val_byte_overlap.json"
    csv_path = out / "train_val_byte_overlap.csv"
    require(not report.exists() and not csv_path.exists(), "Duplicate diagnostic already exists")
    historical_path = ROOT / c["historical_sources"]
    historical = json_read(historical_path)["input_sha256"]
    records = {}
    for split in ("train", "val"):
        path = ROOT / c[split]
        require(sha(path) == c[split + "_sha256"], "Original split SHA changed: " + split)
        with path.open("rb") as stream:
            raw = pickle.load(stream)
        require(len(raw) == c[split + "_count"], "Original split count changed")
        # No concept fields are accessed, including TRAIN-L. With chosen=(),
        # concept_L is a sanitization placeholder, not a membership audit.
        records[split], permitted = sanitize_rows(raw, split, chosen=())
        require(not permitted, "Diagnostic must not consume concept GT")
        del raw
    for field in ("image_id", "physical_key", "path"):
        left = [row[field] for row in records["train"]]
        right = [row[field] for row in records["val"]]
        require(len(left) == len(set(left)) and len(right) == len(set(right))
                and not set(left).intersection(right), "Identity overlap: " + field)
    guard.images = {Path(row["path"]).resolve() for rows in records.values() for row in rows}
    groups = {"train": {}, "val": {}}
    for split, rows in records.items():
        for row in rows:
            key = str(Path(row["path"]).relative_to(ROOT))
            require(key in historical, "Image absent from original C0 sources: " + key)
            groups[split].setdefault(historical[key], []).append(row)
    shared = sorted(set(groups["train"]).intersection(groups["val"]))
    require(bool(shared), "Historical sources do not reproduce the reported byte overlap")
    details, csv_rows = [], []
    affected = {"train": set(), "val": set()}
    pair_count = 0
    for digest in shared:
        sides = {split: groups[split][digest] for split in ("train", "val")}
        for split, rows in sides.items():
            for row in rows:
                require(sha(row["path"]) == digest,
                        "Current bytes differ from historical overlap: " + row["path"])
                affected[split].add(row["image_id"])
        train_labels = sorted({r["label"] for r in sides["train"]})
        val_labels = sorted({r["label"] for r in sides["val"]})
        same_label = len(set(train_labels + val_labels)) == 1
        details.append(dict(sha256=digest, train=sides["train"], val=sides["val"],
                            train_labels=train_labels, val_labels=val_labels,
                            single_task_label=same_label, current_bytes_match_C0_sources=True))
        pair_count += len(sides["train"]) * len(sides["val"])
        for split, rows in sides.items():
            for row in rows:
                csv_rows.append(dict(sha256=digest, split=split, global_index=row["global_index"],
                    image_id=row["image_id"], class_id=row["label"], physical_key=row["physical_key"],
                    train_count=len(sides["train"]), val_count=len(sides["val"]),
                    single_task_label=same_label, historical_sha_match=True))
    guard.clean()
    # Identity separation does not imply content independence. Do not label this PASS.
    payload = dict(status="STOP_CONTENT_OVERLAP_CONFIRMED",
        prior_failure_sha256=sha(failure_path), historical_sources_sha256=sha(historical_path),
        split_sha256={split: c[split + "_sha256"] for split in ("train", "val")},
        shared_sha256_groups=len(details), cross_split_duplicate_pairs=pair_count,
        affected_train_images=len(affected["train"]), affected_val_images=len(affected["val"]),
        multi_label_groups=sum(not row["single_task_label"] for row in details),
        image_id_and_path_disjoint=True, content_disjoint=False,
        historical_C0_sources_already_contain_overlap=True,
        concept_GT_used=False, model_loaded=False, optimizer_steps=0, test_accessed=False,
        data_or_protocol_modified=False, access_events=dict(guard.events), groups=details,
        diagnostic_source_sha256={p: sha(ROOT / p) for p in
            ("native_rival_robust.py", "analysis/native_robust_data.py")},
        next_action="Review duplicate identities/labels before deciding protocol handling; prepare stays STOPPED")
    csv_new(csv_path, csv_rows)
    json_new(report, payload)
    print("DUPLICATE_AUDIT_COMPLETE: prepare remains STOPPED", report, flush=True)

"""Authenticate the existing teacher; create TRAIN-only targets without changing RNG."""
import csv
import random
from .common import ROOT, require, sha, read_json, json_new, npz_new


def metadata(p, c, out, rows, labels):
    origin = ROOT / p["external_teacher_run"]
    base = origin / "teacher"
    identity = read_json(base / "assets/official_identity.json")
    feature = read_json(base / "train_features_audit.json")
    probe = read_json(base / "probe_audit.json")
    start = read_json(base / "probe_started.json")
    config = read_json(ROOT / "rced/protocol.json")
    require(sha(base / "assets/official_identity.json") == c["dino"]["identity_sha256"]
        and identity["repository"] == "https://github.com/facebookresearch/dinov2"
        and identity["commit"] == c["teacher"]["commit"]
        and identity["weight_url"] == c["teacher"]["weight_url"]
        and identity["architecture"] == "dinov2_vitb14" and not identity["pretrained_classification_head"]
        and sha(base / "assets/dinov2_vitb14_pretrain.pth") == identity["weights_sha256"] == c["dino"]["weights_sha256"],
        "official frozen teacher origin/weights changed")
    repo = (base / "assets/repo").resolve()
    for name, digest in identity["source_sha256"].items():
        path = (repo / name).resolve()
        require(path.is_relative_to(repo) and sha(path) == digest, "official source differs: " + name)
    expected = dict(seed=0, optimizer="AdamW", lr=.001, weight_decay=.0001, batch_size=256, epochs=100,
        betas=[.9, .999], eps=1e-8, scheduler=None, shuffle_seed=830011,
        feature_normalization="none_beyond_official_CLS_LayerNorm", selection="fixed_epoch100_only")
    require(probe["status"] == feature["status"] == "COMPLETE" and feature["split"] == "TRAIN" and probe["epoch"] == 100
        and probe["optimizer_updates"] == 1900 and probe["TRAIN_images"] == feature["images"] == 4796
        and probe["probe_parameters"] == 153800 and probe["probe_config"] == start["config"] == config["teacher"]["probe"] == expected
        and not any(probe[k] for k in ("VAL_opened", "TEST_opened", "best_checkpoint_selection", "encoder_loaded_or_updated_in_probe_training"))
        and not feature["VAL_opened"] and not feature["TEST_opened"] and feature["encoder_frozen_unchanged"]
        and not start["VAL_opened"] and not start["TEST_opened"], "teacher training not fixed TRAIN-only")
    require(sha(base / "probe_epoch100.pt") == probe["checkpoint_sha256"] == p["external_probe_sha256"]
        and sha(base / "TRAIN_logits.npz") == probe["train_logits_sha256"] == p["external_TRAIN_logits_sha256"]
        and sha(base / "TRAIN_features.npz") == feature["features_sha256"] == probe["features_sha256"] == c["dino"]["TRAIN_features_sha256"]
        and feature["official_identity_sha256"] == probe["official_identity_sha256"] == start["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and feature["encoder_state_sha256"] == c["dino"]["encoder_state_sha256"]
        and feature["train_sha256"] == c["train_sha256"] and feature["feature_dim"] == 768
        and feature["feature_key"] == "x_norm_clstoken" and not feature["additional_feature_L2_normalization"]
        and feature["source_preprocess"] == c["teacher"]["preprocess"], "teacher checkpoint/cache identity chain broken")
    require(sha(origin / "TRAIN_manifest.csv") == feature["manifest_sha256"] == sha(out / "TRAIN_manifest.csv"), "teacher/student TRAIN manifest differs")
    with (origin / "TRAIN_manifest.csv").open(newline="", encoding="utf-8") as stream:
        members = list(csv.DictReader(stream))
    require(len(members) == 4796, "teacher manifest row count")
    for i, (member, row) in enumerate(zip(members, rows)):
        require(int(member["global_index"]) == i and member["image_id"] == row["image_id"]
            and int(member["class_id"]) == int(labels[i]) and member["image_sha256"] == row["image_sha256"], "teacher class/ID/order mismatch")
    files = ("assets/official_identity.json", "train_features_audit.json", "probe_started.json", "probe_audit.json",
             "probe_epoch100.pt", "TRAIN_features.npz", "TRAIN_logits.npz")
    return dict(probe_sha256=p["external_probe_sha256"], official_identity_sha256=c["dino"]["identity_sha256"],
        artifacts_sha256={name: sha(base / name) for name in files}, probe_config=expected,
        TRAIN_manifest_sha256=feature["manifest_sha256"], TRAIN_images=4796, class_order="TRAIN labels 0..199",
        no_teacher_retraining_or_selection=True, current_binary_state_not_loaded_at_preflight=True,
        inherited_TRAIN3340_VAL3310_duplicate=True, VAL_opened=False, TEST_opened=False)


def frozen_probe(p, c, device):
    import numpy as np
    import torch
    from rced.method import rng_sha
    from concept_consistent_reweight.audit import state_sha
    before = rng_sha(device)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    path = ROOT / p["external_teacher_run"] / "teacher/probe_epoch100.pt"
    try:
        with torch.random.fork_rng(devices=[device.index]):
            packed = torch.load(path, map_location="cpu", weights_only=True)
            expected = read_json(ROOT / "rced/protocol.json")["teacher"]["probe"]
            require(packed["protocol"] == "rced-cub-seed0-fixed-v1" and packed["epoch"] == 100
                and packed["global_step"] == 1900 and packed["probe_config"] == expected
                and packed["train_sha256"] == c["train_sha256"]
                and packed["input_features_sha256"] == c["dino"]["TRAIN_features_sha256"]
                and packed["official_identity_sha256"] == c["dino"]["identity_sha256"], "wrong final teacher metadata")
            state = packed["state_dict"]
            require(set(state) == {"weight", "bias"} and state["weight"].shape == (200, 768)
                and state["bias"].shape == (200,) and all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in state.values()),
                "teacher is not finite fp32 Linear768→200")
            inside_before = rng_sha(device)
            probe = torch.nn.Linear(768, 200)
            inside_after = rng_sha(device)
            probe.load_state_dict(state, strict=True)
            probe.eval().requires_grad_(False).to(device)
            require(state_sha(probe.state_dict()) == p["external_probe_state_sha256"], "teacher tensor state identity differs")
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    after = rng_sha(device)
    require(before == after, "external probe construction escaped RNG isolation")
    return probe, dict(before_sha256=before, after_sha256=after, restored_exactly=True,
        inside_before_constructor_sha256=inside_before, inside_after_constructor_sha256=inside_after,
        constructor_consumed_rng=inside_before != inside_after, CPU_and_selected_CUDA_forked=True,
        Python_and_NumPy_restored=True)


def make_targets(p, c, out, data, device, guard):
    import numpy as np
    import torch
    from concept_consistent_reweight.audit import state_sha
    from rced.method import rng_sha
    require(not (out / "TRAIN_TEACHER_logits_two_views.npz").exists()
        and not (out / "TEACHER_TARGETS_AUDIT.json").exists(), "targets already/partly exist; no replacement")
    base = ROOT / p["external_teacher_run"] / "teacher"
    ids = np.asarray([row["image_id"] for row in data["rows"]])
    with np.load(base / "TRAIN_features.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids)
        np.testing.assert_array_equal(saved["labels"], data["labels"])
        np.testing.assert_array_equal(saved["features"], data["cache"]["primary"])
    with np.load(base / "TRAIN_logits.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids)
        np.testing.assert_array_equal(saved["labels"], data["labels"])
        original = saved["logits"].copy()
    probe, rng = frozen_probe(p, c, device)
    original_state, rng_before = state_sha(probe.state_dict()), rng_sha(device)
    values, statistics = {}, {}
    with torch.no_grad():
        for view in ("primary", "flipped"):
            values[view] = torch.cat([probe(torch.from_numpy(data["cache"][view][start:start + 256]).to(device))
                                     for start in range(0, 4796, 256)]).cpu().numpy()
            require(values[view].shape == (4796, 200) and np.isfinite(values[view]).all(), "invalid teacher targets")
            distribution = torch.softmax(torch.from_numpy(values[view]) / 2, dim=-1)
            log_distribution = torch.log_softmax(torch.from_numpy(values[view]) / 2, dim=-1)
            statistics[view] = dict(TRAIN_accuracy=float((values[view].argmax(1) == data["labels"]).mean()),
                T2_entropy_mean=float(-(distribution * log_distribution).sum(-1).mean()),
                T2_max_probability_mean=float(distribution.max(-1).values.mean()))
    np.testing.assert_allclose(values["primary"], original, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
    np.testing.assert_array_equal(values["primary"].argmax(1), original.argmax(1))
    require(statistics["primary"]["TRAIN_accuracy"] == 1.0 and rng_sha(device) == rng_before
        and state_sha(probe.state_dict()) == original_state and all(not v.requires_grad and v.grad is None for v in probe.parameters()),
        "historical primary replay/frozen teacher/RNG check failed")
    path = out / "TRAIN_TEACHER_logits_two_views.npz"
    npz_new(path, image_ids=ids, labels=data["labels"], image_sha256=np.asarray([r["image_sha256"] for r in data["rows"]]),
            primary=values["primary"], flipped=values["flipped"])
    guard.clean()
    json_new(out / "TEACHER_TARGETS_AUDIT.json", dict(status="COMPLETE_TRAIN_ONLY", teacher_identity=data["teacher_identity"],
        source_TRAIN_cache_sha256=data["meta"]["cache_sha256"], targets_sha256=sha(path), probe_rng_isolation=rng,
        probe_state_sha256=original_state, original_primary_max_abs_error=float(np.abs(values["primary"] - original).max()),
        primary_flipped_feature_max_abs_difference=float(np.abs(data["cache"]["primary"] - data["cache"]["flipped"]).max()),
        view_statistics=statistics, filtering=False, VAL_opened=False, TEST_opened=False, optimizer_updates=0))
    return values, probe


def load_targets(out, data):
    import numpy as np
    audit = read_json(out / "TEACHER_TARGETS_AUDIT.json")
    path = out / "TRAIN_TEACHER_logits_two_views.npz"
    require(audit["status"] == "COMPLETE_TRAIN_ONLY" and audit["teacher_identity"] == data["teacher_identity"]
        and audit["source_TRAIN_cache_sha256"] == data["meta"]["cache_sha256"] and audit["targets_sha256"] == sha(path)
        and not audit["filtering"] and not audit["VAL_opened"] and not audit["TEST_opened"]
        and audit["probe_rng_isolation"]["restored_exactly"], "teacher targets audit differs")
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], np.asarray([r["image_id"] for r in data["rows"]]))
        np.testing.assert_array_equal(saved["labels"], data["labels"])
        np.testing.assert_array_equal(saved["image_sha256"], np.asarray([r["image_sha256"] for r in data["rows"]]))
        result = {key: saved[key].copy() for key in ("primary", "flipped")}
    require(all(v.shape == (4796, 200) and v.dtype == np.float32 and np.isfinite(v).all() for v in result.values()), "targets layout/nonfinite")
    return result

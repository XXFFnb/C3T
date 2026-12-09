"""Fixed VAL TTA identities, strict original-model loading and read/write boundaries."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .import_boundary import OUTPUT, LEGACY_OUTPUT, current as import_boundary
from c3t_top3_ensemble import run as baseline
from c3t_top3_ensemble.registry import BD0, MC0, S1, M1, INITIAL, VAL_CLS_SHA, members

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
OUT = OUTPUT
PROTOCOL = {
    "protocol": "c3t-fixed-two-view-val-tta-v1", "groups": ["B", "D", "M"],
    "coordinates": [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0]],
    "views": ["RGB_CenterCrop299", "RGB_CenterCrop299_then_horizontal_flip"],
    "view_weights": [0.5, 0.5], "member_weights": [0.2] * 5, "temperature": 1,
    "aggregation": "per_member_probability_mean_then_five_member_probability_mean",
    "batch_size": 64, "num_workers": 0, "primary_images": 1198, "classes": 200,
    "sensitivity_exclude_ids": ["3310"], "sensitivity_images": 1197,
    "original_logits_atol": 3e-4, "original_logits_rtol": 1e-5,
    "original_task_probability_atol": 1e-6, "original_task_probability_rtol": 0,
    "exact_original_top1_required": True,
    "original_DINO_replay_images": 64, "original_DINO_atol": 3e-5, "original_DINO_rtol": 1e-5,
    "flipped_student_technical_images_per_member": 64,
    "new_optimizer_updates": 0, "new_parameters": 0, "TEST_access": False, "search": False,
    "output": "c3t_fixed_tta/runs/fixed_5_members_val_import_repair1",
}
FILES = ("__init__.py", "common.py", "views.py", "check.py", "evaluate.py", "run.py", "import_boundary.py",
         "protocol.json", "README_RUN_BY_OWNER.md")
OWN_SOURCES = ["c3t_fixed_tta/" + name for name in FILES] + ["C3T_FIXED_TTA_PREFLIGHT.md", "C3T_FIXED_TTA_IMPORT_REPAIR.md"]
LEGACY_PREFLIGHT = "c3t_fixed_tta/runs/fixed_5_members_val/PREFLIGHT_COMPLETE.json"
REPAIRED_SOURCE_FILES = {
    "c3t_fixed_tta/common.py", "c3t_fixed_tta/check.py", "c3t_fixed_tta/run.py",
    "c3t_fixed_tta/evaluate.py", "c3t_fixed_tta/protocol.json", "c3t_fixed_tta/README_RUN_BY_OWNER.md",
}
ORIGINAL_CACHE = "dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz"
ORIGINAL_CACHE_AUDIT = "dino_sscbe/runs/seed0/evaluation/VAL_DINO_cache_audit.json"
ASSETS = "rced/runs/seed0/teacher/assets"
OFFICIAL_IDENTITY = ASSETS + "/official_identity.json"
OFFICIAL_WEIGHTS = ASSETS + "/dinov2_vitb14_pretrain.pth"
ENCODER_AUDIT = "rced/runs/seed0/teacher/train_features_audit.json"
DEPENDENCIES = (
    "models/sscbm.py", "models/cbm.py", "clean_baseline/sscbm.py", "clean_baseline/cub.py",
    "data/cub_loader.py", "train/utils.py", "utils.py", "cem/cem/metrics/accs.py", "rced/method.py",
    "concept_consistent_reweight/native.py", "concept_consistent_reweight/data.py",
    "concept_consistent_reweight/run.py", "concept_consistent_reweight/audit.py",
    "concept_consistent_reweight/evaluation.py", "concept_consistent_reweight/reference/F0_protocol.json",
    "dino_sscbe/method.py", "dino_sscbe/evaluate.py", "dino_sscbe/protocol.json", "c3t_stagea1/common.py",
)
SOFTMAX = baseline.probabilities
METRICS = baseline.metrics
write_json = baseline.write_json
write_csv = baseline.write_csv
digest_file = baseline.digest_file


def require(value, message):
    if not bool(value):
        raise RuntimeError("FIXED_TTA_STOP: " + message)


def obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def npz_new(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def artifact_sha(directory):
    return {p.name: digest_file(p)["sha256"] for p in directory.iterdir() if p.is_file()}


def verify_artifacts(directory, records):
    for name, digest in records.items():
        require(Path(name).name == name and digest_file(directory / name)["sha256"] == digest,
                "changed/new partial artifact: " + str(directory / name))


class Inputs(baseline.Inputs):
    def __init__(self):
        super().__init__()
        self.allowed = set(baseline.ALLOWED) | set(OWN_SOURCES) | set(DEPENDENCIES)
        self.allowed.update((ORIGINAL_CACHE, ORIGINAL_CACHE_AUDIT, OFFICIAL_IDENTITY, OFFICIAL_WEIGHTS,
                             ENCODER_AUDIT, MC0 + "/student_environment.json", LEGACY_PREFLIGHT))

    def path(self, relative):
        require(relative in self.allowed, "unregistered input: " + relative)
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT) and path.is_file(), "missing/escaped input: " + relative)
        import_boundary().register_input(path)
        return path

    def official_sources(self, identity):
        for name, digest in identity["source_sha256"].items():
            subpath = Path(name)
            require(not subpath.is_absolute() and ".." not in subpath.parts, "invalid official repo path")
            relative = ASSETS + "/repo/" + name
            self.allowed.add(relative)
            self.sha(relative, digest)


def original_cache(reader, ids, labels, canonical):
    reader.sha(ORIGINAL_CACHE, VAL_CLS_SHA)
    audit = reader.obj(ORIGINAL_CACHE_AUDIT)
    require(audit["cache_sha256"] == VAL_CLS_SHA and audit["split"] == "VAL" and audit["images"] == 1198
            and audit["encoder_frozen_unchanged"] is True and not audit["TEST_opened"], "invalid original CLS cache audit")
    with np.load(reader.path(ORIGINAL_CACHE), allow_pickle=False) as saved:
        saved_ids = baseline.image_ids(saved["image_ids"])
        require(saved_ids == ids and np.array_equal(saved["labels"], labels), "original CLS ordering/labels differ")
        require(saved["image_sha256"].tolist() == [canonical[key][2] for key in ids], "original CLS image bytes differ")
        features = saved["features"]
    require(features.shape == (1198, 768) and features.dtype == np.float32 and np.isfinite(features).all(),
            "invalid original real CLS features")
    return features


def collect(reader):
    require(reader.obj("c3t_fixed_tta/protocol.json") == PROTOCOL, "fixed TTA protocol changed")
    for name in OWN_SOURCES:
        reader.sha(name)
    data, identities, costs = baseline.collect(reader)  # Read-only functions; do not call old run entry points.
    config = reader.obj(BD0 + "/resolved_protocol.json")["original_B"]
    source_registry = reader.obj(M1 + "/RUN.json")["source_sha256"]
    for name in DEPENDENCIES:
        reader.sha(name, source_registry[name])
    ids, labels, canonical, historical, singles, alignment, replays = data
    primary = original_cache(reader, ids, labels, canonical)
    identity = reader.obj(OFFICIAL_IDENTITY)
    require(reader.sha(OFFICIAL_IDENTITY) == config["dino"]["identity_sha256"]
            and identity["weights_sha256"] == config["dino"]["weights_sha256"]
            and identity["commit"] == config["teacher"]["commit"], "official DINO origin changed")
    cache_audit = reader.obj(ORIGINAL_CACHE_AUDIT)
    require(cache_audit["official_identity_sha256"] == config["dino"]["identity_sha256"]
            and cache_audit["encoder_weights_sha256"] == identity["weights_sha256"]
            and cache_audit["used_for_training_or_selection"] is False
            and cache_audit["source_content"] == "same_primary_RGB_CenterCrop299_then_DINO_Resize224_ImageNetNormalize",
            "original CLS encoder/view provenance mismatch")
    reader.sha(OFFICIAL_WEIGHTS, identity["weights_sha256"])
    reader.official_sources(identity)
    encoder_audit = reader.obj(ENCODER_AUDIT)
    require(encoder_audit["status"] == "COMPLETE" and encoder_audit["encoder_frozen_unchanged"] is True
            and encoder_audit["encoder_state_sha256"] == config["dino"]["encoder_state_sha256"]
            and encoder_audit["official_identity_sha256"] == reader.sha(OFFICIAL_IDENTITY)
            and encoder_audit["encoder_weights_sha256"] == identity["weights_sha256"]
            and encoder_audit["feature_key"] == "x_norm_clstoken" and encoder_audit["feature_dim"] == 768,
            "official encoder state is unverified")
    expected_environment = encoder_audit["environment"]
    envs = (reader.obj(BD0 + "/evaluation/audit.json")["environment"],
            reader.obj(MC0 + "/student_environment.json"),
            reader.obj(S1 + "/evaluation/EVALUATION_AUDIT.json")["environment"],
            reader.obj(M1 + "/evaluation/EVALUATION_AUDIT.json")["environment"])
    require(all(value == expected_environment for value in envs), "historical inference backends differ")
    image_root = (ROOT / config["images"]).resolve()
    rows = []
    for index, key in enumerate(ids):
        label, physical, digest = canonical[key]
        path = image_root / physical
        require(path.resolve().is_relative_to(image_root), "image path escapes frozen image root")
        rows.append(dict(image_id=key, label=label, physical_key=physical, path=str(path),
                         image_sha256=digest, global_index=index))
    old = reader.obj(LEGACY_PREFLIGHT)
    original_protocol = dict(PROTOCOL, output="c3t_fixed_tta/runs/fixed_5_members_val")
    require(old["status"] == "PASS" and old["protocol"] == original_protocol and old["members"] == members(),
            "repair changed a scientific protocol field or the frozen membership")
    changes = {}
    for relative, previous in old["input_fingerprints"].items():
        now = reader.sha(relative)
        if relative in REPAIRED_SOURCE_FILES:
            changes[relative] = dict(old_sha256=previous["sha256"], current_sha256=now,
                                    changed=now != previous["sha256"])
        else:
            require(reader.fingerprints[relative] == previous,
                    "a frozen model/data/historical dependency changed during import repair: " + relative)
    import_boundary().assert_clean()
    return dict(config=config, ids=ids, labels=labels, canonical=canonical, historical=historical,
                primary=primary, rows=rows, identities=identities, costs=costs, singles=singles,
                alignment=alignment, replays=replays, environment=expected_environment,
                implementation_repair=dict(old_preflight_sha256=reader.sha(LEGACY_PREFLIGHT),
                    legacy_output=str(LEGACY_OUTPUT), actual_output=str(OUT), modified_execution_sources=changes,
                    scientific_protocol_difference="output directory only; all numeric/data/model fields identical"))


def read_preflight():
    path = OUT / "PREFLIGHT_COMPLETE.json"
    require(path.is_file(), "run --stage preflight first")
    record = obj(path)
    require(record["status"] == "PASS" and record["protocol"] == PROTOCOL and record["members"] == members(),
            "preflight configuration/membership differs")
    require(record["import_boundary_identity"] == import_boundary().identity,
            "SDK probe sources/import policy differ from the new preflight")
    verify_import_receipt(record["import_audit_receipt"], "preflight")
    return record


def verify_import_receipt(receipt, stage):
    relative = Path(receipt["path"])
    require(not relative.is_absolute() and ".." not in relative.parts, "invalid import audit receipt path")
    path = (OUT / relative).resolve()
    require(path.is_relative_to(OUT) and digest_file(path)["sha256"] == receipt["sha256"], "import audit receipt changed")
    audit = obj(path)
    require(audit["status"] == "PASS_AUDITED_SCOPE" and audit["stage"] == stage
            and audit["identity"] == import_boundary().identity and not audit["denied_requests"]
            and audit["Popen_original_and_always_blocked"] is True, "audited import scope did not pass")


def import_definitions(data):
    """Real library/model definitions only, under the already-active audit hook."""
    import importlib
    sys.path.insert(0, str(ROOT / ASSETS / "repo"))
    clean = importlib.import_module("clean_baseline.sscbm")
    backbones = importlib.import_module("dinov2.hub.backbones")
    require(Path(backbones.__file__).resolve().is_relative_to((ROOT / ASSETS / "repo").resolve()),
            "official DINO definitions shadowed by a different package")
    require(clean.CleanSSCBM.__module__ == "clean_baseline.sscbm", "real historical SSCBM definitions not imported")
    import torch
    require(not torch.cuda.is_initialized(), "CPU import verification unexpectedly initialized CUDA")
    import_boundary().assert_clean()
    return dict(real_model_definitions_imported=True, model_constructed=False, checkpoint_deserialized=False,
                CUDA_initialized=False, NumPy_assertions_unmodified=True, historical_model_sources_unmodified=True)


def verified_inputs():
    record = read_preflight()
    reader = Inputs()
    for path, value in record["input_fingerprints"].items():
        # Official source paths are the only additional dynamic reads, registered by the pinned identity file.
        if path.startswith(ASSETS + "/repo/"):
            reader.allowed.add(path)
        reader.sha(path, value["sha256"])
        require(reader.fingerprints[path]["bytes"] == value["bytes"], "input byte count changed")
    verify_artifacts(OUT, record["preflight_artifact_sha256"])
    data = collect(reader)
    require(reader.fingerprints == record["input_fingerprints"], "unregistered new input after preflight")
    return reader, data, record


def setup_runtime_files():
    require(OUT.resolve().is_relative_to(PACKAGE), "isolated output escaped package")
    OUT.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        directory = OUT / ".cache" / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, str(ROOT / "cem"))


class Guard:
    """Raw data limited to the exact frozen VAL image paths; all writes isolated."""
    def __init__(self, reader, rows):
        self.allowed = {reader.path(name).resolve() for name in reader.fingerprints}
        self.images = {Path(row["path"]).resolve() for row in rows}
        import_boundary().allowed.update(self.allowed)
        import_boundary().register_images(self.images)
        self.events, self.opened = [], set()
        sys.addaudithook(self.audit)

    def deny(self, value):
        self.events.append(str(value))
        import_boundary().deny("late_guard", (str(value),))
        raise PermissionError("FIXED_TTA unregistered access: " + str(value))

    def audit(self, event, args):
        if event in ("subprocess.Popen", "os.system", "socket.connect", "urllib.Request"):
            self.deny(event)
        if event != "open" or not args or isinstance(args[0], int):
            return
        try:
            path = Path(os.fsdecode(args[0])).resolve()
        except (TypeError, ValueError):
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if writing:
            if not path.is_relative_to(OUT):
                self.deny(path)
            return
        if path.name.lower() in {"test.pkl", "test.npy", "test.npz", "test.csv"}:
            self.deny(path)
        if path.is_relative_to(ROOT):
            code = path.suffix in {".py", ".pyc", ".pyi"} and ".venv" not in path.relative_to(ROOT).parts
            sdk = path.is_relative_to(ROOT / ".venv")
            if not (path in self.allowed or path in self.images or path.is_relative_to(OUT) or code or sdk):
                self.deny(path)
            self.opened.add(path.relative_to(ROOT).as_posix())

    def clean(self):
        require(not self.events, "access violation recorded")
        import_boundary().assert_clean()


def owner_device(name, expected):
    from rced.method import runtime, environment
    device = runtime(name)
    require(environment(device) == expected, "backend differs from frozen original inference; do not relax replay tolerances")
    return device


def strict_student(member, data, device):
    import torch
    from concept_consistent_reweight.audit import verify_state, state_sha
    from dino_sscbe.method import make_student, assert_frozen
    config, a, seed, group = data["config"], member["stagea_seed"], member["finetune_seed"], member["group"]
    # Only these two fields are consumed by strict restore; do not carry StageA0 provenance into StageA1.
    source = dict(checkpoint=INITIAL[a][0], checkpoint_sha256=INITIAL[a][1])
    packed = torch.load(ROOT / member["checkpoint"], map_location="cpu", weights_only=True)
    require(packed["arm"] == group and packed["epoch"] == 20 and packed["global_step"] == 1500
            and packed["initial_checkpoint_sha256"] == INITIAL[a][1], "wrong frozen endpoint: " + member["member"])
    if a == 1:
        expected = "c3t-stagea1-top3-ft0-fixed-v1" if group == "M" else "c3t-independent-stagea1-ft0-fixed-v1"
    elif group == "M":
        expected = "multi-competitor-c3t-stagea0-ft0123-fixed-v1"
    elif group == "D":
        expected = "c3t-cub-stagea0-ft0-fixed-v1" if seed == 0 else "c3t-same-stagea0-finetune-seeds123-frozen-v1"
    else:
        expected = config["protocol"] if seed == 0 else "bp1-same-stagea0-finetune-seeds123-fixed-v1"
    require(packed["protocol"] == expected, "wrong checkpoint protocol")
    if a == 0 and seed == 0 and group != "M":
        require(packed["seed"] == 0, "wrong historical Seed0")
    if not (a == 0 and seed == 0 and group == "B"):
        require(packed["stagea_seed"] == a and packed["finetune_seed"] == seed, "wrong StageA/FT coordinate")
    special_B = a == 0 and seed > 0 and group == "B"
    require(packed["original_adapter_config" if special_B else "adapter_config"] == config["adapter"], "different adapter")
    if special_B:
        require(packed["original_patch_config"] is None and not packed["local_state_dict"] and not packed["query_state_dict"]
                and packed["architecture_protocol"] == config["protocol"], "B cannot be substituted by a P1 model")
    else:
        require(packed["fusion_interface"] == config["fusion_interface"], "different native fusion interface")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4, "incomplete original state")
    if a == 1:
        from c3t_stagea1.common import make_student1
        model, original = make_student1(config, source, device)
    else:
        model, original = make_student(config, source, "B", device)
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"])
    verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model, inference=True)
    require(len(model.core.c2y_model) == 1 and isinstance(model.core.c2y_model[0], torch.nn.Linear)
            and model.core.c2y_model[0].weight.shape == (200, 3584), "not the original native linear head")
    actual_state = state_sha(model.state_dict())
    identity = next(record for record in data["identities"] if record["member"] == member["member"])
    saved_hash = identity["historical_collector"].get("full_state_sha256")
    if saved_hash is not None:
        require(actual_state == saved_hash, "strictly loaded full state does not match historical collector")
    if special_B:
        require(actual_state == packed["final_model_state_sha256"], "B full state differs from original B/P1 receipt")
    return model, actual_state


def assert_unchanged(model, before):
    from concept_consistent_reweight.audit import state_sha
    from dino_sscbe.method import assert_frozen
    assert_frozen(model, inference=True)
    require(state_sha(model.state_dict()) == before and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "frozen student parameters/buffers changed")

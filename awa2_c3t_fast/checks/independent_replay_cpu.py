"""Lightweight CPU checks for independent metric and forward-path helpers."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from .independent_replay import (
    FULL_DEFAULT,
    FIVE_DEFAULT,
    OUTPUT_DEFAULT,
    PACKAGE,
    PREPARED,
    ROOT,
    STAGEA_DEFAULT,
    _build_model_manifest,
    _clean_startup_retry_directory,
    _configure_private_runtime,
    _dino_source_allowlist,
    _load_and_check_caches,
    _manual_model_forward,
    _read_csv_rows,
    _read_historical_results,
    compare_arrays,
    file_sha256,
    independent_metrics,
    read_json,
)
from awa2_c3t_fast.common import owner_device, source_identity
from awa2_c3t_fast.lineage import completed_stagea
from awa2_c3t_generalization.prepare_v2 import approved_protocol


class ToyCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_prob_gen = True
        self.pre_concept_model = torch.nn.Module()
        self.pre_concept_model.fc = torch.nn.Linear(512, 1000)
        self.concept_context_generators = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Linear(1000, 64), torch.nn.LeakyReLU(negative_slope=0.01))
            for _ in range(85)
        ])
        self.concept_prob_generators = torch.nn.ModuleList([torch.nn.Linear(64, 1)])
        self.c2y_model = torch.nn.Sequential(torch.nn.Linear(85 * 32, 50))
        self.sigmoid = torch.nn.Sigmoid()

    @staticmethod
    def compute_concept_embedding(positive, negative, probabilities):
        return positive * probabilities.unsqueeze(-1) + negative * (1 - probabilities.unsqueeze(-1))

    def predict_task_from_concept_embedding(self, embedding):
        flattened = embedding.reshape(len(embedding), -1)
        return flattened, self.c2y_model(flattened)


class ToyStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core = ToyCore()
        self.adapter = torch.nn.Sequential(torch.nn.LayerNorm(768), torch.nn.Linear(768, 512))

    def forward(self, pool, dino):
        feature = self.core.pre_concept_model.fc(pool + self.adapter(dino))
        contexts = torch.stack([generator(feature) for generator in self.core.concept_context_generators], dim=1)
        probabilities = torch.cat([
            self.core.sigmoid(self.core.concept_prob_generators[0](context))
            for context in contexts.unbind(1)
        ], dim=-1)
        positive, negative = contexts[..., :32], contexts[..., 32:]
        embedding = self.core.compute_concept_embedding(positive, negative, probabilities)
        return {"p": probabilities, "logits": self.core.predict_task_from_concept_embedding(embedding)[1]}


def test_metrics():
    labels = np.asarray([0, 0, 1, 1, 2, 2])
    predictions = np.asarray([0, 1, 1, 1, 0, 2])
    concepts = np.asarray([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1]])
    concept_predictions = np.asarray([[1, 0], [1, 1], [0, 1], [0, 0], [1, 1], [0, 0]])
    scores = independent_metrics(labels, predictions, concepts, concept_predictions, classes=3)
    expected = {
        "Overall Accuracy": 100 * 4 / 6,
        "Task Macro-F1": 100 * (0.5 + 0.8 + 2 / 3) / 3,
        "Balanced Accuracy": 100 * (0.5 + 1.0 + 0.5) / 3,
        "Concept Accuracy": 100 * 8 / 12,
        "Concept Macro-F1": 100 * 2 / 3,
    }
    for name, value in expected.items():
        assert abs(scores[name] - value) < 1e-12, (name, scores[name], value)

    perfect = independent_metrics(labels, labels, concepts, concepts, classes=3)
    assert all(value == 100.0 for value in perfect.values())
    empty_concepts = np.zeros((len(labels), 2), dtype=np.uint8)
    empty_scores = independent_metrics(labels, labels, empty_concepts, empty_concepts, classes=3)
    assert empty_scores["Concept Accuracy"] == 100.0
    assert empty_scores["Concept Macro-F1"] == 0.0


def test_array_comparison():
    reference = np.asarray([[0.0, 1.0], [-2.0, 5.0]], dtype=np.float32)
    same = compare_arrays(reference, reference.copy(), atol=1e-7, rtol=1e-6)
    assert same["allclose"] and same["outside_tolerance"] == 0 and same["max_abs"] == 0
    changed = reference.copy()
    changed[0, 0] = 1e-3
    result = compare_arrays(reference, changed, atol=1e-7, rtol=1e-6)
    assert not result["allclose"] and result["outside_tolerance"] == 1


def test_private_runtime_paths():
    import importlib
    import os
    import tempfile

    names = ("TMPDIR", "TMP", "TEMP", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR",
             "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "MPLCONFIGDIR")
    old_environment = {name: os.environ.get(name) for name in names}
    old_tempdir = tempfile.tempdir
    try:
        with tempfile.TemporaryDirectory(prefix="awa2-replay-cpu-") as temporary_root:
            runtime_root = Path(temporary_root)
            _configure_private_runtime(runtime_root)
            assert Path(os.environ["TMPDIR"]) == runtime_root / "runtime" / "tmp"
            assert Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(runtime_root / "runtime")
            assert Path(tempfile.gettempdir()) == runtime_root / "runtime" / "tmp"
            torchvision = importlib.import_module("torchvision")
            assert hasattr(torchvision, "models")
    finally:
        for name, value in old_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        tempfile.tempdir = old_tempdir


def test_manual_forward_and_generator_head_paths():
    torch.manual_seed(7)
    student = ToyStudent().eval().requires_grad_(False)
    pool = torch.randn(2, 512)
    dino = torch.randn(2, 768)
    before = hashlib.sha256(b"".join(
        value.detach().cpu().contiguous().numpy().tobytes()
        for value in student.state_dict().values()
    )).hexdigest()
    logits, probabilities, checks = _manual_model_forward(student, pool, dino)
    after = hashlib.sha256(b"".join(
        value.detach().cpu().contiguous().numpy().tobytes()
        for value in student.state_dict().values()
    )).hexdigest()
    assert logits.shape == (2, 50)
    assert probabilities.shape == (2, 85)
    assert torch.isfinite(logits).all() and torch.isfinite(probabilities).all()
    assert all(value["allclose"] for value in checks.values()), checks
    assert before == after, "forward validation modified model parameters"


def test_archived_results_and_cache_receipts():
    assert callable(owner_device)
    five_rows, full_rows, _ = _read_historical_results(FIVE_DEFAULT, FULL_DEFAULT)
    manifest = _build_model_manifest(FIVE_DEFAULT, FULL_DEFAULT, five_rows, full_rows)
    assert len(manifest) == 20
    full_seal = read_json(FULL_DEFAULT / "evaluation" / "IDENTITY.json")
    assert source_identity() == full_seal["source"], "replay helper changed pinned production source identity"
    cpu_gate = read_json(PACKAGE / "checks" / "CPU_REPORT.json")
    assert cpu_gate["status"] == "PASS_CPU_SYNTHETIC_SPEED_AND_RESUME"
    assert cpu_gate["source"] == source_identity(), "existing CPU gate no longer matches production source"
    assert completed_stagea(STAGEA_DEFAULT)["sha256"] == full_seal["selected_StageA_sha256"]
    for item in manifest:
        assert file_sha256(item["checkpoint"]) == item["checkpoint_sha256"]
    caches, cache_receipts = _load_and_check_caches(
        FIVE_DEFAULT, FULL_DEFAULT, file_sha256(PREPARED / "VAL.csv"))
    val_rows = _read_csv_rows(PREPARED / "VAL.csv")
    expected_hashes = [{"image_id": row["image_id"], "sha256": row["file_sha256"]} for row in val_rows]
    assert len(val_rows) == 3700
    assert set(cache_receipts) == {"five_epoch", "twenty_epoch"}
    for receipt in cache_receipts.values():
        assert receipt["raw_hashes"] == expected_hashes
    assert set(caches) == {"five_epoch", "twenty_epoch"}
    if OUTPUT_DEFAULT.exists():
        replay_started = any((OUTPUT_DEFAULT / name).exists() for name in (
            "raw_features", "predictions", "per_checkpoint_metrics.csv", "REPLAY_RESULTS.json"))
        if not replay_started:
            assert _clean_startup_retry_directory(OUTPUT_DEFAULT)


def test_dino_allowlist_and_safe_startup_retry():
    import json
    import tempfile

    protocol = approved_protocol()
    allowed_assets = _dino_source_allowlist(protocol)
    dino_repo = ROOT / "rced" / "runs" / "seed0" / "teacher" / "assets" / "repo"
    assert dino_repo / "LICENSE" in allowed_assets
    assert len([path for path in allowed_assets if path.is_relative_to(dino_repo)]) >= 100

    with tempfile.TemporaryDirectory(prefix="awa2-retry-fixture-") as temporary_root:
        output = Path(temporary_root) / "independent_replay"
        audit = output / "access_audits" / "attempt"
        audit.mkdir(parents=True)
        runtime = output / "runtime"
        for name in ("cache", "matplotlib", "tmp", "torch", "torchinductor", "triton"):
            (runtime / name).mkdir(parents=True)
        environment = {
            "device": "cuda:0", "deterministic": True, "FP32": True,
            "AMP": False, "TF32": False, "GPU": "CPU fixture only",
        }
        (output / "environment.json").write_text(json.dumps(environment), encoding="utf-8")
        entry = {"Guard_disabled": False, "Popen_patched": False}
        exit_receipt = {"success": False, "TEST_opened": False, "denied_requests": 1}
        (audit / "ENTRY.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
        (audit / "EXIT.jsonl").write_text(json.dumps(exit_receipt) + "\n", encoding="utf-8")
        denial = {
            "event": "open",
            "request": repr((str(dino_repo / "LICENSE"), "r", 524288)),
            "stack": [{"path": str(PACKAGE / "cache.py"), "function": "load_dino"}],
        }
        (audit / "DENIALS.jsonl").write_text(json.dumps(denial) + "\n", encoding="utf-8")
        assert _clean_startup_retry_directory(output)
        (output / "predictions").mkdir()
        assert not _clean_startup_retry_directory(output)


def main():
    test_metrics()
    test_array_comparison()
    test_private_runtime_paths()
    test_manual_forward_and_generator_head_paths()
    test_archived_results_and_cache_receipts()
    test_dino_allowlist_and_safe_startup_retry()
    print("PASS independent replay CPU metrics, forward paths, 20 checkpoint receipts and VAL caches")


if __name__ == "__main__":
    main()

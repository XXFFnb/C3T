"""Lightweight synthetic CPU checks for the AwA2 held-out analysis."""

import csv
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import heldout_polarity_intervention as audit
from .heldout_polarity_intervention import (
    BUDGETS,
    _intervention_metrics,
    _paired_rows,
    _paired_summary_rows,
    _summary_rows,
    geometry,
    intervene,
    selected_mask,
    select_concepts,
    stable_rivals,
    summarize_geometry,
    task_metrics,
)


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _forward_fixture():
    from .heldout_polarity_intervention import forward_features

    zero = torch.zeros
    tensors = {
        "layernorm_weight": torch.ones(768),
        "layernorm_bias": zero(768),
        "adapter_weight": zero(512, 768),
        "adapter_bias": zero(512),
        "fc_weight": zero(1000, 512),
        "fc_bias": zero(1000),
        "context_weights": [zero(64, 1000) for _ in range(85)],
        "context_biases": [zero(64) for _ in range(85)],
        "probability_weight": zero(1, 64),
        "probability_bias": zero(1),
        "head_weight": zero(50, 85 * 32),
        "head_bias": zero(50),
    }
    p, logits, positive, negative = forward_features(
        np.zeros((2, 512), dtype=np.float32),
        np.zeros((2, 768), dtype=np.float32),
        tensors,
        torch.device("cpu"),
        batch_size=2,
    )
    _check(p.shape == (2, 85) and logits.shape == (2, 50), "functional forward output shapes")
    _check(positive.shape == negative.shape == (2, 85, 32), "context endpoint shapes")
    _check(np.all(p == 0.5) and np.isfinite(logits).all(), "functional forward finite values")
    _check(np.array_equal(positive, negative), "synthetic contexts should be equal")
    return tensors


def _check_failure_receipts(root):
    ids = np.array(["first", "second"])
    reference = np.array([[1, 1], [0, 1]], np.float32)
    p = np.full((2, 2), 0.5, dtype=np.float32)
    archive = {"raw_logits": reference, "raw_probabilities": p, "checkpoint_sha256": "synthetic"}
    for case in ("numeric", "decisions"):
        folder = root / case
        folder.mkdir()
        logits, probabilities = reference.copy(), p.copy()
        if case == "numeric":
            logits[1, 0] = 8e-6
        else:
            logits[0, 1] = np.nextafter(logits[0, 1], np.float32(2))
            probabilities[1, 0] = np.nextafter(p[1, 0], np.float32(0))
        try:
            audit._check_forward(archive, logits, probabilities, ids, 2, "D", 32, folder)
        except RuntimeError as error:
            _check("FORWARD_MISMATCH.json" in str(error), "failure identifies the diagnostic file")
        else:
            raise AssertionError("forward comparison accepted a " + case + " mismatch")
        receipt = audit.read_json(folder / "FORWARD_MISMATCH.json")
        if case == "numeric":
            check = receipt["forward_logits_vs_replay"]
            first = check["first_outside_tolerance"]
            _check(check["outside_tolerance"] == 1 and first["image_id"] == "second"
                   and first["class_id"] == 0 and first["allowed_abs_error"] == audit.OUTPUT_ATOL,
                   "tolerance breach is located at its actual image and column")
            _check(receipt["task_prediction_mismatches"] == receipt["concept_threshold_mismatches"] == 0,
                   "numerical check is independent of decisions")
        else:
            _check(receipt["forward_logits_vs_replay"]["allclose"]
                   and receipt["forward_probabilities_vs_replay"]["allclose"]
                   and receipt["first_task_mismatch"]["image_id"] == "first"
                   and receipt["first_threshold_mismatch"]["image_id"] == "second",
                   "decision changes still stop an elementwise-close replay")


def _check_exports(tensors):
    # Drive the analysis and writers with three synthetic images. Only input loading and CUDA are replaced.
    device = torch.device("cpu")
    pool, dino = np.zeros((3, 512), np.float32), np.zeros((3, 768), np.float32)
    labels = np.array([0, 1, 2])
    proxy = ((np.arange(50)[:, None] >> (np.arange(85) % 6)) & 1).astype(np.int8)
    for bias in tensors["context_biases"]:
        bias[0] = 1
    weights = {}
    for arm, scale in zip(audit.ARMS, (1.0, 0.5, -0.5, -1.0)):
        head = tensors["head_weight"].clone()
        head[:, ::32] = scale * torch.arange(50)[:, None] / 50
        weights[arm] = dict(tensors, head_weight=head)

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        _check_failure_receipts(root)
        checkpoint = root / "synthetic_input"
        checkpoint.write_bytes(b"synthetic")
        digest = audit.sha256_file(checkpoint)
        predictions = {}
        for arm in audit.ARMS:
            p, logits, _, _ = audit.forward_features(pool, dino, weights[arm], device, 32)
            for seed in range(4):
                predictions[seed, arm] = dict(raw_logits=logits, raw_probabilities=p,
                                              checkpoint=checkpoint, checkpoint_sha256=digest)
        rivals = audit.stable_rivals(predictions[0, "B"]["raw_logits"], labels)
        data = dict(ids=np.array(["a", "b", "c"]), labels=labels, pool=pool, dino=dino,
                    proxy=proxy, reliable=np.ones_like(proxy, dtype=bool), predictions=predictions,
                    fixed_rivals={seed: rivals for seed in range(4)}, replay={"TEST_access": False},
                    inputs={name: digest for name in ("replay_results_sha256", "VAL_manifest_sha256",
                                                      "TRAIN_L_concepts_csv_sha256")})
        out = root / "synthetic_outputs"
        args = SimpleNamespace(replay_dir=root / "replay", full_run_dir=root / "full", output_dir=out,
                               device="cpu", batch_size=2)
        with (
            patch.dict(os.environ, {"MPLCONFIGDIR": str(root / "mpl")}),
            patch.object(audit, "RUNS_ROOT", root),
            patch.object(audit, "_configure_private_runtime"),
            patch.object(audit, "owner_device", return_value=device),
            patch.object(audit, "_load_replay_inputs", return_value=data),
            patch.object(audit, "_checkpoint_tensors", side_effect=lambda path, seed, arm, sha, dev: weights[arm]),
            patch.object(audit, "_verify_inputs_unchanged"),
            patch.object(audit, "forward_features", wraps=audit.forward_features) as forward,
            patch.object(audit, "intervene", wraps=audit.intervene) as intervention,
            redirect_stdout(StringIO()),
        ):
            audit.analyze(args)
        for route in (forward, intervention):
            _check(route.call_count == 16 and all(call.args[-1] == 32 for call in route.call_args_list),
                   "all before/after heads use the launch batch of the sealed replay")
        receipt = audit.read_json(out / "RUN_AUDIT.json")
        _check(receipt["batch_size"] == 32 and receipt["geometry_batch_size"] == 2, "record both batch sizes")
        with (out / "polarity_summary.csv").open(newline="") as f:
            summary = list(csv.DictReader(f))
        _check(len(summary) == 8 and all(int(row["valid_triples_min"]) > 0
                                        and row["valid_triples_min"] == row["valid_triples_max"]
                                        for row in summary), "valid triple range exported for each setting")
        with (out / "intervention_paired_summary.csv").open(newline="") as f:
            _check(len(list(csv.DictReader(f))) == 12, "all paired intervention settings exported")
        tex = (out / "results_tables.tex").read_text()
        _check("Paired polarity differences" in tex and "Paired intervention differences" in tex,
               "paired geometry and intervention tables are labeled with their own units")
        _check((out / "AWA2_HELDOUT_POLARITY_AND_INTERVENTION_REPORT.md").is_file()
               and len(list((out / "figures").iterdir())) == 9, "Markdown and all figure formats exported")


def run():
    torch.set_num_threads(1)
    scores = np.asarray([[9.0, 2.0, 2.0, 1.0], [2.0, 1.0, 2.0, 9.0]])
    rivals = stable_rivals(scores, np.asarray([0, 3]), count=2)
    _check(np.array_equal(rivals, [[1, 2], [0, 2]]), "stable nontrue rival ordering")

    states = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    reliable = np.ones((2, 2), dtype=bool)
    labels = np.asarray([0])
    rival = np.asarray([[1]])
    weight = np.asarray([
        [[1.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.0]],
    ])
    delta = np.asarray([[[1.0, 0.0], [0.0, 0.0]]])
    measured = geometry(states, reliable, labels, rival, weight, delta)
    summary = summarize_geometry(measured)
    _check(summary["valid_triples"] == 2, "opposite class-proxy states define valid slots")
    _check(summary["polarity_sign_agreement"] == 0.5, "strict tq > 0 sign rule")
    _check(summary["directional_alignment"] == 0.5, "zero-norm alignment contributes zero")
    _check(summary["context_difference_norm_mean"] == 0.5, "context norm includes zero context slots")
    _check(summary["zero_norm_valid_triples"] == 1, "zero-norm slots remain counted")

    # Compare every geometry tensor before reduction, including a partial final CPU block.
    rng = np.random.default_rng(19)
    labels_multi = np.array([0, 1, 2, 3, 4])
    rivals_multi = stable_rivals(rng.normal(size=(5, 5)), labels_multi)
    states_multi = rng.integers(0, 2, (5, 7), dtype=np.int8)
    valid_multi = np.ones_like(states_multi, dtype=bool)
    weights_multi = rng.normal(size=(5, 7, 4)).astype(np.float32)
    pos, neg = rng.normal(size=(2, 5, 7, 4)).astype(np.float32)
    whole = geometry(states_multi, valid_multi, labels_multi, rivals_multi, weights_multi,
                     pos.astype(np.float64) - neg.astype(np.float64))
    blocked = audit._geometry_in_batches(states_multi, valid_multi, labels_multi, rivals_multi,
                                         weights_multi, pos, neg, 2)
    for field in whole:
        np.testing.assert_array_equal(blocked[field], whole[field])

    candidate_mask = np.asarray([[True, True, False, True]])
    signed_q = np.asarray([[2.0, -2.0, 100.0, 1.0]])
    chosen, count = select_concepts(candidate_mask, signed_q)
    _check(count.tolist() == [3], "candidate count")
    _check(chosen.tolist() == [[0, 1, 3, -1, -1]], "stable concept tie order and short-set fill")
    _check(selected_mask(chosen, 3, concepts=4).tolist() == [[True, True, False, True]],
           "fixed intervention mask")

    metrics = task_metrics(np.asarray([0, 0, 1, 1]), np.asarray([0, 1, 1, 1]), classes=2)
    _check(abs(metrics["accuracy_percent"] - 75.0) < 1e-12, "all-image accuracy")
    _check(abs(metrics["macro_f1_percent"] - (100 * (2 / 3 + 0.8) / 2)) < 1e-12,
           "fixed-class macro F1")
    _check(abs(metrics["balanced_accuracy_percent"] - 75.0) < 1e-12,
           "supported-class balanced accuracy")

    p = torch.full((1, 85), 0.2)
    positive = torch.zeros((1, 85, 32))
    negative = torch.zeros_like(positive)
    positive[0, 0, 0] = 1.0
    head_weight = torch.zeros((50, 85 * 32))
    head_weight[1, 0] = 1.0
    head_bias = torch.zeros(50)
    head_bias[0] = 0.5
    target = np.ones((1, 85), dtype=np.float32)
    chosen = np.asarray([[0, -1, -1, -1, -1]])
    post = intervene(p.numpy(), positive.numpy(), negative.numpy(), head_weight, head_bias,
                     target, chosen, torch.device("cpu"), batch_size=1)
    _check(set(post) == set(BUDGETS), "fixed intervention budget inventory")
    _check(all(values[0].argmax() == 1 for values in post.values()), "native CEM replacement changes task logit")

    labels = np.asarray([0, 0, 1, 1])
    rivals = np.asarray([1, 1, 0, 0])
    before = np.full((4, 50), -10.0, dtype=np.float32)
    after = np.full((4, 50), -10.0, dtype=np.float32)
    before[np.arange(4), labels] = [0.0, 2.0, 0.0, 2.0]
    before[np.arange(4), rivals] = [2.0, 0.0, 1.0, 0.0]
    after[np.arange(4), labels] = [3.0, 1.0, 1.0, 2.0]
    after[np.arange(4), rivals] = [1.0, 2.0, 0.0, 0.0]
    candidate_count = np.asarray([0, 1, 2, 5])
    chosen = np.asarray([
        [-1, -1, -1, -1, -1],
        [0, -1, -1, -1, -1],
        [1, 2, -1, -1, -1],
        [2, 3, 4, -1, -1],
    ])
    record, per_image = _intervention_metrics(
        labels,
        np.asarray(["im0", "im1", "im2", "im3"]),
        before,
        after,
        rivals,
        candidate_count,
        chosen,
        budget=3,
        analytic_shift=np.asarray([4.0, -3.0, 2.0, 0.0]),
    )
    _check(record["pre_accuracy_percent"] == 50.0 and record["post_accuracy_percent"] == 75.0,
           "all-image before/after intervention accuracy")
    _check(record["accuracy_change_pp"] == 25.0 and record["corrected_count"] == 2
           and record["harmed_count"] == 1, "corrected and new-error transitions")
    _check(record["margin_change_mean"] == 0.75 and record["analytic_margin_shift_max_abs_error"] == 0.0,
           "true-vs-fixed-rival margin changes")
    _check([row["corrected_error"] for row in per_image] == [True, False, True, False]
           and [row["new_error"] for row in per_image] == [False, True, False, False],
           "per-image intervention transitions")

    seed_rows = [{"seed": seed, "method": "B", "value": float(seed)} for seed in range(4)]
    moment = _summary_rows(seed_rows, ("method",), ("value",))[0]
    _check(moment["value_mean"] == 1.5
           and abs(moment["value_sample_sd"] - float(np.std(np.arange(4), ddof=1))) < 1e-12,
           "four-seed mean and sample SD")
    paired_rows = [
        {"reference": "top1", "seed": seed, "method": arm,
         "value": float(seed) + {"B": 0.0, "C": 0.5, "D": 1.0, "M": 1.5}[arm]}
        for seed in range(4)
        for arm in ("B", "C", "D", "M")
    ]
    contrasts = _paired_rows(paired_rows, ("reference", "seed"), ("value",))
    contrast_moments = _paired_summary_rows(contrasts, ("reference",), ("value",))
    top1_minus_b = next(row for row in contrast_moments
                        if row["comparison"] == "C3T Top-1 - B")
    _check(top1_minus_b["value_mean"] == 1.0
           and top1_minus_b["value_sample_sd"] == 0.0,
           "paired four-seed difference aggregation")
    _check_exports(_forward_fixture())
    print("PASS synthetic CPU checks including strict replay diagnostics, batching, paired tables and figures")


if __name__ == "__main__":
    run()

"""CPU synthetic mathematics and small preparation fixtures, never a native GPU gate."""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from .common import (PACKAGE, ROOT, PROTOCOL_PATH, StopError, budget, csv_rows, digest,
                     json_new, new_directory, protocol, read_json, require, sha, source_snapshot)


def expect_stop(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except (StopError, ValueError, OSError):
        return
    raise AssertionError("A deliberately invalid contract did not STOP")


def synthetic_model(classes, concepts, dtype):
    import torch

    class Fixture(torch.nn.Module):
        """Small synthetic upstream graph, with the real 32-D block/head geometry."""
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Linear(6, 8)
            self.context = torch.nn.Linear(8, concepts * 64)
            self.probability = torch.nn.Linear(64, 1)
            self.head = torch.nn.Linear(concepts * 32, classes)

        def forward(self, x):
            context = torch.nn.functional.leaky_relu(self.context(self.adapter(x))).reshape(-1, concepts, 64)
            ep, en = context[..., :32], context[..., 32:]
            p = self.probability(context).squeeze(-1).sigmoid()
            z = p[..., None] * ep + (1 - p[..., None]) * en
            return dict(positive=ep, negative=en, p=p, z=z, logits=self.head(z.flatten(1)))

    return Fixture().to(device="cpu", dtype=dtype)


def math_fixture(classes=50, concepts=85, dtype=None):
    import torch
    dtype = torch.float64 if dtype is None else dtype
    torch.manual_seed(851703)
    model = synthetic_model(classes, concepts, dtype)
    n = 6
    outputs = model(torch.randn(2 * n, 6, dtype=dtype))
    y = torch.arange(n, dtype=torch.int64)
    legal = torch.tensor([True, True, False, True, False, True])
    states = torch.randint(0, 2, (classes, concepts), dtype=torch.int64)
    states[0], states[1] = 0, 1
    reliable = torch.ones_like(states, dtype=torch.bool)
    reliable[-1, :3] = False
    attribute = dict(states=states, reliable=reliable)
    targets = torch.full((n, concepts), float("nan"), dtype=dtype)
    targets[legal] = states[y[legal]].to(dtype)
    return model, outputs, y, targets, legal, attribute


def check_math(dtype):
    import torch
    from .objective import analytical_context_gradient, base_terms, evidence, extra_loss
    model, outputs, y, targets, legal, attr = math_fixture(dtype=dtype)
    initial_parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    n = len(y)
    atol, rtol = ((1e-11, 1e-10) if dtype == torch.float64 else (2e-6, 1e-5))
    checks = {}
    require(outputs["z"].shape == (2 * n, 85, 32) and outputs["logits"].shape == (2 * n, 50)
            and model.head.weight.shape == (50, 2720), "AwA2 fixture native dimensions incorrect")
    teacher = torch.randn_like(outputs["logits"]).detach()
    bases = []
    for arm in ("B", "C", "D", "M"):
        before = torch.random.get_rng_state().clone()
        terms = base_terms(outputs, teacher, y, targets, legal)
        aux, bundle = extra_loss(arm, model.head, outputs, y, targets, legal, attr)
        require(torch.equal(before, torch.random.get_rng_state()), "Objective changed RNG/schedule")
        bases.append(terms)
        require(bool(torch.isfinite(terms["total"] + .1 * aux)), "Nonfinite combined loss")
        if bundle is None:
            continue
        key = ("positive", "negative", "p", "z", "logits")
        wrt = [outputs[k] for k in key] + [model.head.weight, model.head.bias,
                                          model.probability.weight, model.probability.bias,
                                          model.context.weight, model.adapter.weight]
        actual = torch.autograd.grad(aux, wrt, retain_graph=True, allow_unused=True)
        expected = torch.zeros_like(outputs["positive"])
        expected[:n] = analytical_context_gradient(bundle)
        torch.testing.assert_close(actual[0], expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual[1], -expected, atol=atol, rtol=rtol)
        require(all(g is None for g in actual[2:9]), "Auxiliary graph directly reaches p/z/logits/head/probability")
        require(all(g is not None and bool(torch.isfinite(g).all()) and bool(g.abs().sum() > 0)
                    for g in actual[9:]), "Synthetic context/upstream route is missing")
        require(bool((actual[0][n:] == 0).all()) and bool((actual[0][:n][~legal] == 0).all()), "Secondary/U auxiliary gradient leak")
        require(bool((bundle["mask"] == (bundle["mask"] & legal[:, None, None])).all()), "Illegal auxiliary location")
        mask, rivals, t = bundle["mask"], bundle["rivals"], bundle["t"]
        require(bool((rivals != y[:, None]).all()) and not rivals.requires_grad and not bundle["v"].requires_grad, "Rival/head detach failure")
        states = attr["states"]
        for j in range(rivals.shape[1]):
            chosen = mask[:, j]
            expected_t = states[y] - states[rivals[:, j]]
            torch.testing.assert_close(t[:, j], expected_t.to(dtype), atol=0, rtol=0)
            require(bool((expected_t[chosen].abs() == 1).all()), "Wrong polarity or non-opposite attributes")
        # Conditional d(task margin)/dp, holding contexts/head/rivals fixed.
        ip = outputs["p"][:n].detach().clone().requires_grad_(True)
        z = ip[..., None] * outputs["positive"][:n].detach() + (1 - ip[..., None]) * outputs["negative"][:n].detach()
        logits = torch.nn.functional.linear(z.flatten(1), model.head.weight.detach(), model.head.bias.detach())
        indices = torch.arange(n)
        derivative_error = 0.
        for j in range(rivals.shape[1]):
            derivative, = torch.autograd.grad((logits[indices, y] - logits[indices, rivals[:, j]]).sum(), ip, retain_graph=True)
            torch.testing.assert_close(derivative, bundle["q"][:, j].detach(), atol=atol, rtol=rtol)
            derivative_error = max(derivative_error, float((derivative - bundle["q"][:, j].detach()).abs().max()))
        grad_error = float((actual[0] - expected).abs().max())
        checks[arm] = dict(valid_triples=bundle["count"], unique_slots=bundle["unique_slots"],
                           positive_t=int((mask & (t == 1)).sum()), negative_t=int((mask & (t == -1)).sum()),
                           context_analytic_max_abs_error=grad_error, conditional_margin_max_abs_error=derivative_error,
                           auxiliary_context_norm=float(actual[0].norm()),
                           scaled_auxiliary_context_norm=.1 * float(actual[0].norm()),
                           direct_head_probability_p_z_logits_gradients_absent=True)
        # No legal positions must be a differentiable, finite zero.
        empty_targets = torch.full_like(targets, float("nan"))
        empty = evidence(model.head, outputs, y, empty_targets, torch.zeros_like(legal), attr, rivals.shape[1])
        require(empty["count"] == 0 and empty["loss"].item() == 0, "Empty-mask zero changed")
        eg, = torch.autograd.grad(empty["loss"], outputs["positive"], retain_graph=True)
        require(bool((eg == 0).all()), "Empty mask received nonzero gradients")
        # Missing/unreliable/equal attribute/discordant target slots must be excluded.
        neutral = dict(states=torch.zeros_like(states), reliable=torch.ones_like(attr["reliable"]))
        neutral_targets = torch.full_like(targets, float("nan"))
        neutral_targets[legal] = 0
        require(evidence(model.head, outputs, y, neutral_targets, legal, neutral, rivals.shape[1])["count"] == 0,
                "Equal class states created false supervision")
        unreliable = dict(states=states, reliable=torch.zeros_like(attr["reliable"]))
        require(evidence(model.head, outputs, y, targets, legal, unreliable, rivals.shape[1])["count"] == 0,
                "Unreliable attributes created false supervision")
        discordant = targets.clone()
        discordant[legal] = 1 - discordant[legal]
        require(evidence(model.head, outputs, y, discordant, legal, attr, rivals.shape[1])["count"] == 0,
                "Target/reference disagreement was supervised")
        if dtype == torch.float64:
            # Numerical finite difference on both polarities, not a full expensive gradcheck.
            plus, minus = outputs["positive"].detach().clone(), outputs["negative"].detach().clone()
            finite_errors = []
            for image, concept in bundle["unique_mask"].nonzero()[:4].tolist():
                epsilon = 1e-5
                values = []
                for sign in (1, -1):
                    changed = plus.clone()
                    changed[image, concept, 0] += sign * epsilon
                    values.append(evidence(model.head, dict(outputs, positive=changed, negative=minus),
                                           y, targets, legal, attr, rivals.shape[1])["loss"])
                numerical = (values[0] - values[1]) / (2 * epsilon)
                error = abs(float(numerical) - float(expected[image, concept, 0]))
                require(error < 2e-10, "Numerical context gradient mismatch")
                finite_errors.append(error)
            checks[arm]["finite_difference_max_abs_error"] = max(finite_errors)
    for terms in bases[1:]:
        for name in bases[0]:
            torch.testing.assert_close(terms[name], bases[0][name], atol=0, rtol=0)
    # Detachment is auxiliary-only: base CE/KL/BCE still train head/probability.
    base_grad = torch.autograd.grad(bases[0]["total"], [model.head.weight, model.probability.weight], retain_graph=True)
    require(all(bool(g.abs().sum() > 0) for g in base_grad), "Base head/probability gradients were detached")
    poison = targets.clone()
    poison[~legal] = 1
    expect_stop(evidence, model.head, outputs, y, poison, legal, attr)
    tie = dict(outputs, logits=torch.zeros_like(outputs["logits"]))
    selected = evidence(model.head, tie, y, targets, legal, attr, 3)["rivals"]
    expected_ties = torch.tensor([[c for c in range(50) if c != label][:3] for label in y.tolist()])
    require(torch.equal(selected, expected_ties), "Class-ID tie ordering changed")
    require(all(torch.equal(value.detach(), initial_parameters[name]) and value.grad is None
                for name, value in model.named_parameters()), "Mathematical probes changed parameters or accumulated gradients")
    return dict(status="PASS_SYNTHETIC_ONLY", dtype=str(dtype), dimensions=[50, 85, 32, 2720],
                arms=checks, identical_base_CE_KL_BCE=True, base_head_probability_gradients_present=True,
                unauthorized_U_targets_STOP=True, private_RNG_unchanged=True, tie_order_checked=True,
                optimizer_updates=0, synthetic_parameters_unchanged=True, native_model_constructed=False)


def check_cub_equivalence():
    """Read existing formulas by import, without invoking their data/config code."""
    import torch
    from types import SimpleNamespace
    from c3t.method import extra_loss as old_top1
    from multi_competitor_c3t.objective import evidence as old_top3
    from .objective import evidence, extra_loss
    model, outputs, y, targets, legal, attr = math_fixture(200, 112)
    core = SimpleNamespace(c2y_model=torch.nn.Sequential(model.head))
    legacy_model = SimpleNamespace(core=core)
    result = {}
    for arm in ("C", "D"):
        new_loss, new = extra_loss(arm, model.head, outputs, y, targets, legal, attr)
        old_loss, old = old_top1(arm, legacy_model, outputs, y, targets, legal, attr)
        torch.testing.assert_close(new_loss, old_loss, atol=0, rtol=0)
        if arm == "D":
            require(torch.equal(new["mask"][:, 0], old["mask"]) and torch.equal(new["rivals"][:, 0], old["rival"]), "CUB Top1 mask/rival changed")
            torch.testing.assert_close(new["q"][:, 0], old["q"], atol=0, rtol=0)
        result[arm] = dict(loss_error=float(abs(new_loss - old_loss).detach()), exact=True)
    current = evidence(model.head, outputs, y, targets, legal, attr, 3)
    previous = old_top3(legacy_model, outputs, y, targets, legal, attr, k=3)
    torch.testing.assert_close(current["loss"], previous["M"], atol=0, rtol=0)
    for name in ("mask", "rivals", "q", "t"):
        require(torch.equal(current[name], previous[name]), f"CUB Top3 {name} changed")
    result["M"] = dict(loss_error=float(abs(current["loss"] - previous["M"]).detach()), exact=True)
    return dict(status="PASS_SYNTHETIC_CUB_REFERENCE_EQUIVALENCE", arms=result,
                original_config_functions_called=False, original_data_checkpoints_opened=False)


def check_preparation():
    from PIL import Image
    from .labels import load_train_only, train_contract
    from .prepare import (build, fixed_split, labeled_attributes, metadata,
                          validate_manifest_rows, verify)
    with tempfile.TemporaryDirectory(prefix="awa2_cpu_fixture_") as directory:
        root = Path(directory) / "Animals_with_Attributes2"
        root.mkdir()
        classes = [f"animal_{c:02d}" for c in range(50)]
        concepts = [f"predicate_{k:02d}" for k in range(85)]
        (root / "classes.txt").write_text("\n".join(f"{i+1}\t{v}" for i, v in enumerate(classes)) + "\n")
        (root / "predicates.txt").write_text("\n".join(f"{i+1}\t{v}" for i, v in enumerate(concepts)) + "\n")
        states = [[(c + k) % 2 for k in range(85)] for c in range(50)]
        (root / "predicate-matrix-binary.txt").write_text("\n".join(" ".join(map(str, row)) for row in states) + "\n")
        for name in ("predicate-matrix-continuous.txt", "README-attributes.txt", "README-images.txt", "trainclasses.txt", "testclasses.txt"):
            (root / name).write_text("SYNTHETIC FIXTURE ONLY\n")
        for c, name in enumerate(classes):
            folder = root / "JPEGImages" / name
            folder.mkdir(parents=True)
            for image in range(12):
                raw = bytes.fromhex(digest([c, image])) * 24
                Image.frombytes("RGB", (16, 16), raw).save(folder / f"image_{image:02d}.jpg", format="JPEG", quality=95)
        # An exact duplicate in one class must be preserved, grouped and never double-labeled.
        duplicate = root / "JPEGImages" / classes[0] / "duplicate.jpg"
        duplicate.write_bytes((duplicate.parent / "image_00.jpg").read_bytes())
        out = Path(directory) / "prepared"
        audit = build(root, out, fixture_images=601, check_resources=False)
        verify(root, out, fixture_images=601, check_resources=False)
        require(read_json(out / "duplicates.json")["duplicate_groups"] == 1, "Fixture duplicate grouping failed")
        rows = sum([csv_rows(out / (split + ".csv")) for split in ("TRAIN", "VAL", "TEST")], [])
        normalized = [{**r, **{key: int(r[key]) for key in ("class_id", "official_class_id", "width", "height", "concept_labeled")}}
                      for r in rows]
        again, _ = fixed_split(list(reversed(normalized)))
        require(again == sorted(normalized, key=lambda r: r["image_id"]), "Split depends on source enumeration/order")
        contract = load_train_only(out)
        import numpy as np
        require(np.isnan(contract["targets"][~contract["legal"]]).all()
                and np.array_equal(contract["states"], states), "TRAIN-only contract failed")
        lrows = csv_rows(out / "TRAIN_L_concepts.csv")
        bad = [dict(r) for r in lrows]
        bad[0]["image_id"] = next(r["image_id"] for r in rows if r["split"] == "VAL")
        expect_stop(train_contract, csv_rows(out / "TRAIN.csv"), bad)
        crossed = [dict(r) for r in normalized]
        crossed[0]["file_sha256"] = next(r["file_sha256"] for r in normalized if r["class_id"] != crossed[0]["class_id"])
        expect_stop(fixed_split, crossed)
        overlap = [dict(r) for r in normalized]
        overlap[0]["pixel_sha256"] = next(r["pixel_sha256"] for r in normalized if r["split"] != overlap[0]["split"])
        expect_stop(validate_manifest_rows, overlap)
        expect_stop(build, root, out, fixture_images=601, check_resources=False)
        changed = out / "TRAIN_L_concepts.csv"
        changed.write_bytes(changed.read_bytes() + b"\n")
        expect_stop(verify, root, out, fixture_images=601, check_resources=False)
        # Corpus mutation must also fail re-verification, separately from manifest tampering.
        out2 = Path(directory) / "prepared2"
        build(root, out2, fixture_images=601, check_resources=False)
        Image.new("RGB", (9, 9), (1, 2, 3)).save(duplicate, format="JPEG")
        expect_stop(verify, root, out2, fixture_images=601, check_resources=False)
        broken = root / "predicate-matrix-binary.txt"
        broken.write_text(broken.read_text().replace("0", "0.5", 1))
        expect_stop(metadata, root, expected_images=601, verify_identity=False)
    actual_budget = budget(29800)
    require(actual_budget["finetune_updates_per_model"] == 9320
            and actual_budget["stagea_updates"] == 46500, "Epoch/update arithmetic failed")
    return dict(status="PASS_TINY_SYNTHETIC_IMAGES_ONLY", synthetic_images=601, labeled_images=150,
                deterministic_group_split=True, exact_duplicates_grouped=True,
                cross_class_duplicate_STOP=True, cross_split_hash_STOP=True,
                label_permission_STOP=True, modified_manifest_STOP=True, modified_corpus_STOP=True,
                invalid_binary_attribute_STOP=True, existing_output_STOP=True,
                real_AwA2_images_opened=0, real_resource_files_loaded=0,
                example_budget_not_real_data=actual_budget)


def check_statistics():
    from .statistics import METRICS, summary_rows
    rows = [dict(seed=seed, arm=arm, **{m: 60 + seed + offset * (seed - 1) for m in METRICS})
            for seed in range(4) for offset, arm in enumerate(("B", "C", "D", "M"))]
    grouped, paired, delta = summary_rows(rows)
    d = next(r for r in delta if r["comparison"] == "D-B" and r["metric"] == "overall_accuracy")
    require(d["mean_delta_pp"] == 1 and math.isclose(d["sample_sd_delta_pp"], math.sqrt(20 / 3)), "Paired sample SD arithmetic changed")
    require(any(r["delta_pp"] < 0 for r in paired), "Unfavorable synthetic seed was dropped")
    expect_stop(summary_rows, rows[:-1])
    expect_stop(summary_rows, [*rows[:-1], rows[0]])
    return dict(status="PASS_SYNTHETIC_STATISTICS_ONLY", ddof=1, all_16_required=True,
                negative_differences_retained=True, actual_results_read=False)


@contextmanager
def no_model_io(torch):
    """Catch accidental checkpoint loading during the CPU test, including legacy imports."""
    def denied(*args, **kwargs):
        raise StopError("CPU smoke must not load checkpoints or visual models")
    targets = [(torch, "load"), (torch.hub, "load"), (torch.hub, "download_url_to_file"),
               (torch.hub, "load_state_dict_from_url"), (torch.cuda, "init"),
               (torch.cuda, "_lazy_init"), (torch.Tensor, "cuda"), (torch.nn.Module, "cuda")]
    previous = [(owner, key, getattr(owner, key)) for owner, key in targets]
    for owner, key in targets:
        setattr(owner, key, denied)
    active = [True]
    temporary_root = Path(tempfile.gettempdir()).resolve()

    def audit(event, args):
        if active[0] and event == "open" and args and isinstance(args[0], (str, bytes, Path)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.suffix.lower() in (".pt", ".pth", ".ckpt", ".pkl", ".npz", ".jpg", ".jpeg"):
                require(path.is_relative_to(temporary_root), "CPU synthetic guard blocked real image/checkpoint: " + str(path))

    sys.addaudithook(audit)
    try:
        yield
    finally:
        active[0] = False
        for owner, key, value in previous:
            setattr(owner, key, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PACKAGE / "checks" / ("cpu_" + str(time.time_ns())))
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Run CPU preflight with CUDA_VISIBLE_DEVICES='' explicitly")
    # Static parsing covers all new modules, without importing vision/model factories.
    for path in PACKAGE.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = new_directory(args.out)
    try:
        import torch
        require(not torch.cuda.is_initialized(), "CUDA was initialized before CPU preflight")
        torch.set_num_threads(1)
        with no_model_io(torch):
            from .diagnose import self_test as duplicate_diagnostic_test
            checks = dict(math_float64=check_math(torch.float64), math_float32=check_math(torch.float32),
                          CUB_formula_equivalence=check_cub_equivalence(), preparation=check_preparation(),
                          statistics=check_statistics(), duplicate_diagnostics=duplicate_diagnostic_test())
        require(not torch.cuda.is_initialized(), "CPU preflight initialized CUDA")
        report = dict(status="PASS_CPU_SYNTHETIC_ONLY", protocol=protocol()["protocol"],
                      protocol_sha256=sha(PROTOCOL_PATH), checks=checks, optimizer_updates=0,
                      GPU_used=False, visual_models_loaded=False, real_AwA2_images_opened=0,
                      real_AwA2_predictions_or_metrics_generated=False,
                      native_preflight_status="NOT_IMPLEMENTED_NOT_EXECUTED",
                      StageA_permission_native_gate="PENDING", feature_cache_identity_gate="PENDING",
                      formal_training_ready=False, source_sha256=source_snapshot(),
                      python=sys.version, torch_version=torch.__version__)
        json_new(out / "CPU_REPORT.json", report)
    except BaseException as error:
        import traceback
        json_new(out / "FAILED.json", dict(status="FAIL_STOPPED", error=repr(error), traceback=traceback.format_exc(),
                                           formal_training_ready=False))
        raise
    print("AWA2_CPU_SYNTHETIC_PASS; native/StageA/training NOT READY", out, flush=True)


if __name__ == "__main__":
    main()

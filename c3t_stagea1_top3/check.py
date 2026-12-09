"""Owner-run zero-update algebra and native gates. Nothing runs on import."""
import sys
sys.dont_write_bytecode = True
import argparse
from unittest.mock import patch
from .common import (ROOT, PROTOCOL, setup, Guard, prepare, register, require, read_json, sha,
    stable_json, owner_device, make_student1, scope_and_optimizer, forward, fail)


def algebra(out):
    from multi_competitor_c3t import check as historical
    plan = read_json(ROOT / "multi_competitor_c3t/protocol.json")
    # Only the receipt source-map supplier changes; every numerical fixture and check is original.
    with patch.object(historical, "sources", lambda _: read_json(out / "RUN.json")["source_sha256"]):
        result = historical.algebra(plan)
    stable_json(out / "ALGEBRA_PASS.json", dict(status="PASS", protocol=PROTOCOL, optimizer_updates=0,
        historical_result=result, RUN_sha256=sha(out / "RUN.json"), VAL_opened=False, TEST_opened=False))
    print("ALGEBRA_PASS zero updates; no real model/VAL/TEST", out, flush=True)


def native(c, out, data, guard, device_name):
    import torch
    from concept_consistent_reweight.native import restore_clean, check_original_path
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.audit import state_sha, verify_state, tensor_sha
    from c3t.method import extra_loss as top1_loss, grad_groups
    from multi_competitor_c3t.check import original_equivalence
    from multi_competitor_c3t.objective import route_gate, gradient_probe
    from rced.method import environment
    source, rows, labels, legal, targets, _, cache, schedule, attr, meta, baseline, receipts = data
    alg = read_json(out / "ALGEBRA_PASS.json")
    require(alg["status"] == "PASS" and alg["RUN_sha256"] == sha(out / "RUN.json"), "unchanged algebra gate required")
    device = owner_device(device_name, 0)
    require(environment(device) == meta["expected_environment"], "not original D backend")
    teacher, original = restore_clean(c, source, 1, device)
    configure_numeric(0)
    model, initial = make_student1(c, source, device)
    named, _, _, optimizer = scope_and_optimizer(model, c, baseline)
    require(state_sha(initial) == baseline["initial_state_sha256"], "not D initial native state")
    student_before, teacher_before = state_sha(model.state_dict()), state_sha(teacher.state_dict())
    dataset = TrainViews(rows, labels, legal, targets, c, 0)
    batch = next(iter(training_loader(dataset, schedule[0], 1, c)))
    require(bool(batch["L"].any()) and bool((~batch["L"]).any()), "fixed first TRAIN batch needs L and U; do not replace it")
    tensors = tuple(torch.from_numpy(cache[key]).to(device) for key in ("primary", "flipped"))
    attrs = {key: torch.from_numpy(value).to(device) for key, value in attr.items()}
    values = forward(c, model, teacher, batch, tensors, attrs, device)
    outputs = values["outputs"]
    tp, tz, tl = values["teacher"]
    torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
    torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
    torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)), outputs["logits"], atol=0, rtol=0)
    require(torch.equal(outputs["logits"].argmax(1), tl.argmax(1)), "initial predictions differ")
    replay = check_original_path(teacher, values["images"], (tp, tz, tl), c)
    settings = read_json(ROOT / "multi_competitor_c3t/protocol.json")
    n = len(batch["index"])
    targets_gpu = batch["c"].to(device)
    equivalence = original_equivalence(model, outputs, values["y"], targets_gpu, values["legal"], attrs, named, settings)
    bundle = values["bundle"]
    require(int(bundle["mask"][:, 1:].sum()) > 0 and bool((bundle["h"] > 1).any()), "fixed probe lacks added-rank evidence")
    route = route_gate(model, outputs, values["y"], bundle, named, "M")
    gradients = gradient_probe(values["base"], bundle, named, .1)
    require(gradients["group_norms"]["M"]["context"] > 0 and any(gradients["effective_ranks"][1:]),
            "no effective multiple-competitor Context gradient")
    bce = torch.nn.functional.binary_cross_entropy(outputs["p"][:n][values["legal"]], targets_gpu[values["legal"]])
    gp, = torch.autograd.grad(bce, outputs["p"], retain_graph=True)
    require((gp[n:] == 0).all() and (gp[:n][~values["legal"]] == 0).all(), "base BCE permission leak")
    old, _ = top1_loss("D", model, outputs, values["y"], targets_gpu, values["legal"], attrs)
    old_total = values["base"] + .1 * old
    total_grads = torch.autograd.grad(old_total, [value for _, value in named], retain_graph=True, allow_unused=True)
    norms, _ = grad_groups(named, total_grads)
    expected = receipts[0]
    for key, actual in {**values["terms"], "loss": float(old_total.detach()), "auxiliary_loss": float(old.detach())}.items():
        torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), torch.tensor(float(expected[key]), dtype=torch.float64),
                                   atol=1e-6, rtol=1e-5)
    for group, value in norms.items():
        torch.testing.assert_close(torch.tensor(value, dtype=torch.float64),
            torch.tensor(float(expected[group + "_gradient"]), dtype=torch.float64), atol=1e-6, rtol=1e-5)
    require(tensor_sha(batch["primary"]) == expected["primary_pixels_sha256"]
        and tensor_sha(batch["secondary"]) == expected["secondary_pixels_sha256"]
        and tensor_sha(values["hD"]) == expected["DINO_actual_two_view_features_sha256"], "D first-batch inputs differ")
    actual_grads = torch.autograd.grad(values["loss"], [value for _, value in named], retain_graph=True, allow_unused=True)
    require(all(value is not None and torch.isfinite(value).all() for value in actual_grads), "nonfinite/missing total M gradient")
    require(all(value.grad is None for value in model.parameters()), "technical VJP contaminated .grad")
    require(state_sha(model.state_dict()) == student_before and state_sha(teacher.state_dict()) == teacher_before,
            "zero-update check changed weights/BN")
    verify_state(model.core, original)
    verify_state(teacher, original)
    guard.clean()
    stable_json(out / "TECHNICAL_PASS.json", dict(status="PASS", protocol=PROTOCOL, optimizer_updates=0,
        RUN_sha256=sha(out / "RUN.json"), PREFLIGHT_sha256=sha(out / "PREFLIGHT_PASS.json"),
        algebra_sha256=sha(out / "ALGEBRA_PASS.json"), initial_state_sha256=state_sha(initial),
        K1_and_duplication=equivalence, M_route=route, gradients=gradients, original_path_max_error=replay,
        original_D_first_batch_loss_and_gradient_replay=True, performance_metrics_computed=False,
        frozen_weights_and_BN_unchanged=True, VAL_opened=False, TEST_opened=False))
    del optimizer, model, teacher, tensors
    torch.cuda.empty_cache()
    print("NATIVE_TECHNICAL_PASS optimizer_updates=0; training remains a separate owner command", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("algebra", "native"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, old, c, reference, out = setup()
    guard = Guard(old, c, out, p, reference)
    try:
        require(not (out / "FAIL_LOCK.json").exists(), "failure lock present")
        data = prepare(p, old, c, reference, out, guard)
        if args.stage == "algebra":
            algebra(out)
        elif (out / "TECHNICAL_PASS.json").exists():
            from .common import verify_gate
            verify_gate(out)
            print("REUSE_TECHNICAL_PASS additional_forwards=0", out, flush=True)
        else:
            native(c, out, data, guard, args.device)
        register(p, old, c, reference, out)
        guard.clean()
    except BaseException as error:
        fail(out, "check", error)
        raise


if __name__ == "__main__":
    main()

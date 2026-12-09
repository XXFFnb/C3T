"""Owner-only technical checks; zero optimizer updates, no VAL/TEST."""
from .common import (ROOT, PROTOCOL, ARMS, MATCH_FIELDS, require, read_json, sha, json_new,
                     owner_device, make_student1, scope_and_optimizer, verify_gate)


def algebra(out):
    import torch
    from unittest.mock import patch
    from rced.method import kd_loss
    from multi_competitor_c3t import check as historical
    with patch.object(historical, "sources", lambda _: read_json(out / "RUN.json")["source_sha256"]):
        inherited = historical.algebra(read_json(ROOT / "multi_competitor_c3t/protocol.json"))
    s = torch.tensor([[2., -1., .5], [-.4, 1.2, .3], [1., 0., -2.], [.7, -.8, 1.]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[.1, 2., -.7], [1.5, -.3, .4], [-.2, 1.8, .2], [1., .1, -.5]], dtype=torch.float64, requires_grad=True)
    loss = kd_loss(s, t, 2)
    gradient, teacher_gradient = torch.autograd.grad(loss, (s, t), retain_graph=True, allow_unused=True)
    analytical = 2 * (torch.softmax(s / 2, -1) - torch.softmax(t.detach() / 2, -1)) / len(s)
    torch.testing.assert_close(gradient, analytical, atol=1e-12, rtol=1e-12)
    require(teacher_gradient is None, "teacher was not detached")
    view_mean = (kd_loss(s[:2], t[:2], 2) + kd_loss(s[2:], t[2:], 2)) / 2
    repeated = kd_loss(s.repeat(2, 1), t.repeat(2, 1), 2)
    for value in (view_mean, repeated):
        torch.testing.assert_close(value, loss, atol=1e-12, rtol=1e-12)
        actual, = torch.autograd.grad(value, s, retain_graph=True)
        torch.testing.assert_close(actual, gradient, atol=1e-12, rtol=1e-12)
    zero = kd_loss(s, s.detach(), 2)
    zero_gradient, = torch.autograd.grad(zero, s)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-12, rtol=0)
    torch.testing.assert_close(zero_gradient, torch.zeros_like(s), atol=1e-12, rtol=0)
    extreme = torch.tensor([[10000., -10000., 0.]], dtype=torch.float64, requires_grad=True)
    stable = kd_loss(extreme, -extreme.detach(), 2)
    stable_gradient, = torch.autograd.grad(stable, extreme)
    require(torch.isfinite(stable) and torch.isfinite(stable_gradient).all(), "unstable extreme-logit KL")
    return dict(inherited_Top3=inherited, KD_direction_T_squared_reduction_and_derivative="PASS",
        teacher_detached=True, two_view_mean=True, duplication_invariant=True, extreme_logits_finite=True)


def execute(p, c, out, data, guard, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.native import restore_clean, check_original_path, base_objective, assert_frozen_modes
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state, array_sha, tensor_sha
    from c3t.method import grad_groups
    from multi_competitor_c3t.check import original_equivalence
    from rced.method import environment, rng_sha, kd_loss
    from .teacher import make_targets, load_targets
    from .method import forward, gradient_audit
    if (out / "TECHNICAL_PASS.json").exists():
        verify_gate(out)
        load_targets(out, data)
        guard.clean()
        print("REUSE_UNCHANGED_TECHNICAL_PASS additional_model_forwards=0", out, flush=True)
        return
    require(not any((out / arm).exists() for arm in ARMS), "training outputs exist before technical certification")
    algebra_result = algebra(out)
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "historical numerical environment differs")
    target_arrays, probe = make_targets(p, c, out, data, device, guard)
    teacher, original = restore_clean(c, data["source"], 1, device)
    probe_before, teacher_before = state_sha(probe.state_dict()), state_sha(teacher.state_dict())
    features = tuple(torch.from_numpy(data["cache"][key]).to(device) for key in ("primary", "flipped"))
    targets = tuple(torch.from_numpy(target_arrays[key]).to(device) for key in ("primary", "flipped"))
    attrs = {key: torch.from_numpy(value).to(device) for key, value in data["attrs"].items()}
    checks = []
    for arm in ARMS:
        configure_numeric(0)
        model, initial = make_student1(c, data["source"], device)
        named, _, scope_sha, optimizer = scope_and_optimizer(model, c, data["baseline"])
        before = state_sha(model.state_dict())
        require(state_sha(initial) == data["baseline"]["initial_state_sha256"], "wrong native initialization")
        dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, 0)
        batch = next(iter(training_loader(dataset, data["schedule"][0], 1, c)))
        require(bool(batch["L"].any()) and bool((~batch["L"]).any()), "certified first FT batch lacks L/U; stop for review")
        before_rng = rng_sha(device)
        values = forward(arm, c, model, teacher, batch, features, targets, attrs, device)
        outputs, n = values["outputs"], len(batch["index"])
        tp, tz, tl = values["teacher"]
        torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
        torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
        torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)), outputs["logits"], atol=0, rtol=0)
        require(torch.equal(outputs["logits"].argmax(1), tl.argmax(1)), "zero adapter changed StageA1 decisions")
        with torch.no_grad():
            replay = check_original_path(teacher, values["images"], (tp, tz, tl), c)
            live = probe(values["hD"])
        torch.testing.assert_close(values["external_logits"], live, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
        index = batch["index"].to(device)
        flags = values["flips"].to(device)
        torch.testing.assert_close(values["external_logits"][:n], targets[0][index], atol=0, rtol=0)
        torch.testing.assert_close(values["external_logits"][n:], torch.where(flags[:, None], targets[1][index], targets[0][index]), atol=0, rtol=0)
        analytical = 2 * (torch.softmax(outputs["logits"] / 2, -1) - torch.softmax(values["external_logits"] / 2, -1)) / (2 * n)
        kd_logit_grad, = torch.autograd.grad(values["kd"], outputs["logits"], retain_graph=True)
        torch.testing.assert_close(kd_logit_grad, analytical, atol=1e-7, rtol=1e-5)
        view_mean = (kd_loss(outputs["logits"][:n], live[:n], 2) + kd_loss(outputs["logits"][n:], live[n:], 2)) / 2
        torch.testing.assert_close(values["kd"], view_mean, atol=1e-6, rtol=1e-5)
        equivalent = original_equivalence(model, outputs, values["y"], batch["c"].to(device), values["legal"], attrs,
                                         named, read_json(ROOT / "multi_competitor_c3t/protocol.json"))
        # BCE must be independent of arbitrary/NaN U values, without ever extracting actual U GT.
        grads_before = torch.autograd.grad(values["base"], [v for _, v in named], retain_graph=True, allow_unused=True)
        for poison in (0., 1., float("nan")):
            synthetic_targets = batch["c"].to(device).clone()
            synthetic_targets[~values["legal"]] = poison
            poisoned_base, _, _ = base_objective(outputs["p"], outputs["logits"], tl, values["y"], synthetic_targets,
                values["legal"], torch.ones(n, device=device), c)
            torch.testing.assert_close(poisoned_base, values["base"], atol=0, rtol=0)
            changed = torch.autograd.grad(poisoned_base, [v for _, v in named], retain_graph=True, allow_unused=True)
            for a, b in zip(changed, grads_before):
                require((a is None) == (b is None), "U poison changed gradient dependency")
                if a is not None:
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
        require(not values["bundle"]["mask"][~values["legal"]].any(), "Top3 supervision escaped TRAIN-L")
        route = gradient_audit(model, values, named, arm, require_effective=True)
        old_total = values["base"] + (.1 * values["c3t"] if arm == "C3T_KD" else 0.)
        old_grad = torch.autograd.grad(old_total, [v for _, v in named], retain_graph=True, allow_unused=True)
        norms, _ = grad_groups(named, old_grad)
        reference = data["reference_receipts"]["M" if arm == "C3T_KD" else "B"][0]
        for key, actual in {**values["terms"], "loss": float(old_total.detach())}.items():
            torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), torch.tensor(float(reference[key]), dtype=torch.float64), atol=1e-6, rtol=1e-5)
        for group, actual in norms.items():
            torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), torch.tensor(float(reference[group + "_gradient"]), dtype=torch.float64), atol=1e-6, rtol=1e-5)
        match = dict(epoch=1, step=1, global_step=1, images=n, L_images=int(batch["L"].sum()),
            flipped_secondary_images=int(values["flips"].sum()), indices_sha256=array_sha(batch["index"].numpy()),
            view_seeds_sha256=array_sha(batch["view_seeds"].numpy()), primary_pixels_sha256=tensor_sha(batch["primary"]),
            secondary_pixels_sha256=tensor_sha(batch["secondary"]), flip_mask_sha256=tensor_sha(values["flips"]),
            DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]), rng_before_sha256=before_rng, rng_after_sha256=rng_sha(device))
        require(all(str(match[k]) == reference[k] for k in MATCH_FIELDS), "technical inputs/RNG differ from historical endpoint")
        total_grad = torch.autograd.grad(values["loss"], [v for _, v in named], retain_graph=True, allow_unused=True)
        require(all(v is not None and torch.isfinite(v).all() for v in total_grad), "missing/nonfinite total gradient")
        require(all(v.grad is None for v in model.parameters()) and not optimizer.state, "technical check accumulated grads/optimizer steps")
        require(state_sha(model.state_dict()) == before and state_sha(teacher.state_dict()) == teacher_before
            and state_sha(probe.state_dict()) == probe_before, "technical checks changed parameters/BN")
        verify_state(model.core, original)
        assert_frozen_modes(teacher, teacher=True)
        require(all(not v.requires_grad and v.grad is None for v in probe.parameters()), "external teacher gradient")
        checks.append(dict(arm=arm, initial_full_student_state_sha256=before, initial_state_sha256=state_sha(initial),
            scope_sha256=scope_sha, original_path_error=replay, old_loss_and_gradient_replayed=True,
            K1_equivalence=equivalent, gradients=route, actual_teacher_view_targets_matched=True, U_poison_invariant=True))
        del values, outputs, model, named, optimizer, total_grad, old_grad, grads_before, changed, route
    require(checks[0]["initial_full_student_state_sha256"] == checks[1]["initial_full_student_state_sha256"], "new arms initialized differently")
    guard.clean()
    json_new(out / "TECHNICAL_PASS.json", dict(status="PASS", protocol=PROTOCOL, optimizer_updates=0,
        RUN_sha256=sha(out / "RUN.json"), preflight_sha256=sha(out / "PREFLIGHT_PASS.json"),
        targets_audit_sha256=sha(out / "TEACHER_TARGETS_AUDIT.json"), targets_sha256=sha(out / "TRAIN_TEACHER_logits_two_views.npz"),
        algebra=algebra_result, checks=checks, initial_state_sha256=data["baseline"]["initial_state_sha256"],
        VAL_performance_metrics_computed=False, VAL_opened=False, TEST_opened=False))
    print("STRONG_KD_TECHNICAL_PASS optimizer_updates=0; formal training is a separate owner command", out, flush=True)

"""Fresh StageA0 TRAIN-only numerical certification; never copies the StageA1 PASS."""
from .common import (ROOT, PROTOCOL, ARMS, MATCH_FIELDS, require, read_json, json_new, sha, owner_device,
                     make_student, scope_and_optimizer, batch_match, verify_gate)


def execute(p, c, source, ref, out, data, guard, device_name):
    import torch
    from c3t_strong_teacher_kd.check import algebra
    from c3t_strong_teacher_kd.teacher import frozen_probe
    from concept_consistent_reweight.native import restore_clean, check_original_path, base_objective, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state
    from multi_competitor_c3t.check import original_equivalence
    from c3t.method import grad_groups
    from rced.method import environment, rng_sha, kd_loss
    from .method import forward, gradient_audit
    if (out / "TECHNICAL_PASS.json").exists():
        verify_gate(out, p); guard.clean()
        print("REUSE_CROSS_KD_STAGEA0_TECHNICAL_PASS extra_updates=0", out, flush=True)
        return
    require(not any((out / arm).exists() for arm in ARMS), "student outputs already exist before check")
    algebra_result = algebra(out)
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "numerical backend differs from original FT0")
    probe, rng_isolation = frozen_probe(p, c, device)
    probe_state = state_sha(probe.state_dict())
    teacher, original = restore_clean(c, source, 0, device)
    require(state_sha(original) == data["baseline"]["initial_state_sha256"], "wrong StageA0 native state")
    features = tuple(torch.from_numpy(data["cache"][k]).to(device) for k in ("primary", "flipped"))
    targets = tuple(torch.from_numpy(data["teacher_targets"][k]).to(device) for k in ("primary", "flipped"))
    attrs = {k: torch.from_numpy(v).to(device) for k, v in data["attrs"].items()}
    checks = []
    for arm in ARMS:
        configure_numeric(0)
        model, initial = make_student(c, source, device)
        named, _, scope_sha, optimizer = scope_and_optimizer(model, c, data["baseline"])
        before = state_sha(model.state_dict())
        dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, 0)
        batch = next(iter(training_loader(dataset, data["schedule"][0], 1, c)))
        require(bool(batch["L"].any()) and bool((~batch["L"]).any()), "certified FT0 first batch lacks L/U; stop")
        rng_before = rng_sha(device)
        values = forward(arm, c, model, teacher, batch, features, targets, attrs, device)
        outputs, n = values["outputs"], len(batch["index"])
        tp, tz, tl = values["teacher"]
        torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
        torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
        torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)), outputs["logits"], atol=0, rtol=0)
        require(torch.equal(outputs["logits"].argmax(1), tl.argmax(1)), "zero adapter changes StageA0 task decisions")
        with torch.no_grad():
            original_error = check_original_path(teacher, values["images"], (tp, tz, tl), c)
            actual_targets = probe(values["hD"])
        torch.testing.assert_close(actual_targets, values["external_logits"], atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
        index, flags = batch["index"].to(device), values["flips"].to(device)
        torch.testing.assert_close(values["external_logits"][:n], targets[0][index], atol=0, rtol=0)
        torch.testing.assert_close(values["external_logits"][n:], torch.where(flags[:, None], targets[1][index], targets[0][index]), atol=0, rtol=0)
        analytic = 2 * (torch.softmax(outputs["logits"] / 2, -1) - torch.softmax(values["external_logits"] / 2, -1)) / (2 * n)
        actual, = torch.autograd.grad(values["kd"], outputs["logits"], retain_graph=True)
        torch.testing.assert_close(actual, analytic, atol=1e-7, rtol=1e-5)
        mean_views = (kd_loss(outputs["logits"][:n], actual_targets[:n], 2) + kd_loss(outputs["logits"][n:], actual_targets[n:], 2)) / 2
        torch.testing.assert_close(values["kd"], mean_views, atol=1e-6, rtol=1e-5)
        equivalence = original_equivalence(model, outputs, values["y"], batch["c"].to(device), values["legal"], attrs, named,
                                           read_json(ROOT / "multi_competitor_c3t/protocol.json"))
        base_grad = torch.autograd.grad(values["base"], [v for _, v in named], retain_graph=True, allow_unused=True)
        for poison in (0., 1., float("nan")):
            synthetic = batch["c"].to(device).clone()
            synthetic[~values["legal"]] = poison
            poisoned, _, _ = base_objective(outputs["p"], outputs["logits"], tl, values["y"], synthetic, values["legal"], torch.ones(n, device=device), c)
            torch.testing.assert_close(poisoned, values["base"], atol=0, rtol=0)
            changed = torch.autograd.grad(poisoned, [v for _, v in named], retain_graph=True, allow_unused=True)
            for a, b in zip(base_grad, changed):
                require((a is None) == (b is None), "U poison changes dependency")
                if a is not None:
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
        require(not values["bundle"]["mask"][~values["legal"]].any(), "Top3 TRAIN-U leak")
        routes = gradient_audit(model, values, named, arm, require_effective=True)
        old_loss = values["base"] + (.1 * values["c3t"] if arm == "B" else 0.)
        old_grad = torch.autograd.grad(old_loss, [v for _, v in named], retain_graph=True, allow_unused=True)
        norms, _ = grad_groups(named, old_grad)
        reference = data["reference_receipts"]["B" if arm == "A" else "M"][0]
        for key, value in {**values["terms"], "loss": float(old_loss.detach())}.items():
            torch.testing.assert_close(torch.tensor(value, dtype=torch.float64), torch.tensor(float(reference[key]), dtype=torch.float64), atol=1e-6, rtol=1e-5)
        for group, value in norms.items():
            torch.testing.assert_close(torch.tensor(value, dtype=torch.float64), torch.tensor(float(reference[group + "_gradient"]), dtype=torch.float64), atol=1e-6, rtol=1e-5)
        match = batch_match(batch, values, rng_before, 1, 1, 0, device)
        require(all(str(match[k]) == reference[k] for k in MATCH_FIELDS), "StageA0 first-batch inputs/RNG do not replay")
        total_grad = torch.autograd.grad(values["loss"], [v for _, v in named], retain_graph=True, allow_unused=True)
        require(all(v is not None and torch.isfinite(v).all() for v in total_grad), "nonfinite/missing total gradient")
        require(not optimizer.state and all(v.grad is None for v in model.parameters()), "check performed optimizer work/accumulation")
        require(state_sha(model.state_dict()) == before and state_sha(probe.state_dict()) == probe_state, "check changed weights/BN")
        verify_state(model.core, original); verify_state(teacher, original); assert_frozen_modes(teacher, teacher=True)
        require(all(not v.requires_grad and v.grad is None for v in probe.parameters()), "teacher probe has gradients")
        checks.append(dict(arm=arm, full_initial_state_sha256=before, initial_native_state_sha256=state_sha(initial), scope_sha256=scope_sha,
            original_path_error=original_error, old_StageA0_loss_and_gradient_replayed=True, Top3_K1=equivalence, gradients=routes,
            U_poison_invariance=True, actual_flip_teacher_targets=True))
        del values, outputs, model, named, optimizer, total_grad, old_grad, base_grad, changed
    require(checks[0]["full_initial_state_sha256"] == checks[1]["full_initial_state_sha256"], "A/B initialization differs")
    guard.clean()
    json_new(out / "TECHNICAL_PASS.json", dict(status="PASS", protocol=PROTOCOL, stagea_seed=0, finetune_seed=0,
        optimizer_updates=0, RUN_sha256=sha(out / "RUN.json"), preflight_sha256=sha(out / "PREFLIGHT_PASS.json"),
        teacher_targets_sha256=p["stagea1_targets_sha256"], external_probe_RNG_isolation=rng_isolation,
        algebra=algebra_result, checks=checks, VAL_opened=False, TEST_opened=False))
    print("CROSS_KD_STAGEA0_TECHNICAL_PASS optimizer_updates=0; training is a separate owner command", out, flush=True)

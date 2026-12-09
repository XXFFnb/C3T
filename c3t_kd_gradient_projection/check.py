"""Owner-only algebra and fixed TRAIN-batch checks. No VAL/TEST and no formal training."""
from .common import ROOT, PROTOCOL, require, read_json, sha, json_new, make_student, match_batch, verify_gate
from .method import (groups, inner, norm, capture, projection, assert_projection, apply_projection,
                     clone_total, assert_applied, statistics, adam_displacement, finite_gradients, pair_statistics, assert_adam_finite, assert_group_additivity)


def equal_tree(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        require(isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), "tensor/Adam state differs")
    elif isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), "state mapping differs")
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        require(type(a) is type(b) and len(a) == len(b), "state sequence differs")
        for x, y in zip(a, b):
            equal_tree(x, y)
    else:
        require(a == b, "state scalar differs")


def shadow_optimizer(named, optimizer):
    """Copies used only by technical checks; no constructor RNG and identical Adam groups/state."""
    import copy
    import torch
    shadow = [(name, torch.nn.Parameter(v.detach().clone())) for name, v in named]
    mapping = {id(v): other for (_, v), (_, other) in zip(named, shadow)}
    param_groups = []
    for group in optimizer.param_groups:
        param_groups.append({**{k: copy.deepcopy(v) for k, v in group.items() if k != "params"},
                             "params": [mapping[id(v)] for v in group["params"]]})
    clone = torch.optim.Adam(param_groups, **copy.deepcopy(optimizer.defaults))
    clone.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return shadow, clone


def algebra(p, c, inherited):
    import torch
    from c3t_strong_teacher_kd.check import algebra as original_algebra
    old = original_algebra(inherited)
    fixture_names = ("core.concept_context_generators.0.weight", "core.concept_context_generators.1.bias",
                     "adapter.1.weight", "adapter.0.weight", "core.c2y_model.0.weight", "core.concept_prob_generators.0.weight")
    shapes = (3, 2, 2, 2, 2, 1)
    results, step_calls = [], 0
    for case in ("negative", "positive", "orthogonal", "zero_C3T", "zero_KD", "tiny_nonzero_C3T"):
        named = [(name, torch.nn.Parameter(torch.arange(size, dtype=torch.float64) / 8)) for name, size in zip(fixture_names, shapes)]
        selected = groups(named)["shared"]
        kd = tuple(torch.arange(1, size + 1, dtype=torch.float64) for size in shapes)
        auxiliary = [(-v.clone() if i in selected else None) for i, v in enumerate(kd)]
        if case == "positive":
            auxiliary = [None if v is None else -v for v in auxiliary]
        elif case == "orthogonal":
            kd = tuple(torch.zeros(size, dtype=torch.float64) for size in shapes)
            kd[0][0] = 1.
            auxiliary = [torch.zeros(size, dtype=torch.float64) if i in selected else None for i, size in enumerate(shapes)]
            auxiliary[0][1] = 1.
        elif case == "zero_C3T":
            auxiliary = [None if v is None else torch.zeros_like(v) for v in auxiliary]
        elif case == "zero_KD":
            kd = tuple(torch.zeros_like(v) for v in kd)
        elif case == "tiny_nonzero_C3T":
            auxiliary = [None if v is None else v * 1e-120 for v in auxiliary]
        auxiliary = tuple(auxiliary)
        correction, result = projection(kd, auxiliary, selected)
        proof = assert_projection(kd, auxiliary, correction, result, selected, p["projection_residual_roundoff_factor"])
        require(result["active"] == (case in ("negative", "tiny_nonzero_C3T")), "algebra fixture branch failed")
        d, square = inner(kd, auxiliary, selected), inner(auxiliary, auxiliary, selected)
        for i, change in enumerate(correction):
            if result["active"] and i in selected:
                expected = -d / square * auxiliary[i]
                torch.testing.assert_close(change, expected, atol=p["algebra_atol"], rtol=p["algebra_rtol"])
        total = tuple(k + (a if a is not None else 0) + torch.ones_like(k) / 3 for k, a in zip(kd, auxiliary))
        optimizer = torch.optim.Adam([
            dict(params=[named[i][1] for i in (0, 1, 5)], lr=c["native_lr"]),
            dict(params=[named[4][1]], lr=c["head_lr"]),
            dict(params=[named[i][1] for i in (2, 3)], lr=c["adapter_lr"])],
            betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"])
        # Seed a nonempty Adam state; no-conflict identity is checked with momentum already present.
        for (_, v), gradient in zip(named, total):
            v.grad = gradient.clone()
        optimizer.step(); step_calls += 1
        optimizer.zero_grad(set_to_none=True)
        shadow, twin = shadow_optimizer(named, optimizer)
        for (_, v), (_, other), gradient in zip(named, shadow, total):
            v.grad = gradient.clone(); other.grad = gradient.clone()
        before = clone_total(named)
        objects = [v.grad for _, v in named]
        apply_projection(named, correction, result["active"])
        assert_applied(named, before, correction, result["active"])
        if not result["active"]:
            require(all(v.grad is old for (_, v), old in zip(named, objects)), "identity branch replaced a gradient tensor")
        with torch.no_grad():
            for (_, other), gradient, change in zip(shadow, total, correction):
                other.grad.copy_(gradient if change is None else gradient + change)
        optimizer.step(); twin.step(); step_calls += 2
        assert_adam_finite(optimizer); assert_adam_finite(twin)
        for (_, v), (_, other) in zip(named, shadow):
            require(torch.equal(v, other), "analytic-gradient Adam parameter update differs")
        equal_tree(optimizer.state_dict(), twin.state_dict())
        results.append(dict(case=case, **result, roundoff=proof,
            exact_noop_gradients_and_momentum_state=not result["active"], prescribed_gradient_Adam_update_exact=True))
    bad = list(kd)
    bad[0] = torch.full_like(bad[0], float("nan"))
    rejected = False
    try:
        projection(tuple(bad), auxiliary, selected)
    except RuntimeError as error:
        require("nonfinite parameter gradient" in str(error), "unexpected failure in NaN rejection fixture")
        rejected = True
    require(rejected, "nonfinite gradient was accepted")
    return dict(status="PASS", inherited_Top3_and_KD=old, projection_cases=results, NaN_rejected=True,
                temporary_optimizer_step_calls=step_calls, formal_optimizer_updates=0)


def assert_gradients_equal(a, b):
    import torch
    require(len(a) == len(b), "gradient tuple length differs")
    for x, y in zip(a, b):
        require((x is None) == (y is None), "gradient dependency differs")
        if x is not None:
            torch.testing.assert_close(x, y, atol=0, rtol=0)


def native_noop_adam(named, optimizer, raw, auxiliary):
    """Actual native fp32 gradient buffers/Adam groups, with explicit nonconflict/zero-direction fixtures."""
    import torch
    records, steps = [], 0
    for case in ("positive_direction_fixture", "zero_C3T_fixture"):
        left, left_opt = shadow_optimizer(named, optimizer)
        right, right_opt = shadow_optimizer(named, optimizer)
        for opt, variables in ((left_opt, left), (right_opt, right)):
            for (_, value), gradient in zip(variables, raw):
                value.grad = gradient.clone()
            opt.step(); steps += 1
            opt.zero_grad(set_to_none=True)
        direction = tuple(None if g is None else g.clone() if case == "positive_direction_fixture" else torch.zeros_like(g) for g in auxiliary)
        # The fixture changes ONLY the projection decision inputs, never the real training loss.
        correction, result = projection(direction, direction, groups(left)["shared"])
        require(not result["active"], "no-op fixture unexpectedly active")
        for (_, value), (_, twin), gradient in zip(left, right, raw):
            value.grad = gradient.clone(); twin.grad = gradient.clone()
        before = clone_total(left)
        buffers = [v.grad for _, v in left]
        apply_projection(left, correction, result["active"])
        assert_applied(left, before, correction, result["active"])
        require(all(v.grad is original for (_, v), original in zip(left, buffers)), "native no-op replaced gradient storage")
        left_opt.step(); right_opt.step(); steps += 2
        assert_adam_finite(left_opt); assert_adam_finite(right_opt)
        for (_, actual), (_, expected) in zip(left, right):
            require(torch.equal(actual, expected), "native no-op Adam parameter mismatch")
        equal_tree(left_opt.state_dict(), right_opt.state_dict())
        records.append(dict(case=case, dtype=str(raw[0].dtype), unchanged_gradient_objects=True,
                            exact_Adam_parameters_and_nonempty_moments=True))
    return dict(checks=records, temporary_optimizer_step_calls=steps)


def check_permissions(p, c, model, teacher, batch, features, targets, attrs, device, values, gradients, selected):
    """Arbitrary U placeholders never become model supervision; the original strict U guard remains active."""
    import torch
    from c3t_strong_teacher_kd.method import forward
    from concept_consistent_reweight.native import base_objective
    from multi_competitor_c3t.objective import extra_loss
    variables = [v for _, v in selected]
    baseline_correction, baseline_projection = projection(gradients["KD"], gradients["C3T"], groups(selected)["shared"])
    n, legal = len(batch["index"]), values["legal"]
    require(bool(legal.any()) and bool((~legal).any()), "fixed first batch lacks L/U")
    for poison in (0., 1., float("nan")):
        dirty = batch["c"].to(device).clone()
        dirty[~legal] = poison
        base, _, _ = base_objective(values["outputs"]["p"], values["outputs"]["logits"], values["teacher"][2],
            values["y"], dirty, legal, torch.ones(n, device=device), c)
        torch.testing.assert_close(base, values["base"], atol=0, rtol=0)
        observed = torch.autograd.grad(base, variables, retain_graph=True, allow_unused=True)
        assert_gradients_equal(observed, gradients["base"])
        if poison == poison:  # 0/1 must be rejected by the unchanged C3T permission assertion.
            rejected = False
            try:
                extra_loss("M", model, values["outputs"], values["y"], dirty, legal, attrs)
            except RuntimeError as error:
                require("TRAIN-U concept GT escaped sanitization" in str(error), "unexpected error instead of the original U permission rejection")
                rejected = True
            require(rejected, "unsanitized TRAIN-U values entered the original C3T objective")
        # Reconstruct the certified permission boundary in the CHECK ONLY, before calling unchanged forward.
        sanitized = dict(batch)
        supplied = batch["c"].clone()
        supplied[~batch["L"]] = poison
        supplied[~batch["L"]] = float("nan")
        sanitized["c"] = supplied
        repeated = forward("C3T_KD", c, model, teacher, sanitized, features, targets, attrs, device)
        for key in ("base", "kd", "c3t", "loss"):
            torch.testing.assert_close(repeated[key], values[key], atol=0, rtol=0)
        actual = capture(repeated, selected)
        for key in gradients:
            assert_gradients_equal(actual[key], gradients[key])
        changes, result = projection(actual["KD"], actual["C3T"], groups(selected)["shared"])
        require(result == baseline_projection, "U poison changed projection scalars")
        assert_gradients_equal(changes, baseline_correction)
        del repeated, actual, changes
    empty = dict(batch, L=torch.zeros_like(batch["L"]), c=torch.full_like(batch["c"], float("nan")))
    empty_values = forward("C3T_KD", c, model, teacher, empty, features, targets, attrs, device)
    empty_gradients = capture(empty_values, selected)
    changes, result = projection(empty_gradients["KD"], empty_gradients["C3T"], groups(selected)["shared"])
    require(empty_values["bundle"]["count"] == 0 and float(empty_values["c3t"].detach()) == 0.
        and norm(empty_gradients["C3T"]) == 0. and not result["active"] and all(v is None for v in changes), "empty lawful supervision did not safely skip")
    return dict(base_U_poison_loss_and_gradient_invariance=True, original_C3T_rejects_unsanitized_U=True,
        sanitized_U_poison_full_loss_gradient_and_projection_invariance=True, empty_legal_set_exact_skip=True,
        actual_U_GT_extracted=0, hypothetical_permission_reduction_check_only=True)


def execute(seed, p, c, out, data, guard, device_name):
    import torch
    from c3t_stagea1.common import owner_device
    from c3t_stagea1_top3.common import scope_and_optimizer
    from c3t_strong_teacher_kd.teacher import frozen_probe
    from c3t_strong_teacher_kd.method import forward, gradient_audit
    from concept_consistent_reweight.native import restore_clean, check_original_path, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state
    from multi_competitor_c3t.check import original_equivalence
    from dino_sscbe.method import gradient_norms, assert_frozen
    from rced.method import environment, rng_sha, kd_loss
    if (out / "TECHNICAL_PASS.json").exists():
        verify_gate(seed, p, out, data); guard.clean()
        print("REUSE_UNCHANGED_PROJECTION_TECHNICAL_PASS", seed, out, flush=True)
        return
    require(not (out / "projected").exists(), "formal training artifacts exist before technical check")
    algebra_result = algebra(p, c, data["inherited"])
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "historical FT0 numerical backend differs")
    probe, probe_rng = frozen_probe(data["legacy"], c, device)
    probe_before = state_sha(probe.state_dict())
    teacher, original = restore_clean(c, data["source"], seed, device)
    teacher_before = state_sha(teacher.state_dict())
    configure_numeric(0)
    model, initial = make_student(seed, c, data["source"], device)
    named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, data["baseline"])
    require(state_sha(initial) == data["baseline"]["initial_state_sha256"], "native initialization differs")
    initial_hash = state_sha(model.state_dict())
    historical_gate = read_json(data["history"] / "TECHNICAL_PASS.json")
    first = historical_gate["checks"][0]
    old_initial = first["full_initial_state_sha256"] if seed == 0 else first["initial_full_student_state_sha256"]
    require(initial_hash == old_initial, "full student/adapter initialization differs from historical KD")
    features = tuple(torch.from_numpy(data["cache"][k]).to(device) for k in ("primary", "flipped"))
    targets = tuple(torch.from_numpy(data["teacher_targets"][k]).to(device) for k in ("primary", "flipped"))
    attrs = {key: torch.from_numpy(value).to(device) for key, value in data["attrs"].items()}
    dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, 0)
    batch = next(iter(training_loader(dataset, data["schedule"][0], 1, c)))
    require(len(batch["index"]) == 64 and bool(batch["L"].any()) and bool((~batch["L"]).any()), "fixed FT0 first64 lacks L/U")
    before_rng = rng_sha(device)
    values = forward("C3T_KD", c, model, teacher, batch, features, targets, attrs, device)
    outputs, n = values["outputs"], len(batch["index"])
    match = match_batch(batch, values, before_rng, 1, 1, 0, device, data)
    tp, tz, tl = values["teacher"]
    torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
    torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
    torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)), outputs["logits"], atol=0, rtol=0)
    require(torch.equal(outputs["logits"].argmax(1), tl.argmax(1)), "zero adapter changes initial task decisions")
    with torch.no_grad():
        native_error = check_original_path(teacher, values["images"], (tp, tz, tl), c)
        live_targets = probe(values["hD"])
    torch.testing.assert_close(live_targets, values["external_logits"], atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
    index, flags = batch["index"].to(device), values["flips"].to(device)
    torch.testing.assert_close(values["external_logits"][:n], targets[0][index], atol=0, rtol=0)
    torch.testing.assert_close(values["external_logits"][n:], torch.where(flags[:, None], targets[1][index], targets[0][index]), atol=0, rtol=0)
    analytical_KD = 2 * (torch.softmax(outputs["logits"] / 2, -1) - torch.softmax(values["external_logits"] / 2, -1)) / (2 * n)
    logit_gradient, = torch.autograd.grad(values["kd"], outputs["logits"], retain_graph=True)
    torch.testing.assert_close(logit_gradient, analytical_KD, atol=1e-7, rtol=1e-5)
    view_mean = (kd_loss(outputs["logits"][:n], live_targets[:n], 2) + kd_loss(outputs["logits"][n:], live_targets[n:], 2)) / 2
    torch.testing.assert_close(values["kd"], view_mean, atol=1e-6, rtol=1e-5)
    top3 = original_equivalence(model, outputs, values["y"], batch["c"].to(device), values["legal"], attrs, named,
                                read_json(ROOT / "multi_competitor_c3t/protocol.json"))
    routes = gradient_audit(model, values, named, "C3T_KD", require_effective=True)
    gradients = capture(values, named)
    shared = groups(named)["shared"]
    correction, result = projection(gradients["KD"], gradients["C3T"], shared)
    require(result["active"], "historical first-batch joint conflict did not replay; no arbitrary intervention")
    proof = assert_projection(gradients["KD"], gradients["C3T"], correction, result, shared, p["projection_residual_roundoff_factor"])
    old_probe = data["first_historical_probe"]
    for a, b in ((routes["conflicts"], old_probe["conflicts"]), (routes["group_norms"], old_probe["group_norms"])):
        for group, scalars in a.items():
            for name, actual in scalars.items():
                expected = b[group][name]
                require((actual is None) == (expected is None), "historical probe definition differs")
                if actual is not None:
                    torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), torch.tensor(expected, dtype=torch.float64),
                                               atol=p["native_atol"], rtol=p["native_rtol"])
    permissions = check_permissions(p, c, model, teacher, batch, features, targets, attrs, device, values, gradients, named)
    require(state_sha(model.state_dict()) == initial_hash and not optimizer.state and all(v.grad is None for _, v in named),
            "read-only technical work changed model or optimizer")
    require(rng_sha(device) == before_rng, "read-only VJP/projection/permission checks consumed RNG")
    reference = data["kd_receipts"][0]
    for key, actual in {**values["terms"], "loss": float(values["loss"].detach()), "ExternalKD_T2": float(values["kd"].detach())}.items():
        torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), torch.tensor(float(reference[key]), dtype=torch.float64),
                                   atol=p["native_atol"], rtol=p["native_rtol"])
    # This model and the shadow are disposable CHECK copies. Neither is saved as a formal student.
    shadow, twin = shadow_optimizer(named, optimizer)
    values["loss"].backward()
    raw = clone_total(named)
    require(all(g is not None for g in raw), "missing original total gradient")
    native_identity = native_noop_adam(named, optimizer, raw, gradients["C3T"])
    original_group_norms = gradient_norms(named)
    for group, actual in original_group_norms.items():
        torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64), torch.tensor(float(reference[group + "_gradient"]), dtype=torch.float64),
                                   atol=p["native_atol"], rtol=p["native_rtol"])
    before_parameters = tuple(v.detach().clone() for _, v in named)
    apply_projection(named, correction, result["active"])
    assert_applied(named, raw, correction, result["active"])
    projected_gradients = clone_total(named)
    diagnostic = statistics(named, gradients, correction, result, raw, projected_gradients)
    assert_group_additivity(diagnostic, p["algebra_atol"], p["algebra_rtol"])
    for (_, other), gradient, change in zip(shadow, raw, correction):
        other.grad = (gradient if change is None else gradient + change).clone()
    optimizer.step(); twin.step()
    assert_adam_finite(optimizer); assert_adam_finite(twin)
    for (_, actual), (_, expected) in zip(named, shadow):
        require(torch.equal(actual, expected), "real TRAIN analytic-gradient Adam update differs")
    equal_tree(optimizer.state_dict(), twin.state_dict())
    actual_update = adam_displacement(named, before_parameters, gradients["C3T"])
    require(all(int(optimizer.state[v]["step"].item()) == 1 for _, v in named), "technical copy Adam count differs")
    verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
    require(state_sha(teacher.state_dict()) == teacher_before and state_sha(probe.state_dict()) == probe_before,
            "frozen teacher state changed")
    assert_frozen(model); assert_frozen_modes(teacher, teacher=True)
    require(all(not v.requires_grad and v.grad is None for v in probe.parameters()), "external probe received a gradient")
    optimizer.zero_grad(set_to_none=True)
    post_values = forward("C3T_KD", c, model, teacher, batch, features, targets, attrs, device)
    post_gradients = capture(post_values, named)
    post_group_pairs = {key: pair_statistics(post_gradients["KD"], post_gradients["C3T"], idx)
                        for key, idx in groups(named).items()}
    finite_gradients(post_gradients["KD"]); finite_gradients(post_gradients["C3T"])
    assert_frozen(model); verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
    require(state_sha(probe.state_dict()) == probe_before and all(v.grad is None for _, v in named),
            "final diagnostic changed teacher/accumulated optimizer gradients")
    require(rng_sha(device) == before_rng, "temporary optimizer/diagnostics changed input RNG")
    guard.clean()
    json_new(out / "TECHNICAL_PASS.json", dict(status="PASS", protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0,
        optimizer_updates=0, formal_optimizer_updates=0, temporary_real_student_Adam_steps=1, temporary_shadow_Adam_steps=1,
        temporary_algebra_optimizer_step_calls=algebra_result["temporary_optimizer_step_calls"],
        temporary_native_identity_optimizer_step_calls=native_identity["temporary_optimizer_step_calls"],
        temporary_models_discarded_no_checkpoint_saved=True, RUN_sha256=sha(out / "RUN.json"),
        preflight_sha256=sha(out / "PREFLIGHT_PASS.json"), input_contract=data["meta"], targets_sha256=p["teacher_targets_sha256"],
        initial_full_student_state_sha256=initial_hash, initial_native_state_sha256=state_sha(initial), scope_sha256=scope_sha,
        parameter_scope=scope, shared_parameter_names=[named[i][0] for i in shared],
        algebra=algebra_result, native_noop_Adam=native_identity, native_path_error=native_error, external_probe_RNG_isolation=probe_rng, old_route_checks=routes,
        Top3_K1_check=top3, permissions=permissions, first_batch_receipt=match, projection_check=proof,
        first_batch_diagnostics=diagnostic, actual_temporary_Adam_displacement=actual_update,
        post_one_step_fixed_batch_group_pairs=post_group_pairs, no_conflict_strict_identity_and_Adam_tested=True,
        frozen_states_unchanged=True, joint_conflict_evidence_replayed=True, all_required_checks_passed=True,
        VAL_opened=False, TEST_opened=False))
    print("JOINT_PROJECTION_TECHNICAL_PASS", seed, "formal_updates=0; temporary Adam checks recorded; no VAL/TEST", out, flush=True)

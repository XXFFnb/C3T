"""OWNER ONLY: native TRAIN checks for all FT seeds and variants; ZERO optimizer updates."""
from .common import ROOT, PROTOCOL, require, read_json, sha, json_new
from .runtime import context, prepare, actual_forward, verify_native, gradient_comparison
from .method import objective, analytical_context_gradient


def execute(p, out, device_name):
    c, source, repeat, mp, inherited, guard = context(p, out, "NATIVE_TECHNICAL")
    with guard:
        data = prepare(p, out, c, source, repeat, mp, inherited, guard)
        if (out / "TECHNICAL_PASS.json").exists():
            verify_native(p, out); guard.clean()
            print("REUSE_UNCHANGED_POLARITY_NATIVE_PASS zero_updates", out, flush=True)
            return
        import numpy as np
        import torch
        from c3t.method import derivative_and_route_gate, make_student, assert_frozen, extra_loss as original_extra
        from c3t_stagea1_top3.common import scope_and_optimizer, MATCH_FIELDS
        from concept_consistent_reweight.data import TrainViews, training_loader
        from concept_consistent_reweight.native import restore_clean, check_original_path, base_objective
        from concept_consistent_reweight.run import configure_numeric
        from concept_consistent_reweight.audit import state_sha, verify_state, array_sha, tensor_sha
        from rced.method import rng_sha, environment
        from multi_competitor_c3t.method import runtime
        require(not any((out / variant).exists() for variant in p["new_arms"]), "formal artifacts already exist before native certification")
        device = runtime(device_name)
        require(environment(device) == data["cache_audit"]["environment"], "not original frozen B numerical environment")
        teacher, original = restore_clean(c, source, 0, device)
        teacher_hash = state_sha(teacher.state_dict())
        features = tuple(torch.from_numpy(data["cache"][k]).to(device) for k in ("primary", "flipped"))
        attrs = {key: torch.from_numpy(v).to(device) for key, v in data["attrs"].items()}
        fixed_panel = np.concatenate((np.flatnonzero(data["legal"])[:8], np.flatnonzero(~data["legal"])[:8])).astype(np.int64)
        checks = []
        for seed in range(4):
            configure_numeric(seed)
            model, initial = make_student(c, source, "B", device)
            baseline = data["inputs"][seed][2]
            named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, baseline)
            before = state_sha(model.state_dict())
            require(state_sha(initial) == baseline["initial_state_sha256"], "not original StageA0 native initialization")
            dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, seed)
            for panel_name, order in (("historical_epoch1_first_batch", data["inputs"][seed][0][0]), ("fixed_first8L_first8U", fixed_panel)):
                batch = next(iter(training_loader(dataset, order, 1, c)))
                n = len(batch["index"])
                rng_before = rng_sha(device)
                values = actual_forward(model, teacher, batch, features, c, device)
                outputs = values["outputs"]
                tp, tz, tl = values["teacher"]
                torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
                torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
                torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)), outputs["logits"], atol=0, rtol=0)
                with torch.no_grad():
                    original_path_error = check_original_path(teacher, values["images"], (tp, tz, tl), c)
                original_loss, original_bundle = original_extra("D", model, outputs, values["y"], values["targets"], values["legal"], attrs)
                original_gradient = torch.autograd.grad(original_loss, [v for _, v in named], retain_graph=True, allow_unused=True)
                if panel_name == "historical_epoch1_first_batch":
                    actual = dict(epoch=1, step=1, global_step=1, images=n, L_images=int(batch["L"].sum()),
                        flipped_secondary_images=int(values["flips"].sum()), indices_sha256=array_sha(batch["index"].numpy()),
                        view_seeds_sha256=array_sha(batch["view_seeds"].numpy()), primary_pixels_sha256=tensor_sha(batch["primary"]),
                        secondary_pixels_sha256=tensor_sha(batch["secondary"]), flip_mask_sha256=tensor_sha(values["flips"].cpu()),
                        DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]), rng_before_sha256=rng_before, rng_after_sha256=rng_sha(device))
                    for other in (data["references"][seed]["receipts"][0], data["references"][seed]["baseline_receipts"][0]):
                        require(all(str(actual[k]) == other[k] for k in MATCH_FIELDS), "actual first-batch D/B pixel/features/RNG replay differs")
                    reference = data["references"][seed]["receipts"][0]
                    for key, actual_value in {**values["terms"], "loss": float((values["base"] + .1 * original_loss).detach())}.items():
                        torch.testing.assert_close(torch.tensor(actual_value, dtype=torch.float64), torch.tensor(float(reference[key]), dtype=torch.float64),
                                                   atol=p["native_gradient_atol"], rtol=p["native_gradient_rtol"])
                else:
                    require(n == 16 and int(batch["L"].sum()) == 8, "predeclared fixed L/U panel changed")
                positive_gradients, bundles, diagnostics = {}, {}, {}
                for variant in ("D", "FLIP", "SHUFFLE", "RANDOM_RIVAL"):
                    loss, bundle = objective(variant, model, outputs, values["y"], values["targets"], values["legal"], attrs, seed, 1, 1)
                    route = derivative_and_route_gate(model, outputs, values["y"], bundle, named)
                    observed = torch.autograd.grad(loss, [outputs["positive"], outputs["negative"]], retain_graph=True)
                    expected = torch.zeros_like(outputs["positive"]); expected[:n] = analytical_context_gradient(bundle)
                    torch.testing.assert_close(observed[0], expected, atol=p["native_gradient_atol"], rtol=p["native_gradient_rtol"])
                    torch.testing.assert_close(observed[1], -expected, atol=p["native_gradient_atol"], rtol=p["native_gradient_rtol"])
                    if variant == "D":
                        torch.testing.assert_close(loss, original_loss, atol=0, rtol=0)
                        gradients = torch.autograd.grad(loss, [v for _, v in named], retain_graph=True, allow_unused=True)
                        for a, b in zip(gradients, original_gradient):
                            require((a is None) == (b is None), "original D gradient dependency changed")
                            if a is not None:
                                torch.testing.assert_close(a, b, atol=0, rtol=0)
                    if variant in ("D", "FLIP", "SHUFFLE"):
                        require(torch.equal(bundle["mask"], original_bundle["mask"]) and torch.equal(bundle["q"], original_bundle["q"])
                            and torch.equal(bundle["rival"], original_bundle["rival"]), "native same-state sign-control mismatch")
                    if panel_name == "fixed_first8L_first8U":
                        require(bundle["valid_slots"] > 0, "fixed TRAIN panel has no evidence; stop without replacing samples/rival")
                    positive_gradients[variant], bundles[variant] = observed[0], bundle
                    diagnostics[variant] = dict(route=route, valid_slots=bundle["valid_slots"], D_same_state_slots=bundle["D_valid_slots"],
                        changed_sign_slots=bundle["sign_changed_slots"], gradient=gradient_comparison(values["base"], loss, bundle, named))
                for variant in ("FLIP", "SHUFFLE"):
                    bundle = bundles[variant]
                    nondegenerate = (bundle["mask"] & (bundle["t"] != bundle["original_t"]) & (bundle["v"].detach().norm(dim=-1) > 0)).any()
                    if bool(nondegenerate):
                        require(torch.count_nonzero(positive_gradients[variant] - positive_gradients["D"]) > 0, "native changed signs did not alter Context gradients")
                base_grad = torch.autograd.grad(values["base"], [v for _, v in named], retain_graph=True, allow_unused=True)
                for poison in (0., 1., float("nan")):
                    targets = values["targets"].clone(); targets[~values["legal"]] = poison
                    changed, _, _ = base_objective(outputs["p"], outputs["logits"], tl, values["y"], targets, values["legal"], torch.ones(n, device=device), c)
                    torch.testing.assert_close(changed, values["base"], atol=0, rtol=0)
                    cg = torch.autograd.grad(changed, [v for _, v in named], retain_graph=True, allow_unused=True)
                    for a, b in zip(cg, base_grad):
                        require((a is None) == (b is None), "U poison changed base dependency")
                        if a is not None:
                            torch.testing.assert_close(a, b, atol=0, rtol=0)
                require(not optimizer.state and all(v.grad is None for _, v in named), "native check performed an optimizer update or accumulated .grad")
                require(state_sha(model.state_dict()) == before and state_sha(teacher.state_dict()) == teacher_hash
                    and rng_sha(device) == rng_before, "native mathematical checks changed state/BN/RNG")
                assert_frozen(model); verify_state(model.core, original); verify_state(teacher, original)
                checks.append(dict(ft_seed=seed, panel=panel_name, physical_images=n, legal_L=int(batch["L"].sum()),
                    input_ids=[data["rows"][int(i)]["image_id"] for i in batch["index"]], initial_full_state_sha256=before,
                    initial_native_state_sha256=state_sha(initial), scope_sha256=scope_sha, parameter_scope=scope,
                    original_path_error=original_path_error, variants=diagnostics, U_poison_invariance=True, optimizer_updates=0))
                del values, outputs, positive_gradients, bundles, diagnostics, base_grad, cg, original_gradient
            del model, named, optimizer
            torch.cuda.empty_cache()
        guard.clean()
        json_new(out / "TECHNICAL_PASS.json", dict(status="PASS", protocol=PROTOCOL, checks=checks, optimizer_updates=0,
            RUN_sha256=sha(out / "RUN.json"), ALGEBRA_PASS_sha256=sha(out / "ALGEBRA_PASS.json"),
            PREFLIGHT_PASS_sha256=sha(out / "PREFLIGHT_PASS.json"), TRAIN_inputs=read_json(out / "TRAIN_INPUTS.json"),
            finetune_seeds=[0, 1, 2, 3], source_StageA_seed=0, real_vision_models_owner_executed=True,
            all_parameters_and_BN_unchanged=True, all_auxiliary_head_and_probability_VJPs_absent=True,
            all_required_checks_completed=True, VAL_opened=False, TEST_opened=False))
        print("POLARITY_NATIVE_TECHNICAL_PASS all4FT/3newarms optimizer_updates=0; no VAL/TEST", out, flush=True)

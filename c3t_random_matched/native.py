"""OWNER ONLY: exact historical TRAIN replay plus per-slot matched-rival checks, 0 optimizer updates."""
from .common import PROTOCOL, require, read_json, sha, json_new
from .runtime import context, prepare, verify_native
from .method import objective, route_gate, diagnostic


def execute(p, out, device_name):
    c, source, repeat, mp, inherited, guard = context(p, out, "NATIVE_TECHNICAL")
    with guard:
        data = prepare(p, out, c, source, repeat, mp, inherited, guard)
        if (out / "TECHNICAL_PASS.json").exists():
            verify_native(p, out); guard.clean()
            print("REUSE_UNCHANGED_RANDOM_MATCHED_NATIVE_PASS zero_updates", out, flush=True)
            return
        import numpy as np
        import torch
        from c3t.method import make_student, assert_frozen, extra_loss, derivative_and_route_gate
        from c3t_stagea1_top3.common import scope_and_optimizer, MATCH_FIELDS
        from c3t_polarity_ablation.runtime import actual_forward, gradient_comparison
        from concept_consistent_reweight.data import TrainViews, training_loader
        from concept_consistent_reweight.native import restore_clean, check_original_path, base_objective
        from concept_consistent_reweight.run import configure_numeric
        from concept_consistent_reweight.audit import state_sha, verify_state, array_sha, tensor_sha
        from rced.method import rng_sha, environment
        from multi_competitor_c3t.method import runtime
        require(not any((out / ("finetune_seed" + str(s))).exists() for s in range(4)), "formal artifacts before native certification")
        device = runtime(device_name)
        require(environment(device) == data["cache_audit"]["environment"], "original B/Top1 numerical backend changed")
        teacher, original = restore_clean(c, source, 0, device)
        teacher_hash = state_sha(teacher.state_dict())
        features = tuple(torch.from_numpy(data["cache"][key]).to(device) for key in ("primary", "flipped"))
        attrs = {key: torch.from_numpy(value).to(device) for key, value in data["attrs"].items()}
        fixed_panel = np.concatenate((np.flatnonzero(data["legal"])[:8], np.flatnonzero(~data["legal"])[:8])).astype(np.int64)
        checks = []
        for seed in range(4):
            configure_numeric(seed)
            model, initial = make_student(c, source, "B", device)
            named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, data["inputs"][seed][2])
            before = state_sha(model.state_dict())
            require(state_sha(initial) == data["inputs"][seed][2]["initial_state_sha256"], "original C0 initialization differs")
            dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, seed)
            for panel, order in (("historical_epoch1_first_batch", data["inputs"][seed][0][0]), ("fixed_first8L_first8U", fixed_panel)):
                batch = next(iter(training_loader(dataset, order, 1, c)))
                n = len(batch["index"])
                rng = rng_sha(device)
                values = actual_forward(model, teacher, batch, features, c, device)
                outputs = values["outputs"]
                tp, tz, tl = values["teacher"]
                torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
                torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
                torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)), outputs["logits"], atol=0, rtol=0)
                with torch.no_grad():
                    path_error = check_original_path(teacher, values["images"], (tp, tz, tl), c)
                hard_loss, hb = extra_loss("D", model, outputs, values["y"], values["targets"], values["legal"], attrs)
                hard_route = derivative_and_route_gate(model, outputs, values["y"], hb, named)
                matched_loss, bundle = objective("RANDOM_MATCHED", model, outputs, values["y"], values["targets"], values["legal"], attrs, seed, 1, 1)
                require(torch.equal(bundle["mask"], hb["mask"]) and torch.equal(bundle["t"], hb["t"])
                    and bundle["mask"].sum() == hb["mask"].sum(), "native same-state mask/sign/denominator mismatch")
                torch.testing.assert_close(bundle["correct_D_loss"], hard_loss, atol=0, rtol=0)
                h1 = torch.autograd.grad(hard_loss, [v for _, v in named], retain_graph=True, allow_unused=True)
                h2 = torch.autograd.grad(bundle["correct_D_loss"], [v for _, v in named], retain_graph=True, allow_unused=True)
                for a, b in zip(h1, h2):
                    require((a is None) == (b is None), "HARD dependency mismatch")
                    if a is not None:
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                route = route_gate(model, outputs, values["y"], bundle, named, p["native_gradient_atol"], p["native_gradient_rtol"])
                _, again = objective("RANDOM_MATCHED", model, outputs, values["y"], values["targets"], values["legal"], attrs, seed, 1, 1)
                require(torch.equal(bundle["slot_rival"], again["slot_rival"]), "native private selection not deterministic")
                info = diagnostic(outputs, bundle, n)
                if panel == "historical_epoch1_first_batch":
                    receipt = dict(epoch=1, step=1, global_step=1, images=n, L_images=int(batch["L"].sum()),
                        flipped_secondary_images=int(values["flips"].sum()), indices_sha256=array_sha(batch["index"].numpy()),
                        view_seeds_sha256=array_sha(batch["view_seeds"].numpy()), primary_pixels_sha256=tensor_sha(batch["primary"]),
                        secondary_pixels_sha256=tensor_sha(batch["secondary"]), flip_mask_sha256=tensor_sha(values["flips"].cpu()),
                        DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]), rng_before_sha256=rng, rng_after_sha256=rng_sha(device))
                    for ref in (data["references"][seed]["receipts"][0], data["references"][seed]["baseline_receipts"][0]):
                        require(all(str(receipt[k]) == ref[k] for k in MATCH_FIELDS), "historical input/view/feature/RNG mismatch")
                    for key, value in {**values["terms"], "loss": float((values["base"] + .1 * hard_loss).detach())}.items():
                        torch.testing.assert_close(torch.tensor(value, dtype=torch.float64),
                            torch.tensor(float(data["references"][seed]["receipts"][0][key]), dtype=torch.float64),
                            atol=p["native_gradient_atol"], rtol=p["native_gradient_rtol"])
                else:
                    require(n == 16 and int(batch["L"].sum()) == 8 and info["sampled_slots"] > 0 and info["changed_rival_slots"] > 0,
                            "fixed TRAIN panel lacks a real contrast; stop without replacing samples/rivals")
                bg = torch.autograd.grad(values["base"], [v for _, v in named], retain_graph=True, allow_unused=True)
                for poison in (0., 1., float("nan")):
                    targets = values["targets"].clone(); targets[~values["legal"]] = poison
                    base, _, _ = base_objective(outputs["p"], outputs["logits"], tl, values["y"], targets, values["legal"], torch.ones(n, device=device), c)
                    torch.testing.assert_close(base, values["base"], atol=0, rtol=0)
                    gg = torch.autograd.grad(base, [v for _, v in named], retain_graph=True, allow_unused=True)
                    for a, b in zip(bg, gg):
                        require((a is None) == (b is None), "U poison altered base dependency")
                        if a is not None:
                            torch.testing.assert_close(a, b, atol=0, rtol=0)
                gradient = gradient_comparison(values["base"], matched_loss, bundle, named)
                require(not optimizer.state and all(v.grad is None for _, v in named)
                    and state_sha(model.state_dict()) == before and state_sha(teacher.state_dict()) == teacher_hash
                    and rng_sha(device) == rng, "native check changed state/BN/RNG or performed optimizer updates")
                assert_frozen(model); verify_state(model.core, original); verify_state(teacher, original)
                checks.append(dict(ft_seed=seed, panel=panel, optimizer_updates=0, physical_images=n,
                    scope=scope, scope_sha256=scope_sha, initial_state_sha256=before, original_path_error=path_error,
                    HARD_route=hard_route, matched_route=route, sampled=info, gradients=gradient, U_poison_gradient_invariance=True,
                    same_state_mask_sign_count_normalization_exact=True))
                del values, outputs, matched_loss, hard_loss, bundle, again, hb, h1, h2, bg, gg, base
            del model, named, optimizer
            torch.cuda.empty_cache()
        guard.clean()
        json_new(out / "TECHNICAL_PASS.json", dict(status="PASS", protocol=PROTOCOL, checks=checks, optimizer_updates=0,
            RUN_sha256=sha(out / "RUN.json"), ALGEBRA_PASS_sha256=sha(out / "ALGEBRA_PASS.json"),
            PREFLIGHT_PASS_sha256=sha(out / "PREFLIGHT_PASS.json"), TRAIN_inputs=read_json(out / "TRAIN_INPUTS.json"),
            all_required_checks_completed=True, all_parameters_BN_RNG_unchanged=True, VAL_opened=False, TEST_opened=False))
        print("RANDOM_MATCHED_NATIVE_TECHNICAL_PASS all4FT optimizer_updates=0; no VAL/TEST", out, flush=True)

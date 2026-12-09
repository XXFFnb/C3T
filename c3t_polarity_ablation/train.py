"""OWNER ONLY: reuse the original, unchanged four-seed-compatible training-loop code object."""
import types
from .common import ROOT, PROTOCOL, ARMS, setup, require, read_json, sha, json_new, stable_json, fail
from .runtime import (context, prepare, verify_native, endpoint, completed, finish_all,
                      variant_protocol, gradient_comparison)
from .method import objective, diagnostic


def description(variant):
    return "original_B_objective + 0.1*mean_softplus(-t*q)_" + {
        "FLIP": "all_valid_signs_flipped_original_Top1_mask",
        "SHUFFLE": "batch_valid_sign_permutation_original_Top1_mask",
        "RANDOM_RIVAL": "uniform_nontrue_rival_recomputed_lawful_mask"}[variant]


def bind_loop(seed, variant, data):
    """No patching of old files or module globals. Only this new FunctionType owns the callbacks."""
    import numpy as np
    import torch
    import c3t_finetune_seeds.train as original
    from c3t.method import derivative_and_route_gate, flip_mask
    from multi_competitor_c3t.method import baseline_dir
    from c3t_stagea1_top3.common import MATCH_FIELDS
    from concept_consistent_reweight.audit import array_sha, tensor_sha
    from rced.method import rng_sha
    state = dict(calls=0, pending=None, last_bundle=None, matched_D_rows=0, same_state_counts=[], sign_changes=0,
                 unchanged_sign_batches=0, active_batches=0, D_slots=0, actual_slots=0)
    def observed_flip(batch, config):
        require(state["pending"] is None, "more than one batch/view operation before objective")
        flags = flip_mask(batch, config)
        state["pending"] = (batch, flags)
        return flags
    def extra(legacy_arm, model, outputs, y, targets, legal, attribute):
        require(legacy_arm == "D" and state["pending"] is not None and state["calls"] < 1500, "unexpected original-loop objective call")
        epoch, step = state["calls"] // 75 + 1, state["calls"] % 75 + 1
        batch, flags = state["pending"]
        index = batch["index"].numpy()
        features = np.concatenate((data["cache"]["primary"][index], np.where(flags.numpy()[:, None],
            data["cache"]["flipped"][index], data["cache"]["primary"][index])), 0)
        current_rng = rng_sha(outputs["logits"].device)
        current = dict(epoch=epoch, step=step, global_step=state["calls"] + 1, images=len(index), L_images=int(batch["L"].sum()),
            flipped_secondary_images=int(flags.sum()), indices_sha256=array_sha(index), view_seeds_sha256=array_sha(batch["view_seeds"].numpy()),
            primary_pixels_sha256=tensor_sha(batch["primary"]), secondary_pixels_sha256=tensor_sha(batch["secondary"]),
            flip_mask_sha256=tensor_sha(flags), DINO_actual_two_view_features_sha256=array_sha(features),
            rng_before_sha256=current_rng, rng_after_sha256=current_rng)
        for ref in (data["references"][seed]["receipts"][state["calls"]], data["references"][seed]["baseline_receipts"][state["calls"]]):
            require(all(str(current[k]) == ref[k] for k in MATCH_FIELDS), "pre-optimizer sample/views/features/RNG differ from same-seed D/B")
        loss, bundle = objective(variant, model, outputs, y, targets, legal, attribute, seed, epoch, step)
        require(rng_sha(outputs["logits"].device) == current_rng, "ablation RNG changed the original training stream")
        state["last_bundle"] = bundle
        state["pending"] = None; state["calls"] += 1; state["matched_D_rows"] += 1
        state["sign_changes"] += bundle["sign_changed_slots"]
        state["unchanged_sign_batches"] += int(bundle["sign_changed_slots"] == 0)
        state["active_batches"] += int(bundle["valid_slots"] > 0)
        state["D_slots"] += bundle["D_valid_slots"]; state["actual_slots"] += bundle["valid_slots"]
        return loss, bundle
    def magnitude(legacy_arm, base, auxiliary, outputs, legal, named, coefficient):
        require(legacy_arm == "D" and coefficient == .1, "original loop loss scale changed")
        return dict(variant=variant, **gradient_comparison(base, auxiliary, state["last_bundle"], named))
    def route(model, outputs, y, bundle, named):
        return dict(variant=variant, **derivative_and_route_gate(model, outputs, y, bundle, named))
    namespace = dict(original.train_arm.__globals__)
    namespace.update(PROTOCOL=variant_protocol(variant), seed_dir=lambda output, ft: output / ("finetune_seed" + str(ft)),
        reference_dir=baseline_dir, extra_loss=extra, diagnostics=diagnostic, derivative_and_route_gate=route,
        magnitude_probe=magnitude, flip_mask=observed_flip)
    function = types.FunctionType(original.train_arm.__code__, namespace,
        name="train_arm_" + variant + "_ft" + str(seed), argdefs=original.train_arm.__defaults__, closure=original.train_arm.__closure__)
    require(function.__code__ is original.train_arm.__code__ and original.train_arm.__globals__["extra_loss"] is not extra,
            "original training function/module was modified")
    return function, state


def run(p, out, device_name):
    c, source, repeat, mp, inherited, guard = context(p, out, "FORMAL_TRAIN")
    with guard:
        data = prepare(p, out, c, source, repeat, mp, inherited, guard)
        verify_native(p, out)
        import torch
        from multi_competitor_c3t.method import runtime, environment
        from concept_consistent_reweight.native import restore_clean
        from concept_consistent_reweight.audit import verify_state
        device = runtime(device_name)
        require(environment(device) == data["cache_audit"]["environment"], "not historical B/Top1 numerical backend")
        teacher, original = restore_clean(c, source, 0, device)
        for variant in ARMS:  # Complete FLIP and SHUFFLE in all four seeds before RANDOM_RIVAL; no intermediate VAL.
            variant_root = out / variant
            variant_root.mkdir(exist_ok=True)
            root_record = read_json(out / "RUN.json")
            stable_json(variant_root / "RUN.json", dict(protocol=variant_protocol(variant), variant=variant,
                parent_RUN_sha256=sha(out / "RUN.json"), training_source_sha256=root_record["training_source_sha256"]))
            plan = dict(repeat, D=description(variant), extra_weight=.1, B_seeds=dict(repeat["B_seeds"]))
            plan["B_seeds"]["0"] = dict(training_audit_sha256=repeat["seed0_reference_B"]["training_audit_sha256"], directory=repeat["original_B_run"])
            for seed in range(4):
                if completed(out, p, variant, seed, data) is not None:
                    print("REUSE_COMPLETE_POLARITY_ENDPOINT", variant, seed, "additional_updates=0", flush=True)
                    continue
                (variant_root / ("finetune_seed" + str(seed))).mkdir(exist_ok=True)
                function, state = bind_loop(seed, variant, data)
                schedule, schedule_audit, baseline = data["inputs"][seed]
                audit = function(seed, "D", c, source, variant_root, data["rows"], data["labels"], data["legal"], data["targets"],
                    data["cache"], data["cache_audit"], schedule, schedule_audit, teacher, original, device,
                    baseline, plan, data["attrs"], data["attr_meta"])
                require(state["calls"] == state["matched_D_rows"] == 1500 and state["pending"] is None,
                        "not exactly1500 objective/input replay callbacks")
                require(audit["protocol"] == variant_protocol(variant) and audit["optimizer_updates"] == 1500,
                        "original-loop endpoint budget or identity mismatch")
                directory = endpoint(out, variant, seed)
                json_new(directory / "ABLATION_IDENTITY.json", dict(variant=variant, ft_seed=seed, stagea_seed=0,
                    checkpoint_sha256=audit["checkpoint_sha256"], internal_legacy_arm="D_Context_loss_path_only_NOT_original_D",
                    unique_variant_protocol=variant_protocol(variant), original_loop_code_reused=True,
                    original_loop_file="c3t_finetune_seeds/train.py", original_loop_sha256=sha(ROOT / "c3t_finetune_seeds/train.py"),
                    original_module_globals_not_modified=True, objective_calls=state["calls"], pre_optimizer_matched_D_batches=state["matched_D_rows"],
                    same_state_correct_D_slots=state["D_slots"], actual_auxiliary_slots=state["actual_slots"],
                    changed_sign_slots=state["sign_changes"], unchanged_sign_batches=state["unchanged_sign_batches"],
                    auxiliary_active_batches=state["active_batches"], RUN_sha256=sha(out / "RUN.json"),
                    TECHNICAL_PASS_sha256=sha(out / "TECHNICAL_PASS.json"), VAL_opened=False, TEST_opened=False))
                state["last_bundle"] = None
                del function, state
                verify_state(teacher, original)
        require(finish_all(out, p, data) is not None, "all12 endpoints must finish")
        guard.clean()
        print("POLARITY_ALL12_FIXED_EPOCH20_COMPLETE", out, "no VAL/TEST opened", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, out = setup()
    try:
        run(p, out, args.device)
    except BaseException as error:
        fail(out, "train", error)
        raise


if __name__ == "__main__":
    main()

"""OWNER ONLY: four matched-rival endpoints using the original Top1 training-loop code object."""
import builtins
import types
from .common import ROOT, PROTOCOL, setup, require, read_json, sha, stable_json, json_new, csv_new, fail
from .runtime import context, prepare, verify_native, endpoint, completed, finish_all
from .method import objective, diagnostic, route_gate


def prepare_seed_directory(out, seed):
    """The unchanged legacy loop creates D only; its per-seed parent must already exist."""
    directory = endpoint(out, seed)
    require(not directory.exists(), "partial endpoint; never overwrite or implicitly resume")
    directory.parent.mkdir(exist_ok=True)
    return directory


def bind_loop(seed, data):
    import numpy as np
    import c3t_finetune_seeds.train as original
    from c3t.method import flip_mask
    from multi_competitor_c3t.method import baseline_dir
    from c3t_stagea1_top3.common import MATCH_FIELDS
    from concept_consistent_reweight.audit import array_sha, tensor_sha
    from rced.method import rng_sha
    from c3t_polarity_ablation.runtime import gradient_comparison
    state = dict(calls=0, pending=None, last_bundle=None, matched_D_rows=0, actual_slots=0, HARD_slots=0,
        fallback_slots=0, changed_rivals=0, legal_slots=0, active_batches=0, telemetry=[],
        rank_counts=np.zeros((20, 200), np.int64), candidate_counts=np.zeros(200, np.int64),
        pair_slots=np.zeros((200, 200), np.int64), class_slots=np.zeros(200, np.int64),
        class_fallback=np.zeros(200, np.int64), concept_slots=np.zeros(112, np.int64), concept_fallback=np.zeros(112, np.int64))
    def observed_flip(batch, config):
        require(state["pending"] is None, "unexpected view callback sequence")
        flags = flip_mask(batch, config)
        state["pending"] = (batch, flags)
        return flags
    def extra(arm, model, outputs, y, targets, legal, attributes):
        require(arm == "D" and state["pending"] is not None and state["calls"] < 1500, "unexpected objective callback")
        epoch, step = state["calls"] // 75 + 1, state["calls"] % 75 + 1
        batch, flags = state["pending"]
        index = batch["index"].numpy()
        features = np.concatenate((data["cache"]["primary"][index], np.where(flags.numpy()[:, None],
            data["cache"]["flipped"][index], data["cache"]["primary"][index])), 0)
        rng = rng_sha(outputs["logits"].device)
        current = dict(epoch=epoch, step=step, global_step=state["calls"] + 1, images=len(index), L_images=int(batch["L"].sum()),
            flipped_secondary_images=int(flags.sum()), indices_sha256=array_sha(index), view_seeds_sha256=array_sha(batch["view_seeds"].numpy()),
            primary_pixels_sha256=tensor_sha(batch["primary"]), secondary_pixels_sha256=tensor_sha(batch["secondary"]),
            flip_mask_sha256=tensor_sha(flags), DINO_actual_two_view_features_sha256=array_sha(features), rng_before_sha256=rng, rng_after_sha256=rng)
        for ref in (data["references"][seed]["receipts"][state["calls"]], data["references"][seed]["baseline_receipts"][state["calls"]]):
            require(all(str(current[k]) == ref[k] for k in MATCH_FIELDS), "before-update input/views/features/RNG differ from original same-seed D/B")
        loss, bundle = objective("RANDOM_MATCHED", model, outputs, y, targets, legal, attributes, seed, epoch, step)
        require(rng_sha(outputs["logits"].device) == rng, "private rival sampling contaminated original random stream")
        info = diagnostic(outputs, bundle, len(y))
        require(info["sampled_slots"] == info["same_state_HARD_slots"], "same-state supervision count changed")
        state["telemetry"].append(dict(epoch=epoch, step=step, ft_seed=seed, legal_L_images=int(legal.sum()),
            legal_L_slot_budget=int(legal.sum()) * 112, same_state_HARD_slots=info["same_state_HARD_slots"],
            sampled_slots=info["sampled_slots"], fallback_slots=info["fallback_to_Top1_slots"],
            changed_rivals=info["changed_rival_slots"], rank_mean=info["sampled_rival_rank_mean"],
            candidate_count_mean=info["candidate_count_mean"], sampling_seed=info["rival_sampling_seed"],
            HARD_same_state_loss=info["same_state_HARD_loss"], matched_loss=float(loss.detach()), coefficient=.1,
            mask_sha256=tensor_sha(bundle["mask"]), sign_sha256=tensor_sha(bundle["t"]), selected_rival_sha256=tensor_sha(bundle["slot_rival"])))
        i, k = bundle["mask"].detach().cpu().numpy().nonzero()
        ranks = bundle["slot_rank"].detach().cpu().numpy()[i, k]
        sampled = bundle["slot_rival"].detach().cpu().numpy()[i, k]
        fallback = bundle["fallback_mask"].detach().cpu().numpy()[i, k].astype(np.int64)
        pool = bundle["candidate_count"].detach().cpu().numpy()[i, k]
        classes = batch["y"].numpy()[i]
        np.add.at(state["rank_counts"][epoch - 1], ranks, 1)
        np.add.at(state["candidate_counts"], pool, 1)
        np.add.at(state["pair_slots"], (classes, sampled), 1)
        np.add.at(state["class_slots"], classes, 1); np.add.at(state["class_fallback"], classes, fallback)
        np.add.at(state["concept_slots"], k, 1); np.add.at(state["concept_fallback"], k, fallback)
        state["last_bundle"] = bundle
        state["pending"] = None; state["calls"] += 1; state["matched_D_rows"] += 1
        state["actual_slots"] += info["sampled_slots"]; state["HARD_slots"] += info["same_state_HARD_slots"]
        state["fallback_slots"] += info["fallback_to_Top1_slots"]; state["changed_rivals"] += info["changed_rival_slots"]
        state["legal_slots"] += int(legal.sum()) * 112; state["active_batches"] += int(info["sampled_slots"] > 0)
        return loss, bundle
    def magnitude(arm, base, auxiliary, outputs, legal, named, coefficient):
        require(arm == "D" and coefficient == .1, "original auxiliary scale changed")
        return dict(variant="RANDOM_MATCHED", **gradient_comparison(base, auxiliary, state["last_bundle"], named))
    def reporting_csv(path, rows):
        if path.name == "TRAIN_actual_pair_supervision.csv":
            # The unmodified loop's 1D rival is the Top1 MASK reference. Never mislabel it as per-slot sampled evidence.
            return csv_new(path.with_name("TRAIN_Top1_mask_reference_pair_counts.csv"),
                (dict(y=r["y"], mask_reference_Top1_r=r["r"], legal_L_image_exposures=r["legal_L_image_exposures"],
                    eligible_slot_exposures=r["eligible_slot_exposures"], describes_sampled_rivals=False) for r in rows))
        return csv_new(path, rows)
    namespace = dict(original.train_arm.__globals__)
    namespace.update(PROTOCOL=PROTOCOL, seed_dir=lambda output, ft: output / ("finetune_seed" + str(ft)),
        reference_dir=baseline_dir, extra_loss=extra, diagnostics=diagnostic, derivative_and_route_gate=route_gate,
        magnitude_probe=magnitude, flip_mask=observed_flip, csv_new=reporting_csv,
        print=lambda *args, **kwargs: builtins.print("RANDOM_MATCHED", *args, **kwargs))
    function = types.FunctionType(original.train_arm.__code__, namespace, "train_RANDOM_MATCHED_ft" + str(seed),
        argdefs=original.train_arm.__defaults__, closure=original.train_arm.__closure__)
    require(function.__code__ is original.train_arm.__code__ and original.train_arm.__globals__["extra_loss"] is not extra,
            "original training code/module was modified")
    return function, state


def save_sampling(out, seed, state, audit):
    path = endpoint(out, seed)
    slots = state["actual_slots"]
    require(state["calls"] == state["matched_D_rows"] == 1500 and state["pending"] is None
        and slots == state["HARD_slots"] == audit["eligible_C3T_slot_exposures"]
        and state["changed_rivals"] + state["fallback_slots"] == slots
        and int(state["rank_counts"].sum()) == int(state["pair_slots"].sum()) == slots
        and int(state["rank_counts"][:, 1].sum()) == state["fallback_slots"]
        and state["legal_slots"] == 1344000, "sampling/coverage totals differ from original-loop budget")
    csv_new(path / "TRAIN_matched_batch_diagnostics.csv", state["telemetry"])
    csv_new(path / "TRAIN_sampled_rival_ranks.csv", (dict(ft_seed=seed, epoch=e + 1, nontrue_rank=r,
        selected_slots=int(state["rank_counts"][e, r])) for e in range(20) for r in range(1, 200)))
    csv_new(path / "TRAIN_candidate_pool_sizes.csv", (dict(candidate_pool_size=count,
        selected_slots=int(state["candidate_counts"][count])) for count in range(1, 200)))
    csv_new(path / "TRAIN_actual_sampled_rival_pairs.csv", (dict(y=y, sampled_rival=r,
        image_concept_exposures=int(state["pair_slots"][y, r])) for y in range(200) for r in range(200)
        if state["pair_slots"][y, r] > 0))
    for scope, count in (("class", 200), ("concept", 112)):
        csv_new(path / ("TRAIN_matched_" + scope + "_coverage.csv"), (dict(index=k,
            sampled_slots=int(state[scope + "_slots"][k]), fallback_slots=int(state[scope + "_fallback"][k])) for k in range(count)))
    files = ("TRAIN_matched_batch_diagnostics.csv", "TRAIN_sampled_rival_ranks.csv", "TRAIN_candidate_pool_sizes.csv",
        "TRAIN_actual_sampled_rival_pairs.csv", "TRAIN_matched_class_coverage.csv", "TRAIN_matched_concept_coverage.csv",
        "TRAIN_Top1_mask_reference_pair_counts.csv")
    json_new(path / "MATCHED_IDENTITY.json", dict(variant="RANDOM_MATCHED", stagea_seed=0, ft_seed=seed,
        internal_arm="D_reused_Context_loss_path_NOT_original_HARD", objective_calls=state["calls"],
        same_state_HARD_slots=state["HARD_slots"], actual_slots=slots, fallback_slots=state["fallback_slots"],
        changed_rival_slots=state["changed_rivals"], fallback_fraction=state["fallback_slots"] / slots if slots else None,
        actual_coverage_of_legal_slots=slots / state["legal_slots"], auxiliary_active_batches=state["active_batches"],
        pre_optimizer_matched_D_B_receipts=state["matched_D_rows"], cross_trajectory_coverage_claim=False,
        gradient_magnitude_matched=False, original_code_object_reused=True, original_globals_unchanged=True,
        diagnostic_sha256={name: sha(path / name) for name in files}, checkpoint_sha256=audit["checkpoint_sha256"],
        RUN_sha256=sha(out / "RUN.json"), TECHNICAL_PASS_sha256=sha(out / "TECHNICAL_PASS.json"),
        TRAIN_U_concept_GT_used=0, VAL_opened=False, TEST_opened=False))


def run(p, out, device_name):
    c, source, repeat, mp, inherited, guard = context(p, out, "FORMAL_TRAIN")
    with guard:
        data = prepare(p, out, c, source, repeat, mp, inherited, guard)
        verify_native(p, out)
        from multi_competitor_c3t.method import runtime, environment
        from concept_consistent_reweight.native import restore_clean
        from concept_consistent_reweight.audit import verify_state
        device = runtime(device_name)
        require(environment(device) == data["cache_audit"]["environment"], "historical numerical environment changed")
        teacher, original = restore_clean(c, source, 0, device)
        plan = dict(repeat, D="original_B_objective + 0.1*same_state_Top1_mask_sign_mean_softplus_with_per_slot_uniform_legal_alternative_rival",
            extra_weight=.1, B_seeds=dict(repeat["B_seeds"]))
        plan["B_seeds"]["0"] = dict(training_audit_sha256=repeat["seed0_reference_B"]["training_audit_sha256"], directory=repeat["original_B_run"])
        for seed in range(4):
            if completed(out, seed, data) is not None:
                print("REUSE_COMPLETE_RANDOM_MATCHED", seed, "additional_updates=0", flush=True)
                continue
            prepare_seed_directory(out, seed)
            function, state = bind_loop(seed, data)
            schedule, schedule_audit, baseline = data["inputs"][seed]
            audit = function(seed, "D", c, source, out, data["rows"], data["labels"], data["legal"], data["targets"],
                data["cache"], data["cache_audit"], schedule, schedule_audit, teacher, original, device,
                baseline, plan, data["attrs"], data["attr_meta"])
            save_sampling(out, seed, state, audit)
            state["last_bundle"] = None
            del state, function
            verify_state(teacher, original)
        require(finish_all(out, data) is not None, "all four endpoints required")
        guard.clean()
        print("RANDOM_MATCHED_ALL4_FIXED_EPOCH20_COMPLETE no VAL/TEST", out, flush=True)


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

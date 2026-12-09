"""Owner-only fixed epoch20 CR-FI evaluation against unchanged B and F0."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback
import zipfile

from .method import (ROOT,B_RUN,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,setup,config,init_run,
    Guard,load_train,load_feature_cache,schedule_plan,runtime,environment,sources,make_student,assert_frozen)


def load_final(arm,output,c,source,gate,original,device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    model,initial = make_student(c,source,arm,device)
    del initial
    path = output/arm/"model_epoch20.pt"
    require(sha(path) == gate["checkpoint_sha256"][arm],"final CR-FI checkpoint changed")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm and packed["seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
        and packed["adapter_config"] == c["adapters"][arm] and packed["fusion_interface"] == c["fusion_interfaces"][arm]
        and packed["cache_sha256"] == gate["cache_sha256"] and packed["schedule_sha256"] == gate["schedule_sha256"]
        and packed["training_source_sha256"] == read_json(output/"RUN.json")["training_source_sha256"],"wrong fixed final CR-FI identity")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == (4 if arm == "C" else 115),
            "unexpected original/adapter state layout")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    verify_state(model.core,original,frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    return model,packed


def val_features(c,rows,labels,output):
    import numpy as np
    path = B_RUN/"evaluation/VAL_DINO_features.npz"
    audit = read_json(B_RUN/"evaluation/VAL_DINO_cache_audit.json")
    require(sha(path) == c["reference_B"]["VAL_cache_sha256"] == audit["cache_sha256"]
        and audit["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and audit["encoder_weights_sha256"] == c["dino"]["weights_sha256"]
        and audit["created_only_after_all_epoch20_students"] is True
        and audit["used_for_training_or_selection"] is False,"not B's certified final-only VAL feature cache")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],np.asarray([r["image_sha256"] for r in rows]))
        values = data["features"]
    require(values.shape == (1198,768) and values.dtype == np.float32 and np.isfinite(values).all(),"invalid VAL feature cache")
    return values,dict(source=path.relative_to(ROOT).as_posix(),sha256=audit["cache_sha256"],
        current_run_first_read_after_both_C_D_epoch20=True,official_identity_sha256=c["dino"]["identity_sha256"],
        reused_from_successful_B=True,new_DINO_forwards=0,TEST_opened=False)


def replay_B(values,rows,labels,c):
    import numpy as np
    path = B_RUN/"evaluation/VAL_predictions.npz"
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["B_logits"].argmax(1),values["logits"].argmax(1))
        np.testing.assert_allclose(data["B_logits"],values["logits"],atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
        np.testing.assert_allclose(data["B_p"],values["p"],atol=c["replay_p_atol"],rtol=0)
        maximum = float(np.abs(data["B_logits"]-values["logits"]).max())
    return dict(status="PASS",all1198_B_top1_reproduced=True,maximum_logit_error=maximum,
        B_checkpoint_sha256=c["reference_B"]["checkpoint_sha256"],prior_prediction_file_sha256=sha(path))


def decide(deltas):
    lookup = {(r["candidate"],r["reference"]):r for r in deltas}
    primary = [lookup[("D",ref)] for ref in ("C","B")]
    supported = all(row["Overall_delta_pp"] > 0 and row["Macro_F1_delta_pp"] > 0 for row in primary)
    concept_drop = lookup[("D","B")]["ClassLevel_native_concept_accuracy_delta_pp"] < 0
    return dict(verdict="FIXED_SEED0_ROUTING_SIGNAL_REQUIRES_INDEPENDENT_CONFIRMATION" if supported
                         else "NO_INDEPENDENT_ROUTING_SIGNAL_STOP_NO_SEARCH",
        rule="D must exceed both C and unchanged B in Overall AND task Macro-F1",
        fixed_before_new_VAL=True,D_beats_C_and_B_in_both_task_metrics=supported,
        ClassLevel_concept_accuracy_declines_vs_B=concept_drop,
        C_adapter_parameters=256128,D_adapter_parameters=255488,B_adapter_parameters=395264,
        D_minus_C_parameters=-640,D_relative_difference_vs_C=-640/256128,D_has_more_parameters_than_C=False,
        exact_parameter_matching=False,larger_pretraining_or_training_budget_not_used=True,
        attribution_limit="C/D differ in routing and factorization; D has640 fewer adapter parameters (~0.25%). A positive paired result is a research signal, not causal or statistical confirmation",
        no_paper_or_semantic_faithfulness_claim=True,no_KD_synthesis_or_parameter_search=True,no_automatic_followup=True)


def bundle(output,report):
    paths = [output/name for name in ("RUN.json","resolved_protocol.json","TRAIN_manifest.csv","train_identity.json",
        "concept_order.json","student_environment.json","BORROWED_TRAIN_cache.json","BORROWED_TRAIN_schedule.json",
        "ALL_TRAINING_COMPLETE.json","FINAL_EVALUATION_COMPLETE.json")]
    paths += [p for p in (output/"source_snapshot").rglob("*") if p.is_file()]
    for arm in ("C","D"):
        paths += [output/arm/name for name in ("initialization_and_scope.json","training_audit.json","parameter_audit.json",
            "zero_adapter_C0_replay.json","gradient_and_freeze_audit.json","epoch_curves.csv","batch_receipts.csv","TRAIN_200_class_exposures.csv")]
    paths += [p for p in report.rglob("*") if p.is_file() and p.suffix in {".md",".json",".csv",".py"}
              and p.name != "bundle_input_sha256.json"]
    target = output/"CR_FI_SEED0_RESULTS_LITE.zip"
    require(not target.exists(),"result archive already exists")
    identities = {p.relative_to(output).as_posix():sha(p) for p in paths}
    manifest = report/"bundle_input_sha256.json"
    if manifest.exists():
        require(read_json(manifest) == identities,"bundle inputs changed")
    else:
        json_new(manifest,identities)
    paths.append(manifest)
    temporary = output/("CR_FI_SEED0_RESULTS_LITE.zip.part_"+str(time.time_ns()))
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as packed:
        for path in paths:
            packed.write(path,path.relative_to(output).as_posix())
    temporary.rename(target)
    json_new(output/"RESULT_ARCHIVE.json",dict(path=target.name,sha256=sha(target),size_bytes=target.stat().st_size))
    return target


def write_brief(report,metrics,deltas,verdict):
    lines = ["# CR-FI fixed Seed0 results","","Decision: **"+verdict["verdict"]+"**.","",
        "| Model | Overall % | Task Macro-F1 % | Balanced % | ClassConcept % | Concept Macro-F1 % |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        values = [100*row[k] for k in ("Overall","Macro_F1","Balanced","ClassLevel_native_concept_accuracy","ClassLevel_native_concept_macro_F1")]
        lines.append("| "+row["model"]+" | "+" | ".join(f"{v:.4f}" for v in values)+" |")
    lines += ["","| Comparison | Overall pp | Task Macro-F1 pp | ClassConcept pp | Corrected | Added errors | Net |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
                     f'{row["ClassLevel_native_concept_accuracy_delta_pp"]:.4f} | {row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["",verdict["rule"],
        "C: frozen ResNet fc1000 output + LN(DINO768)->Linear144->zero-initialized Linear1000; then original contexts. New Linear layers have no bias.",
        "D: original activated64-D contexts + independent zero-initialized32->64 routes of shared LN(DINO768)->Linear32. New Linear layers have no bias.",
        "Both use only original F0 two-view CE, .1 primary legal600L BCE and .05 frozenC0 KL(T=1).",
        "C=256128, D=255488 adapter parameters; D has640 (~0.25%) fewer than C. B has395264. New C/D Linear layers are bias-free.",
        "All methods share the same certified DINO cache, TRAIN images/views/RNG and1500 updates. No new pretraining or DINO passes.",
        "A positive D-C/D-B result is a single-seed signal under a small parameter mismatch, not an isolated causal proof of routing.",
        "All logits are reconstructed from native z[112,32] through the unchanged3584->200 head. No explicit post-concept visual shortcut.",
        "Continuous positive/negative contexts still carry visual information; this does not prove a112-probability-only semantic bottleneck.",
        "Concept metrics are against preprocessed CLASS-level attributes, not image-level Oracle truth or causal faithfulness.",
        "Full VAL1198 is primary; the inherited TRAIN3340/VAL3310 same-byte duplicate has separate1197 sensitivity.",
        "If unsupported, stop without loss, KD, synthesis, rank, width or epoch search. No automatic new experiment.",""]
    with (report/"RESULTS.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def execute(output,c,source,device_name,report_tag):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import infer,task_metrics,concept_metrics,verify_c0_replay,compare
    from dino_sscbe.evaluate import load_final as load_unchanged_B,infer_adapter
    from .train import finish_gate
    guard = Guard(c,source,output)
    train_rows,train_labels,_,_,names = load_train(c,source,guard,output)
    _,cache_audit = load_feature_cache(output,c,train_rows,train_labels)
    _,schedule_audit = schedule_plan(output,c)
    require(finish_gate(output,c,cache_audit["cache_sha256"],schedule_audit["sha256"]),"finish both C/D epoch20 before any VAL access")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    complete = output/"FINAL_EVALUATION_COMPLETE.json"
    if complete.exists():
        done = read_json(complete)
        report = output/done["report_directory"]
        require(sha(report/"evaluation_audit.json") == done["evaluation_audit_sha256"]
                and sha(report/"decision.json") == done["decision_sha256"],"completed report changed")
        target = output/"CR_FI_SEED0_RESULTS_LITE.zip"
        if target.exists():
            require(sha(target) == read_json(output/"RESULT_ARCHIVE.json")["sha256"],"result archive changed")
        else:
            target = bundle(output,report)
        print("REUSE_COMPLETE_EVALUATION additional_VAL_forwards=0",flush=True)
        print("RETURN_FILE",target,flush=True)
        return
    require(report_tag and len(report_tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in report_tag),
            "simple report-tag required")
    report = output/report_tag
    require(not report.exists(),"report exists; output-only repair may use new --report-tag")
    report.mkdir()
    snapshot = report/"evaluation_source_snapshot"
    snapshot.mkdir()
    for filename in ("evaluate.py","README_RUN_BY_OWNER.md"):
        with (snapshot/filename).open("xb") as stream:
            stream.write((ROOT/"cr_fi"/filename).read_bytes())
    device = runtime(device_name)
    require(environment(device) == read_json(output/"student_environment.json")
            == read_json(B_RUN/"student_environment.json"),"current/C/D/B environment changed")
    guard.phase = "EVALUATION_ONLY"
    rows,truth,overlap = load_val_for_evaluation(c,source,train_rows,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    features,feature_audit = val_features(c,rows,labels,output)
    c0,original = restore_clean(c,source,0,device)
    predictions,scores,concept_scores,perclass,timing,checkpoints,matrices = {},{},{},{},{},{},{}
    metrics,classes,concept_details,images,sensitivity = [],[],[],[],[]
    bconfig = read_json(ROOT/"dino_sscbe/protocol.json")
    bgate = read_json(B_RUN/"ALL_TRAINING_COMPLETE.json")
    require(bgate["checkpoint_sha256"]["B"] == c["reference_B"]["checkpoint_sha256"],"old B completion marker mismatch")
    keep = ids != "3310"
    started = time.perf_counter()
    for name in ("C0","F0","B","C","D"):
        packed = None
        if name == "C0":
            model = c0
            predictions[name],timing[name] = infer(model,rows,c,device,verify_every_batch=True)
            verify_c0_replay(predictions[name],rows,c,source,report)
            verify_state(c0,original)
            checkpoint_path,checkpoint_sha = source["checkpoint"],source["checkpoint_sha256"]
        elif name == "F0":
            model,initial = restore_clean(c,source,0,device)
            del initial
            path = ROOT/c["historical_F0"]["checkpoint"]
            packed = torch.load(path,map_location="cpu",weights_only=True)
            require(sha(path) == c["historical_F0"]["checkpoint_sha256"]
                and packed["protocol"] == c["historical_F0"]["protocol"] and packed["arm"] == "F0"
                and packed["epoch"] == 20 and packed["global_step"] == 1500 and packed["seed"] == 0
                and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"],"not certified ordinary F0")
            model.load_state_dict(packed["state_dict"],strict=True)
            verify_state(model,original,frozen_only=True)
            model.eval().requires_grad_(False)
            assert_frozen_modes(model,teacher=True)
            predictions[name],timing[name] = infer(model,rows,c,device)
            verify_state(model,packed["state_dict"])
            checkpoint_path,checkpoint_sha = c["historical_F0"]["checkpoint"],sha(path)
        else:
            if name == "B":
                model,packed = load_unchanged_B("B",B_RUN,bconfig,source,bgate,original,device)
                checkpoint_path,checkpoint_sha = c["reference_B"]["checkpoint"],c["reference_B"]["checkpoint_sha256"]
            else:
                model,packed = load_final(name,output,c,source,gate,original,device)
                checkpoint_path = (output/name/"model_epoch20.pt").relative_to(ROOT).as_posix()
                checkpoint_sha = gate["checkpoint_sha256"][name]
            predictions[name],timing[name] = infer_adapter(model,rows,c,features,device)
            verify_state(model.core,packed["state_dict"])
            verify_state(model.adapter,packed["adapter_state_dict"])
            if name == "B":
                json_new(report/"unchanged_B_replay.json",replay_B(predictions[name],rows,labels,c))
        values = predictions[name]
        scores[name],perclass[name],matrices[name] = task_metrics(labels,values["logits"])
        concept_scores[name],details = concept_metrics(values["p"],truth)
        metrics.append(dict(model=name,**{k:v for k,v in scores[name].items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=concept_scores[name]["accuracy"],
            ClassLevel_native_concept_macro_F1=concept_scores[name]["macro_F1"]))
        for row in perclass[name]:
            subset = labels == row["class_id"]
            classes.append(dict(model=name,class_name=names[row["class_id"]],
                ClassLevel_native_concept_accuracy=float(((values["p"][subset]>=.5) == truth[subset].astype(bool)).mean()),**row))
        concept_details.extend(dict(model=name,annotation_scope="preprocessed_CLASS_level_VAL_reporting_only",**row) for row in details)
        images.extend(dict(model=name,image_id=row["image_id"],class_id=int(labels[i]),physical_key=row["physical_key"],
            prediction=int(values["logits"][i].argmax()),correct=bool(values["logits"][i].argmax() == labels[i]),
            ClassLevel_native_concept_accuracy=float(((values["p"][i]>=.5) == truth[i].astype(bool)).mean()))
            for i,row in enumerate(rows))
        sub,_,_ = task_metrics(labels[keep],values["logits"][keep])
        sub_concept,_ = concept_metrics(values["p"][keep],truth[keep])
        sensitivity.append(dict(model=name,excluded_VAL_image_id="3310",
            **{k:v for k,v in sub.items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=sub_concept["accuracy"],ClassLevel_native_concept_macro_F1=sub_concept["macro_F1"]))
        checkpoints[name] = dict(path=checkpoint_path,sha256=checkpoint_sha,strict=True)
        if name != "C0":
            del model,packed
            torch.cuda.empty_cache()
        print("FIXED_FINAL_VAL_COMPLETE",name,"1198 images",flush=True)
    verify_state(c0,original)
    del c0
    torch.cuda.empty_cache()
    deltas,changes,class_changes,concept_changes = [],[],[],[]
    for candidate,reference in (("D","C"),("D","B"),("D","F0"),("C","B"),("C","F0")):
        delta,details = compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        delta["ClassLevel_native_concept_macro_F1_delta_pp"] = 100*(concept_scores[candidate]["macro_F1"]-concept_scores[reference]["macro_F1"])
        deltas.append(delta)
        changes.extend(details)
        for cls in range(200):
            new,old = perclass[candidate][cls],perclass[reference][cls]
            class_changes.append(dict(candidate=candidate,reference=reference,class_id=cls,class_name=names[cls],
                accuracy_delta_pp=100*(new["accuracy"]-old["accuracy"]),F1_delta_pp=100*(new["F1"]-old["F1"]),
                net_corrected=new["correct"]-old["correct"]))
        old = (predictions[reference]["p"]>=.5) == truth.astype(bool)
        new = (predictions[candidate]["p"]>=.5) == truth.astype(bool)
        corrected,worsened = ~old & new,old & ~new
        concept_changes.extend(dict(candidate=candidate,reference=reference,image_id=row["image_id"],
            corrected_concepts=int(corrected[i].sum()),worsened_concepts=int(worsened[i].sum()),
            net_corrected_concepts=int(corrected[i].sum()-worsened[i].sum())) for i,row in enumerate(rows))
    verdict = decide(deltas)
    csv_new(report/"metrics.csv",metrics)
    csv_new(report/"paired_deltas.csv",deltas)
    csv_new(report/"paired_image_changes.csv",changes)
    csv_new(report/"VAL_image_predictions.csv",images)
    csv_new(report/"all_200_class_metrics.csv",classes)
    csv_new(report/"all_200_class_deltas.csv",class_changes)
    csv_new(report/"ClassLevel_all_112_native_concept_metrics.csv",concept_details)
    csv_new(report/"ClassLevel_concept_image_changes.csv",concept_changes)
    csv_new(report/"VAL1197_duplicate_sensitivity.csv",sensitivity)
    parameters = {arm:read_json(output/arm/"parameter_audit.json") for arm in ("C","D")}
    require(parameters["C"]["original_core_total"] == parameters["D"]["original_core_total"]
            and parameters["C"]["original_native_trainable"] == parameters["D"]["original_native_trainable"],
            "native model parameter structures differ")
    parameter_rows = []
    for name in ("F0","B","C","D"):
        adapter_count = 0 if name == "F0" else c["reference_B"]["adapter_parameters"] if name == "B" else c["adapter_parameters"][name]
        native_count = parameters["C"]["original_native_trainable"]
        core_count = parameters["C"]["original_core_total"]
        parameter_rows.append(dict(model=name,adapter_parameters=adapter_count,native_trainable=native_count,
            total_trainable=native_count+adapter_count,total_student_parameters=core_count+adapter_count,
            epochs=20,optimizer_updates=1500,
            DINO_pretraining="not_used" if name == "F0" else c["dino"]["weights_sha256"],
            shared_cached_DINO_encoder_excluded_from_student_parameter_count=True))
    csv_new(report/"model_parameter_comparison.csv",parameter_rows)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,
        **{name+"_"+key:v for name,values in predictions.items() for key,v in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"borrowed_final_VAL_cache_audit.json",feature_audit)
    json_new(report/"split_access_and_inherited_overlap.json",overlap)
    json_new(report/"native_logits_path_audit.json",dict(
        C="frozen_ResNet_fc1000 + Linear144_to1000(Linear768_to144(LayerNorm(hD))) -> original112context_generators",
        D="original112activated_contexts + independent112xLinear32_to64(sharedLinear768_to32(LayerNorm(hD)))",
        common="augmented64D_context -> existing_prob_generator_and_sigmoid -> existing_positive_negative32D_embeddings -> native_z112x32 -> flatten3584 -> existing_c2y200",
        every_batch_logits_reconstructed_only_from_native_z=True,no_post_concept_visual_classification_shortcut=True,
        DINO_class_logits_or_extra_distillation_losses_used=False,
        continuous_contexts_still_carry_visual_information=True,semantic_probability_only_bottleneck_proven=False))
    json_new(report/"decision.json",verdict)
    guard.clean()
    json_new(report/"evaluation_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,checkpoints=checkpoints,
        all_new_C_D_epoch20_before_VAL=True,B_code_weights_reports_unchanged=True,
        exact_B_TRAIN_views_cache_schedule_and_1500_update_budget=True,new_DINO_forwards=0,
        new_DINO_weights_or_pretraining=False,TRAIN_U_concept_GT_used=0,TEST_opened=False,
        VAL_concepts_for_final_class_level_metrics_only=True,no_best_epoch_or_hyperparameter_search=True,
        evaluation_source_sha256=sources(),timing=timing,seconds=time.perf_counter()-started,
        access_violations=guard.events))
    write_brief(report,metrics,deltas,verdict)
    json_new(complete,dict(status="COMPLETE",report_directory=report_tag,
        evaluation_audit_sha256=sha(report/"evaluation_audit.json"),decision_sha256=sha(report/"decision.json")))
    target = bundle(output,report)
    print("DECISION",verdict["verdict"],flush=True)
    print("RESULT_DIRECTORY",report,flush=True)
    print("RETURN_FILE",target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",default="cr_fi/runs/seed0")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--report-tag",default="evaluation",help="failed-export output-only repair; no retraining or tuning")
    args = parser.parse_args()
    output = setup(run_dir=args.run_dir)
    try:
        c,source = config()
        init_run(output,c)
        execute(output,c,source,args.device,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_evaluation_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),training_resumed=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

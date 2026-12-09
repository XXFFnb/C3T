"""Owner-only unified final epoch20 evaluation and compact result delivery."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback
import zipfile

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,setup,config,init_run,
    Guard,load_train,runtime,environment,sources,load_feature_cache,load_dino,make_student,assert_frozen)


def load_final(arm,output,c,source,gate,original,device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    model,initial = make_student(c,source,arm,device)
    del initial
    path = output/arm/"model_epoch20.pt"
    require(sha(path) == gate["checkpoint_sha256"][arm],"final student checkpoint changed")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm and packed["seed"] == 0
            and packed["epoch"] == 20 and packed["global_step"] == 1500
            and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
            and packed["adapter_config"] == c["adapter"] and packed["fusion_interface"] == c["fusion_interface"]
            and packed["cache_sha256"] == gate["cache_sha256"] and packed["schedule_sha256"] == gate["schedule_sha256"]
            and packed["training_source_sha256"] == read_json(output/"RUN.json")["training_source_sha256"],
            "not the fixed certified final adapter checkpoint")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4,"unexpected old/new state layout")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.core,original,frozen_only=True)
    verify_state(model.adapter,packed["adapter_state_dict"])
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    return model,packed


def infer_adapter(model,rows,c,hD,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    probabilities,logits = [],[]
    maximum_head_error = 0.
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            np.testing.assert_array_equal(indices.numpy(),np.arange(step*64,step*64+len(indices)))
            values = model(images.to(device),torch.from_numpy(hD[indices.numpy()]).to(device))
            require(values["p"].shape == (len(indices),112)
                    and torch.isfinite(values["p"]).all() and torch.isfinite(values["logits"]).all(),
                    "invalid native adapter VAL outputs")
            # This identity rules out an explicit visual/class-logit addition after z.
            rebuilt = model.core.c2y_model(values["z"].flatten(1))
            torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)
            maximum_head_error = max(maximum_head_error,float((rebuilt-values["logits"]).abs().max()))
            probabilities.append(values["p"].cpu().numpy())
            logits.append(values["logits"].cpu().numpy())
    torch.cuda.synchronize(device)
    return dict(p=np.concatenate(probabilities),logits=np.concatenate(logits)),dict(
        elapsed_seconds=time.perf_counter()-started,native_z_shape=[112,32],native_head_input=3584,task_classes=200,
        every_batch_logits_reconstructed_only_from_native_z=True,max_reconstructed_head_error=maximum_head_error,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))


def final_val_dino(output,c,rows,labels,device,report,gate):
    import numpy as np
    from rced.method import teacher_features
    from concept_consistent_reweight.audit import state_sha
    encoder,meta = load_dino(c,output,device)
    features = teacher_features(encoder,rows,c,device)
    require(state_sha(encoder.state_dict()) == meta["encoder_state_sha256"]
            and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),
            "frozen DINO changed during final VAL")
    npz_new(report/"VAL_DINO_features.npz",image_ids=np.asarray([r["image_id"] for r in rows]),labels=labels,
        image_sha256=np.asarray([r["image_sha256"] for r in rows]),features=features)
    json_new(report/"VAL_DINO_cache_audit.json",dict(images=1198,feature_dim=768,split="VAL",
        created_only_after_all_epoch20_students=True,all_students_gate_sha256=sha(output/"ALL_TRAINING_COMPLETE.json"),
        cache_sha256=sha(report/"VAL_DINO_features.npz"),official_identity_sha256=c["dino"]["identity_sha256"],
        encoder_weights_sha256=c["dino"]["weights_sha256"],encoder_frozen_unchanged=True,
        source_content="same_primary_RGB_CenterCrop299_then_DINO_Resize224_ImageNetNormalize",
        used_for_training_or_selection=False,TEST_opened=False))
    del encoder
    import torch
    torch.cuda.empty_cache()
    return features


def historical_visual_reference(c,rows,labels):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics
    ref = c["visual_reference"]
    audit = read_json(ROOT/ref["audit"])
    path = ROOT/ref["predictions"]
    require(sha(path) == ref["predictions_sha256"] == audit["predictions_sha256"]
            and audit["official_identity_sha256"] == c["dino"]["identity_sha256"]
            and audit["weights_sha256"] == c["dino"]["weights_sha256"],
            "historical non-concept DINO probe reference changed")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        logits = data["logits"]
    score,classes,matrix = task_metrics(labels,logits)
    require(all(abs(score[k]-audit["VAL_scores"][k]) < 1e-15 for k in ("Overall","Macro_F1","Balanced","Worst"))
            and abs(score["Overall"]-ref["Overall"]) < 1e-15,"historical DINO probe metrics do not replay")
    return logits,score,classes,matrix,audit


def decision(deltas,c):
    lookup = {(r["candidate"],r["reference"]):r for r in deltas}
    f0,a = lookup[("B","F0")],lookup[("B","A")]
    threshold = c["decision"]["minimum_Overall_gain_pp_over_both_F0_and_A"]
    task_gain = all(d["Overall_delta_pp"] >= threshold and d["Macro_F1_delta_pp"] > 0 for d in (f0,a))
    concept_drop = f0["ClassLevel_native_concept_accuracy_delta_pp"] < 0
    return dict(verdict=("ARCHITECTURE_BASELINE_TASK_GAIN_WITH_CLASS_CONCEPT_TRADEOFF" if task_gain and concept_drop
                         else "ARCHITECTURE_BASELINE_SIGNAL_ONLY" if task_gain
                         else "FEATURE_ADAPTER_NOT_SUPPORTED_STOP_NO_SEARCH"),
        rule="B-F0 and B-A Overall>=1pp, Macro-F1>0; any observed class-concept decline is a reported tradeoff",
        fixed_before_new_VAL=True,task_improvement_over_both_controls=task_gain,
        ClassLevel_concept_accuracy_drop_vs_F0=concept_drop,
        ClassLevel_concept_accuracy_delta_pp_vs_F0=f0["ClassLevel_native_concept_accuracy_delta_pp"],
        supports_simultaneous_task_and_class_concept_metric_improvement=task_gain and not concept_drop,
        semantic_or_causal_concept_faithfulness_proven=False,
        single_seed_only=True,architecture_baseline_not_top_conference_innovation=True,
        external_DINO_information_is_not_DCGFS_synthesis_success=True,
        if_unsupported="fixed protocol may limit use of stronger visual features; this does not establish an inherent SSCBM impossibility",
        no_KD_temperature_loss_or_feature_recombination_search=True,no_automatic_followup=True)


def bundle(output,report):
    paths = [output/name for name in ("RUN.json","resolved_protocol.json","TRAIN_manifest.csv","train_identity.json",
        "concept_order.json","student_environment.json","TRAIN_DINO_cache_audit.json","TRAIN_DINO_view_identity.csv",
        "TRAIN_schedule_audit.json","ALL_TRAINING_COMPLETE.json","FINAL_EVALUATION_COMPLETE.json")]
    paths += [p for p in (output/"source_snapshot").rglob("*") if p.is_file()]
    for arm in ("A","B"):
        paths += [output/arm/name for name in ("initialization_and_scope.json","training_audit.json",
            "epoch_curves.csv","TRAIN_200_class_exposures.csv","gradient_and_freeze_audit.json",
            "zero_adapter_C0_replay.json","batch_receipts.csv")]
    paths += [p for p in report.rglob("*") if p.is_file() and p.suffix in {".md",".json",".csv",".py"}
              and p.name != "bundle_input_sha256.json"]
    target = output/"DINO_SSCBE_SEED0_RESULTS_LITE.zip"
    require(not target.exists(),"result archive already exists")
    manifest = report/"bundle_input_sha256.json"
    identities = {p.relative_to(output).as_posix():sha(p) for p in paths}
    if manifest.exists():
        require(read_json(manifest) == identities,"bundle inputs changed")
    else:
        json_new(manifest,identities)
    paths.append(manifest)
    temporary = output/("DINO_SSCBE_SEED0_RESULTS_LITE.zip.part_"+str(time.time_ns()))
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as packed:
        for path in paths:
            packed.write(path,path.relative_to(output).as_posix())
    temporary.rename(target)
    json_new(output/"RESULT_ARCHIVE.json",dict(path=target.name,sha256=sha(target),size_bytes=target.stat().st_size,
        input_manifest_sha256=sha(manifest)))
    return target


def brief(report,metrics,deltas,verdict):
    lines = ["# DINO-SSCBE fixed Seed0 results","","Decision: **"+verdict["verdict"]+"**.","",
        "Interface correction: frozen ResNet pool512 + adapter768->512 -> existing frozen fc512->1000 -> original contexts.",
        "All original C0 weights are retained. No DINO probe/class logits enter A/B predictions.","",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | ClassLevel native concept % |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        values = [100*row[k] for k in ("Overall","Macro_F1","Balanced","Worst")]
        concept = row["ClassLevel_native_concept_accuracy"]
        lines.append("| "+row["model"]+" | "+" | ".join(f"{v:.4f}" for v in values)+" | "
                     +("NA" if concept is None else f"{100*concept:.4f}")+" |")
    lines += ["","| Comparison | Overall pp | Macro-F1 pp | ClassConcept pp | Corrected | New errors | Net |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
                     f'{row["ClassLevel_native_concept_accuracy_delta_pp"]:.4f} | {row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["",verdict["rule"],
        "A is the same adapter fed with frozen ResNet pool512 plus256zeros; B uses the certified DINO768 features.",
        "The historical DINO linear probe is a non-concept visual reference, not an adapter result or a model component.",
        "Runtime reconstruction checks prove all A/B task logits come from native z[112,32] through the original3584->200 head.",
        "There is no explicit visual shortcut after z. Continuous positive/negative contexts still carry visual information.",
        "Passing through z does not prove that only112 semantic probabilities determine the prediction; implicit semantic bypass cannot be excluded by this experiment.",
        "Concept accuracy uses preprocessed CLASS-level attributes, not image-specific Oracle truth or causal faithfulness.",
        "Any negative class-concept delta is reported as an observed tradeoff, not a claim of statistical significance.",
        "Full original VAL1198 is primary; inherited TRAIN3340/VAL3310 byte duplicate has separate1197 sensitivity.",
        "This is an architectural baseline and one StageA Seed0 only. No innovation, independent-seed or full concept-faithfulness claim.",
        "If unsupported, stop without KD/loss/temperature changes or feature recombination search.",
        "Complete caches, weights and wide NPZ predictions remain local; the transfer ZIP contains only compact evidence.",""]
    with (report/"RESULTS.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def execute(output,c,source,device_name,report_tag):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import infer,task_metrics,concept_metrics,verify_c0_replay,compare
    from .train import schedule_plan,finish_gate
    guard = Guard(c,source,output)
    train_rows,train_labels,permission,concepts,names = load_train(c,source,guard,output)
    _,cache_audit = load_feature_cache(output,c,train_rows,train_labels)
    _,schedule_audit = schedule_plan(output,c)
    require(finish_gate(output,c,cache_audit["cache_sha256"],schedule_audit["sha256"]),
            "finish A and B fixed epoch20 before any VAL feature/prediction")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    complete = output/"FINAL_EVALUATION_COMPLETE.json"
    if complete.exists():
        done = read_json(complete)
        report = output/done["report_directory"]
        require(sha(report/"evaluation_audit.json") == done["evaluation_audit_sha256"]
                and sha(report/"decision.json") == done["decision_sha256"],"completed report changed")
        target = output/"DINO_SSCBE_SEED0_RESULTS_LITE.zip"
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
    require(not report.exists(),"report exists; output-only repair may use a new --report-tag without training")
    report.mkdir()
    snapshot = report/"evaluation_source_snapshot"
    snapshot.mkdir()
    for filename in ("evaluate.py","README_RUN_BY_OWNER.md"):
        with (snapshot/filename).open("xb") as stream:
            stream.write((ROOT/"dino_sscbe"/filename).read_bytes())
    device = runtime(device_name)
    require(environment(device) == read_json(output/"student_environment.json"),"evaluation/training backend differs")
    guard.phase = "EVALUATION_ONLY"
    rows,truth,overlap = load_val_for_evaluation(c,source,train_rows,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    features = final_val_dino(output,c,rows,labels,device,report,gate)
    c0,original = restore_clean(c,source,0,device)
    predictions,scores,concept_scores,per_class,matrices,timing,checkpoints = {},{},{},{},{},{},{}
    metrics,classes,concept_rows,image_rows,sensitivity = [],[],[],[],[]
    keep = ids != "3310"
    started = time.perf_counter()
    for name in ("C0","F0","A","B"):
        packed = None
        if name == "C0":
            model = c0
            predictions[name],timing[name] = infer(model,rows,c,device,verify_every_batch=True)
            verify_c0_replay(predictions[name],rows,c,source,report)
            receipt = dict(checkpoint=source["checkpoint"],checkpoint_sha256=source["checkpoint_sha256"],strict=True)
            verify_state(c0,original)
        elif name == "F0":
            model,initial = restore_clean(c,source,0,device)
            del initial
            path = ROOT/c["historical_F0"]["checkpoint"]
            require(sha(path) == c["historical_F0"]["checkpoint_sha256"],"authentic ordinary F0 weights missing")
            packed = torch.load(path,map_location="cpu",weights_only=True)
            require(packed["protocol"] == c["historical_F0"]["protocol"] and packed["arm"] == "F0"
                    and packed["seed"] == 0 and packed["epoch"] == 20 and packed["global_step"] == 1500
                    and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"],"not authentic fixed F0")
            model.load_state_dict(packed["state_dict"],strict=True)
            verify_state(model,packed["state_dict"])
            verify_state(model,original,frozen_only=True)
            model.eval().requires_grad_(False)
            assert_frozen_modes(model,teacher=True)
            predictions[name],timing[name] = infer(model,rows,c,device)
            verify_state(model,packed["state_dict"])
            receipt = dict(checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),strict=True)
        else:
            model,packed = load_final(name,output,c,source,gate,original,device)
            predictions[name],timing[name] = infer_adapter(model,rows,c,features,device)
            verify_state(model.core,packed["state_dict"])
            verify_state(model.adapter,packed["adapter_state_dict"])
            receipt = dict(checkpoint=(output/name/"model_epoch20.pt").relative_to(ROOT).as_posix(),
                           checkpoint_sha256=gate["checkpoint_sha256"][name],strict=True)
        values = predictions[name]
        scores[name],per_class[name],matrices[name] = task_metrics(labels,values["logits"])
        concept_scores[name],details = concept_metrics(values["p"],truth)
        metrics.append(dict(model=name,**{k:v for k,v in scores[name].items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=concept_scores[name]["accuracy"],
            ClassLevel_native_concept_macro_F1=concept_scores[name]["macro_F1"]))
        classes.extend(dict(model=name,class_name=names[r["class_id"]],**r) for r in per_class[name])
        concept_rows.extend(dict(model=name,annotation_scope="preprocessed_CLASS_level_VAL_reporting_only",**r) for r in details)
        image_rows.extend(dict(model=name,image_id=row["image_id"],class_id=int(labels[i]),physical_key=row["physical_key"],
            prediction=int(values["logits"][i].argmax()),correct=bool(values["logits"][i].argmax() == labels[i]),
            ClassLevel_native_concept_accuracy=float(((values["p"][i]>=.5) == truth[i].astype(bool)).mean()))
            for i,row in enumerate(rows))
        sub,_,_ = task_metrics(labels[keep],values["logits"][keep])
        sub_concept,_ = concept_metrics(values["p"][keep],truth[keep])
        sensitivity.append(dict(model=name,excluded_VAL_image_id="3310",
            **{k:v for k,v in sub.items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=sub_concept["accuracy"]))
        checkpoints[name] = receipt
        if name != "C0":
            del model,packed
            torch.cuda.empty_cache()
        print("FINAL_VAL_COMPLETE",name,"images1198",flush=True)
    verify_state(c0,original)
    del c0
    torch.cuda.empty_cache()
    visual_logits,visual_score,visual_classes,visual_matrix,visual_audit = historical_visual_reference(c,rows,labels)
    visual_name = "HISTORICAL_DINO_PROBE_NON_CONCEPT_REFERENCE"
    metrics.append(dict(model=visual_name,**{k:v for k,v in visual_score.items() if k != "worst_class_ids"},
        ClassLevel_native_concept_accuracy=None,ClassLevel_native_concept_macro_F1=None))
    classes.extend(dict(model=visual_name,class_name=names[r["class_id"]],**r) for r in visual_classes)
    matrices[visual_name] = visual_matrix
    deltas,changes,class_deltas,concept_deltas,concept_image_changes = [],[],[],[],[]
    for candidate,reference in (("B","F0"),("B","A"),("A","F0")):
        delta,details = compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        deltas.append(delta)
        changes.extend(details)
        for cls in range(200):
            new,old = per_class[candidate][cls],per_class[reference][cls]
            class_deltas.append(dict(candidate=candidate,reference=reference,class_id=cls,class_name=names[cls],
                support=new["support"],accuracy_delta_pp=100*(new["accuracy"]-old["accuracy"]),
                F1_delta_pp=100*(new["F1"]-old["F1"]),net_corrected=new["correct"]-old["correct"]))
        old = (predictions[reference]["p"]>=.5) == truth.astype(bool)
        new = (predictions[candidate]["p"]>=.5) == truth.astype(bool)
        corrected,worsened = ~old & new,old & ~new
        concept_deltas.append(dict(candidate=candidate,reference=reference,annotated_elements=int(truth.size),
            corrected_elements=int(corrected.sum()),worsened_elements=int(worsened.sum()),
            net_corrected_elements=int(corrected.sum()-worsened.sum()),
            ClassLevel_native_concept_accuracy_delta_pp=100*float(new.mean()-old.mean())))
        concept_image_changes.extend(dict(candidate=candidate,reference=reference,image_id=row["image_id"],
            corrected_concepts=int(corrected[i].sum()),worsened_concepts=int(worsened[i].sum()),
            net_corrected_concepts=int(corrected[i].sum()-worsened[i].sum())) for i,row in enumerate(rows))
    verdict = decision(deltas,c)
    csv_new(report/"metrics.csv",metrics)
    csv_new(report/"paired_deltas.csv",deltas)
    csv_new(report/"paired_image_changes.csv",changes)
    csv_new(report/"VAL_image_predictions.csv",image_rows)
    csv_new(report/"all_200_class_metrics.csv",classes)
    csv_new(report/"all_200_class_deltas.csv",class_deltas)
    csv_new(report/"ClassLevel_all_112_native_concept_metrics.csv",concept_rows)
    csv_new(report/"ClassLevel_concept_paired_deltas.csv",concept_deltas)
    csv_new(report/"ClassLevel_concept_image_changes.csv",concept_image_changes)
    csv_new(report/"VAL1197_duplicate_sensitivity.csv",sensitivity)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,historical_visual_probe_logits=visual_logits,
        **{name+"_"+key:v for name,values in predictions.items() for key,v in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"split_access_and_inherited_overlap.json",overlap)
    json_new(report/"historical_visual_reference.json",visual_audit)
    json_new(report/"native_path_and_shortcut_audit.json",dict(
        all_adapter_logits_c2y_from_native_z_only=True,head_input_dim=3584,concept_blocks=[112,32],classes=200,
        explicit_visual_shortcut_after_concepts=False,DINO_class_logits_in_model=False,
        all_original_context_probability_and_task_layers_retained=True,
        fusion_before_existing_frozen_ResNet_fc=True,
        original_context_input_dim=1000,actual_adapter_output_dim=512,
        continuous_contexts_can_carry_visual_information=True,semantic_probability_only_bottleneck=False,
        implicit_semantic_bypass_excluded_by_this_experiment=False))
    json_new(report/"decision.json",verdict)
    guard.clean()
    json_new(report/"evaluation_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,
        checkpoints=checkpoints,gate_sha256=sha(output/"ALL_TRAINING_COMPLETE.json"),evaluation_source_sha256=sources(),
        all_A_B_fixed_epoch20_before_VAL=True,VAL_DINO_features_created_only_after_training=True,
        model_input_images_and_matched_frozen_features_only=True,no_GT_interventions=True,
        VAL_class_concepts_for_reporting_only=True,TRAIN_U_concept_GT_used=0,TEST_opened=False,
        DINO_probe_reference_never_used_for_training_or_model_selection=True,
        no_best_checkpoint_or_hyperparameter_search=True,environment=environment(device),timing=timing,
        seconds=time.perf_counter()-started,access_violations=guard.events))
    brief(report,metrics,deltas,verdict)
    json_new(complete,dict(status="COMPLETE",report_directory=report_tag,
        evaluation_audit_sha256=sha(report/"evaluation_audit.json"),decision_sha256=sha(report/"decision.json")))
    target = bundle(output,report)
    print("DECISION",verdict["verdict"],flush=True)
    print("RESULT_DIRECTORY",report,flush=True)
    print("RETURN_FILE",target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",default="dino_sscbe/runs/seed0")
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

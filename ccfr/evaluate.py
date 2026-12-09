"""Owner-only fixed epoch20 CCFR evaluation against unchanged B and F0."""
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
    from concept_consistent_reweight.audit import verify_state,state_sha
    model,initial = make_student(c,source,arm,device)
    del initial
    path = output/arm/"model_epoch20.pt"
    require(sha(path) == gate["checkpoint_sha256"][arm],"final CCFR checkpoint changed")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm and packed["seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
        and packed["adapter_config"] == c["adapter"] and packed["Q_config"] == c["late_residual"]
        and packed["gate_config"] == c["gating"]
        and packed["cache_sha256"] == gate["cache_sha256"] and packed["schedule_sha256"] == gate["schedule_sha256"]
        and packed["training_source_sha256"] == read_json(output/"RUN.json")["training_source_sha256"],
        "wrong fixed final CCFR identity")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4
            and len(packed["Q_state_dict"]) == 2 and len(packed["gate_state_dict"]) == (2 if arm == "D" else 0),
            "unexpected original/early/Q/gate state layout")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    model.Q.load_state_dict(packed["Q_state_dict"],strict=True)
    model.gates.load_state_dict(packed["gate_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    verify_state(model.Q,packed["Q_state_dict"])
    verify_state(model.gates,packed["gate_state_dict"])
    verify_state(model.core,original,frozen_only=True)
    require(state_sha(model.state_dict()) == read_json(output/arm/"fixed_TRAIN_gate_audit.json")["final_model_state_sha256"],
            "gate statistics do not describe this final checkpoint")
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    return model,packed


def infer_ccfr(model,rows,c,hD,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    all_values = {k:[] for k in ("p","logits","g","u","base_p")}
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            np.testing.assert_array_equal(indices.numpy(),np.arange(step*64,step*64+len(indices)))
            values = model(images.to(device),torch.from_numpy(hD[indices.numpy()]).to(device))
            rebuilt = model.core.c2y_model(values["z"].flatten(1))
            torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)
            require(values["slots_recomputed"] == 112 and values["p"] is not values["base_p"],
                    "final probabilities reused the pre-late base probabilities")
            for key in all_values:
                require(torch.isfinite(values[key]).all(),"nonfinite final CCFR output")
                all_values[key].append(values[key].cpu().numpy())
    torch.cuda.synchronize(device)
    return {k:np.concatenate(v) for k,v in all_values.items()},dict(
        elapsed_seconds=time.perf_counter()-started,all112_fused_slots_recomputed_each_batch=True,
        final_p_is_not_base_p=True,every_batch_logits_reconstructed_only_from_native_z=True,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))


def image_level_diagnostic(report,predictions,rows,c,guard):
    import numpy as np
    from .method import DIAGNOSTIC_PINS
    for name,expected in DIAGNOSTIC_PINS.items():
        require(sha(ROOT/name) == expected,"unverified image-annotation helper: "+name)
    from image_specific_concept_pilot.annotations import concept_mapping,image_labels
    require(guard.phase == "EVALUATION_ONLY","image-level labels are final reporting only")
    guard.val_ids = {int(r["image_id"]) for r in rows}
    guard.annotation_receipts = []
    mapping = concept_mapping()
    targets,valid,audit = image_labels(rows,mapping,"VAL_REPORTING",guard)
    require(valid.any() and np.isfinite(targets[valid]).all(),"no reliable image-level annotations")
    positive = np.zeros_like(valid)
    positive[valid] = targets[valid] == 1
    metrics,byconcept,byimage = [],[],[]
    support = valid.sum(0)
    for name,values in predictions.items():
        guess = values["p"] >= .5
        correct = (guess == positive) & valid
        tp = (guess & positive & valid).sum(0)
        fp = (guess & ~positive & valid).sum(0)
        fn = (~guess & positive & valid).sum(0)
        f1 = np.divide(2*tp,2*tp+fp+fn,out=np.zeros(112,dtype=float),where=(2*tp+fp+fn)>0)
        metrics.append(dict(model=name,ImageLevel_native_concept_accuracy=float(correct.sum()/valid.sum()),
            ImageLevel_native_concept_macro_F1=float(f1[support>0].mean()),
            valid_elements=int(valid.sum()),supported_concepts=int((support>0).sum()),
            zero_valid_images=int((valid.sum(1)==0).sum()),threshold=.5,
            annotation_scope="RAW_IMAGE_CERTAINTY_3_4_CONSISTENT_VALID_SLOTS_ONLY_NOT_CLASS_LEVEL"))
        for k in range(112):
            byconcept.append(dict(model=name,concept_slot=k,name=mapping[k]["name"],valid_elements=int(support[k]),
                accuracy=float(correct[:,k].sum()/support[k]) if support[k] else None,
                F1=float(f1[k]) if support[k] else None,TP=int(tp[k]),FP=int(fp[k]),FN=int(fn[k])))
        for i,row in enumerate(rows):
            count = int(valid[i].sum())
            byimage.append(dict(model=name,image_id=row["image_id"],valid_concepts=count,
                accuracy=float(correct[i].sum()/count) if count else None))
    csv_new(report/"ImageLevel_concept_metrics.csv",metrics)
    csv_new(report/"ImageLevel_112_concept_metrics.csv",byconcept)
    csv_new(report/"ImageLevel_image_concept_metrics.csv",byimage)
    json_new(report/"ImageLevel_concept_mapping.json",mapping)
    npz_new(report/"ImageLevel_annotation_mask.npz",image_ids=np.asarray([r["image_id"] for r in rows]),targets=targets,valid=valid)
    return dict(status="COMPLETE_PARTIAL_IMAGE_LEVEL_DIAGNOSTIC",annotation_audit=audit,
        helper_sha256={name:sha(ROOT/name) for name in DIAGNOSTIC_PINS},same_mask_for_all_models=True,
        class_attribute_fill=False,interventions=False,used_in_training_or_selection=False,
        TEST_attribute_values_parsed=0,
        global_file_scan_note="Shared registry/annotation text is scanned, but non-VAL values are skipped before interpretation",
        crop_visibility_limit="Annotations describe the original image, not independently verified CenterCrop299 visibility")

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


def decide(deltas,output):
    lookup = {(r["candidate"],r["reference"]):r for r in deltas}
    dc,db,cb = lookup[("D","C")],lookup[("D","B")],lookup[("C","B")]
    task_signal = all(row["Overall_delta_pp"] > 0 and row["Macro_F1_delta_pp"] > 0 for row in (dc,db))
    gate = read_json(output/"D/fixed_TRAIN_gate_audit.json")
    gradient = read_json(output/"D/training_audit.json")
    varying = gate["nonconstant_conditioning_observed"]
    connected = gradient["gate_after_Q_nonzero_steps"] > 0
    b_gradient = gradient["first_nonzero_b_gradient_after_Q_step"] is not None
    if task_signal and varying and connected and b_gradient:
        verdict = "FIXED_SEED0_CONCEPT_CONDITIONING_SIGNAL_ONLY"
    elif task_signal:
        verdict = "TASK_GAIN_WITHOUT_NONCONSTANT_UNCERTAINTY_GATE_EVIDENCE"
    elif cb["Overall_delta_pp"] > 0 and not (dc["Overall_delta_pp"] > 0 and dc["Macro_F1_delta_pp"] > 0):
        verdict = "FULL_LATE_RESIDUAL_GAIN_WITHOUT_CONCEPT_GATE_GAIN"
    elif db["Overall_delta_pp"] <= 0 and cb["Overall_delta_pp"] <= 0:
        verdict = "B_REMAINS_STRONGEST_STOP_NO_SEARCH"
    else:
        verdict = "NO_CLEAR_CONCEPT_CONDITIONING_SIGNAL_STOP_NO_SEARCH"
    return dict(verdict=verdict,rule="D must exceed C and unchanged B in Overall AND task Macro-F1",
        fixed_before_new_VAL=True,task_signal_over_both_controls=task_signal,
        gate_receives_nonzero_gradient_after_Q=connected,b_receives_nonzero_gradient_after_Q=b_gradient,
        final_fixed_TRAIN_sample_varying_uncertainty_response=varying,
        C_Overall_gain_vs_B=cb["Overall_delta_pp"]>0,
        ClassLevel_concept_accuracy_declines_vs_B=db["ClassLevel_native_concept_accuracy_delta_pp"]<0,
        common_added_Q_parameters=769000,Q_rank_upper_bound=768,extra_D_gate_parameters=224,
        single_seed_only=True,no_causal_faithfulness_or_publication_claim=True,
        capacity_attribution="If C improves B without D improving C, attribute evidence to the added full-dimensional late branch/capacity, not concept conditioning",
        no_KD_synthesis_rank_temperature_or_loss_search=True,no_automatic_followup=True)

def bundle(output,report):
    paths = [output/name for name in ("RUN.json","resolved_protocol.json","TRAIN_manifest.csv","train_identity.json",
        "concept_order.json","student_environment.json","BORROWED_TRAIN_cache.json","BORROWED_TRAIN_schedule.json",
        "ALL_TRAINING_COMPLETE.json","FINAL_EVALUATION_COMPLETE.json")]
    paths += [p for p in (output/"source_snapshot").rglob("*") if p.is_file()]
    for arm in ("C","D"):
        paths += [output/arm/name for name in ("initialization_and_scope.json","training_audit.json","parameter_audit.json",
            "zero_adapter_C0_replay.json","gradient_and_freeze_audit.json","epoch_curves.csv","batch_receipts.csv","TRAIN_200_class_exposures.csv",
            "fixed_TRAIN_gate_audit.json","final_TRAIN_gate_by_concept.csv")]
    paths += [p for p in report.rglob("*") if p.is_file() and p.suffix in {".md",".json",".csv",".py"}
              and p.name != "bundle_input_sha256.json"]
    target = output/"CCFR_SEED0_RESULTS_LITE.zip"
    require(not target.exists(),"result archive already exists")
    identities = {p.relative_to(output).as_posix():sha(p) for p in paths}
    manifest = report/"bundle_input_sha256.json"
    if manifest.exists():
        require(read_json(manifest) == identities,"bundle inputs changed")
    else:
        json_new(manifest,identities)
    paths.append(manifest)
    temporary = output/("CCFR_SEED0_RESULTS_LITE.zip.part_"+str(time.time_ns()))
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as packed:
        for path in paths:
            packed.write(path,path.relative_to(output).as_posix())
    temporary.rename(target)
    json_new(output/"RESULT_ARCHIVE.json",dict(path=target.name,sha256=sha(target),size_bytes=target.stat().st_size))
    return target


def write_brief(report,metrics,deltas,verdict):
    lines = ["# CCFR fixed Seed0 results","","Decision: **"+verdict["verdict"]+"**.","",
        "| Model | Overall % | Task Macro-F1 % | Balanced % | Worst % | ClassConcept % | Concept Macro-F1 % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in metrics:
        values = [100*row[k] for k in ("Overall","Macro_F1","Balanced","Worst","ClassLevel_native_concept_accuracy","ClassLevel_native_concept_macro_F1")]
        lines.append("| "+row["model"]+" | "+" | ".join(f"{v:.4f}" for v in values)+" |")
    lines += ["","| Comparison | Overall pp | Task Macro-F1 pp | ClassConcept pp | Corrected | Added errors | Net |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
                     f'{row["ClassLevel_native_concept_accuracy_delta_pp"]:.4f} | {row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["",verdict["rule"],
        "The original B early768->512 residual and frozen512->1000 fc remain intact in both new arms.",
        "Both add the same direct Q(768,1000), initialized to zero and fed by the shared original B LayerNorm768. No32/144 intermediate factorization.",
        "D adds only224 gate parameters. Conditioning u=4*pB*(1-pB) is detached; all112 final concepts are recomputed after fusion.",
        "The Q matrix rank upper bound is768; actual trained full rank is not asserted.",
        "A learned concept-constant a scale is distinguished from fixed-final-model sample-varying uncertainty response through b.",
        "ImageLevel_concept_metrics.csv is a SEPARATE partial high-confidence image-level diagnostic. It is not class-level concept accuracy, Oracle task performance or a training target.",
        "If its source annotations cannot be verified, ImageLevel_concept_audit.json records NOT_COMPUTED rather than substituting class attributes.",
        "All logits are reconstructed only from native z112x32 through the original3584->200 head; no explicit visual classification shortcut.",
        "Continuous contexts still carry visual information. No probability-only semantic/causal bottleneck is established.",
        "Full VAL1198 is primary; known TRAIN3340/VAL3310 byte duplication has separate1197 sensitivity.",
        "A positive result is one fixed StageA Seed0 research signal only. No parameter search or automatic next experiment.",""]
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
        target = output/"CCFR_SEED0_RESULTS_LITE.zip"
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
            stream.write((ROOT/"ccfr"/filename).read_bytes())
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
            predictions[name],timing[name] = (infer_adapter(model,rows,c,features,device) if name == "B"
                else infer_ccfr(model,rows,c,features,device))
            verify_state(model.core,packed["state_dict"])
            verify_state(model.adapter,packed["adapter_state_dict"])
            if name != "B":
                verify_state(model.Q,packed["Q_state_dict"])
                verify_state(model.gates,packed["gate_state_dict"])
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
    for candidate,reference in (("D","C"),("D","B"),("C","B"),("D","F0"),("C","F0")):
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
    verdict = decide(deltas,output)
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
            and parameters["C"]["original_native_trainable"] == parameters["D"]["original_native_trainable"],"native capacity mismatch")
    parameter_rows = []
    for name in ("F0","B","C","D"):
        new_count = 0 if name == "F0" else 395264 if name == "B" else c["parameter_counts"][name+"_total_new"]
        native_count = parameters["C"]["original_native_trainable"]
        parameter_rows.append(dict(model=name,early_adapter=0 if name=="F0" else 395264,
            Q_parameters=769000 if name in ("C","D") else 0,gate_parameters=224 if name=="D" else 0,
            total_trainable=native_count+new_count,total_student_parameters=parameters["C"]["original_core_total"]+new_count,
            Q_rank_upper_bound=768 if name in ("C","D") else None,epochs=20,optimizer_updates=1500))
    csv_new(report/"model_parameter_comparison.csv",parameter_rows)
    csv_new(report/"VAL_gate_by_concept.csv",[
        dict(model=name,concept_slot=k,gate_mean=float(predictions[name]["g"][:,k].mean()),
             gate_std_across_VAL_images=float(predictions[name]["g"][:,k].astype(np.float64).std()),
             gate_min=float(predictions[name]["g"][:,k].min()),gate_max=float(predictions[name]["g"][:,k].max()),
             base_uncertainty_std=float(predictions[name]["u"][:,k].astype(np.float64).std()))
        for name in ("C","D") for k in range(112)])
    try:
        image_audit = image_level_diagnostic(report,predictions,rows,c,guard)
    except (OSError,RuntimeError,ValueError,KeyError) as error:
        image_audit = dict(status="NOT_COMPUTED_ANNOTATION_VERIFICATION_FAILED",error=repr(error),
            class_level_fallback=False,task_metrics_remain_native=True,no_training_or_selection_use=True)
    json_new(report/"ImageLevel_concept_audit.json",image_audit)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,
        **{name+"_"+key:v for name,values in predictions.items() for key,v in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"borrowed_final_VAL_cache_audit.json",feature_audit)
    json_new(report/"split_access_and_inherited_overlap.json",overlap)
    json_new(report/"native_logits_path_audit.json",dict(
        shared="frozen_ResNet_pool512 + original_B_Linear768_to512(shared_LayerNorm(hD)) -> original_frozen_fc512_to1000 -> hB",
        Q="direct_Linear768_to1000(shared_B_LayerNorm(hD)), bias=True, no intermediate factor",
        C="h_k=hB+Q for all112 concepts",
        D="pB from hB -> detach(4*pB*(1-pB)) -> g=1+tanh(a+b*u) -> h_k=hB+g_k*Q",
        final="all112 fused context_generators -> recomputed112 probabilities and positive/negative32D contexts -> native_z112x32 -> original_c2y3584_to200",
        final_base_probability_reuse=False,all_logits_from_native_z_only=True,no_post_concept_visual_shortcut=True,
        gate_condition_detached=True,continuous_contexts_still_carry_visual_information=True,
        new_DINO_forwards=0,probability_only_semantic_bottleneck_proven=False))
    json_new(report/"decision.json",verdict)
    guard.clean()
    json_new(report/"evaluation_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,checkpoints=checkpoints,
        all_new_C_D_epoch20_before_VAL=True,B_code_weights_reports_unchanged=True,
        ImageLevel_diagnostic_status=image_audit["status"],Q_rank_upper_bound=768,extra_D_gate_parameters=224,
        exact_B_TRAIN_views_cache_schedule_and_1500_update_budget=True,new_DINO_forwards=0,
        new_DINO_weights_or_pretraining=False,TRAIN_U_concept_GT_used=0,TEST_opened=False,
        VAL_class_concepts_only_for_final_class_metrics=True,VAL_image_concepts_only_for_separate_diagnostic=True,
        no_best_epoch_or_hyperparameter_search=True,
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
    parser.add_argument("--run-dir",default="ccfr/runs/seed0")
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

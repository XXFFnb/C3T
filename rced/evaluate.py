"""Owner-run final evaluation of fixed F0/A/B/C and the frozen external teacher."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback
import zipfile

from .method import (ROOT, PROTOCOL, require, sha, read_json, json_new, csv_new, npz_new,
                     setup, config, init_run, Guard, load_train, runtime, environment,
                     teacher_plan, load_encoder, teacher_features, source_hashes)


def gate_for_evaluation(output,c,meta):
    from .train import finish_gate
    require(finish_gate(output,c,meta),"finish A/B/C fixed epoch20 before any VAL, including teacher VAL")
    gate = read_json(output/"ALL_STUDENTS_COMPLETE.json")
    require(gate["plan_sha256"] == meta["plan_sha256"] and gate["probe_sha256"] == meta["probe_sha256"],
            "final training/teacher identity mismatch")
    return gate


def load_student(name,c,source,output,gate,device,original):
    import torch
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    model,initial = restore_clean(c,source,0,device)
    del initial
    if name == "C0":
        return model,dict(checkpoint=source["checkpoint"],checkpoint_sha256=source["checkpoint_sha256"],strict=True)
    if name == "F0":
        ref = c["historical_F0"]
        path = ROOT/ref["checkpoint"]
        require(sha(path) == ref["checkpoint_sha256"],"authentic historical F0 checkpoint missing/changed")
        packed = torch.load(path,map_location="cpu",weights_only=True)
        require(packed["protocol"] == ref["protocol"] and packed["arm"] == "F0","not the ordinary Concept-Faithful F0")
    else:
        path = output/name/"model_epoch20.pt"
        require(sha(path) == gate["checkpoint_sha256"][name],"student final checkpoint changed")
        packed = torch.load(path,map_location="cpu",weights_only=True)
        require(packed["protocol"] == PROTOCOL and packed["arm"] == name
                and packed["student_plan_sha256"] == gate["plan_sha256"]
                and packed["teacher_probe_sha256"] == gate["probe_sha256"]
                and packed["training_code_sha256"] == read_json(output/"RUN.json")["training_code_sha256"],
                "wrong fixed student/teacher/plan binding")
    require(packed["seed"] == 0 and packed["epoch"] == 20 and packed["global_step"] == 1500
            and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"],
            "wrong initialization or final student epoch")
    require(len(packed["state_dict"]) == 450,"incomplete SSCBM checkpoint")
    model.load_state_dict(packed["state_dict"],strict=True)
    verify_state(model,packed["state_dict"])
    verify_state(model,original,frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen_modes(model,teacher=True)
    receipt = dict(checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),
                   protocol=packed["protocol"],epoch=20,global_step=1500,strict=True)
    return model,receipt


def teacher_final_val(output,c,rows,labels,device,gate):
    import numpy as np
    import torch
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.evaluation import task_metrics
    audit_path = output/"teacher/final_VAL_audit.json"
    prediction_path = output/"teacher/final_VAL_logits.npz"
    probe_audit = read_json(output/"teacher/probe_audit.json")
    require(environment(device) == probe_audit["environment"],"final teacher evaluation backend changed")
    if audit_path.is_file():
        audit = read_json(audit_path)
        require(audit["status"] == "COMPLETE" and audit["probe_sha256"] == gate["probe_sha256"]
                and audit["official_identity_sha256"] == sha(output/"teacher/assets/official_identity.json")
                and audit["all_students_gate_sha256"] == sha(output/"ALL_STUDENTS_COMPLETE.json")
                and audit["predictions_sha256"] == sha(prediction_path),"final teacher VAL identity changed")
        with np.load(prediction_path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["labels"],labels)
            np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
            return data["logits"],audit
    require(not prediction_path.exists(),"partial teacher VAL export; preserve files and request output-only repair")
    started = time.perf_counter()
    encoder,official = load_encoder(output,c,device)
    initial_encoder = state_sha(encoder.state_dict())
    require(initial_encoder == read_json(output/"teacher/train_features_audit.json")["encoder_state_sha256"],
            "final VAL encoder is not the TRAIN feature encoder")
    features = teacher_features(encoder,rows,c,device)
    require(state_sha(encoder.state_dict()) == initial_encoder
            and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),
            "teacher encoder changed during final VAL")
    del encoder
    torch.cuda.empty_cache()
    path = output/"teacher/probe_epoch100.pt"
    require(sha(path) == gate["probe_sha256"] == probe_audit["checkpoint_sha256"],"wrong teacher probe")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["epoch"] == 100 and packed["global_step"] == 1900
            and packed["input_features_sha256"] == probe_audit["features_sha256"]
            and packed["official_identity_sha256"] == sha(output/"teacher/assets/official_identity.json")
            and packed["probe_config"] == c["teacher"]["probe"],"not fixed TRAIN-only final probe")
    probe = torch.nn.Linear(768,200)
    require(set(packed["state_dict"]) == {"weight","bias"}
            and packed["state_dict"]["weight"].shape == (200,768)
            and packed["state_dict"]["bias"].shape == (200,),"wrong linear probe structure")
    probe.load_state_dict(packed["state_dict"],strict=True)
    probe.eval().requires_grad_(False).to(device)
    initial_probe = state_sha(probe.state_dict())
    with torch.no_grad():
        logits = torch.cat([probe(torch.from_numpy(features[start:start+256]).to(device))
                            for start in range(0,len(rows),256)]).cpu().numpy()
    require(np.isfinite(logits).all() and state_sha(probe.state_dict()) == initial_probe
            and all(p.grad is None for p in probe.parameters()),"frozen teacher probe changed")
    del probe,packed,features
    torch.cuda.empty_cache()
    scores,classes,_ = task_metrics(labels,logits)
    ids = np.asarray([r["image_id"] for r in rows])
    npz_new(prediction_path,image_ids=ids,labels=labels,logits=logits)
    csv_new(output/"teacher/final_VAL_200_class_metrics.csv",classes)
    keep = ids != "3310"
    sensitivity,_,_ = task_metrics(labels[keep],logits[keep])
    audit = dict(status="COMPLETE",VAL_images=1198,VAL_scores=scores,
        VAL1197_duplicate_sensitivity=sensitivity,teacher_TRAIN_accuracy=probe_audit["teacher_TRAIN_accuracy"],
        teacher_reliable_TRAIN_images=probe_audit["reliable_images"],
        probe_sha256=sha(path),official_identity_sha256=sha(output/"teacher/assets/official_identity.json"),
        weights_sha256=official["weights_sha256"],encoder_state_sha256=initial_encoder,
        probe_state_sha256=initial_probe,predictions_sha256=sha(prediction_path),
        all_students_gate_sha256=sha(output/"ALL_STUDENTS_COMPLETE.json"),
        teacher_final_epoch=100,student_all_fixed_epoch20_before_teacher_VAL=True,
        teacher_VAL_used_for_tuning_or_checkpoint_selection=False,encoder_and_probe_bitwise_unchanged=True,
        no_GT_in_model_inputs=True,TEST_opened=False,seconds=time.perf_counter()-started)
    json_new(audit_path,audit)
    return logits,audit


def decide(deltas,c):
    lookup = {(r["candidate"],r["reference"]):r for r in deltas}
    a,b,f0 = [lookup[("C",name)] for name in ("A","B","F0")]
    beats_a = a["Overall_delta_pp"] > 0 and a["Macro_F1_delta_pp"] > 0
    beats_b = b["Overall_delta_pp"] > 0 and b["Macro_F1_delta_pp"] > 0
    meaningful = f0["Overall_delta_pp"] >= c["meaningful_overall_gain_pp"] and f0["Macro_F1_delta_pp"] > 0
    supported = beats_a and beats_b and meaningful
    return dict(verdict=("SINGLE_SEED_SIGNAL_ONLY_CONSIDER_INDEPENDENT_SEEDS" if supported
                         else "R_CED_NOT_SUPPORTED_STOP_NO_SEARCH"),
        rule="C>A and C>B in Overall AND Macro-F1; C-F0 Overall>=1pp and Macro-F1>0",
        rule_fixed_before_VAL=True,C_beats_A=beats_a,C_beats_B=beats_b,C_over_F0_meaningful=meaningful,
        C_and_B_equal_in_Overall_and_Macro_F1=(b["Overall_delta_pp"] == 0 and b["Macro_F1_delta_pp"] == 0),
        improvement_over_F0_without_advantage_over_A_is_not_RCED_evidence=not beats_a,
        no_independent_semantic_evidence_if_C_not_better_than_B=not beats_b,
        recommendation_is_not_statistical_significance_or_paper_claim=True,
        external_DINO_pretraining_benefit_is_not_DCGFS_mechanism_success=True,
        no_hyperparameter_epoch_or_augmentation_search=True,no_automatic_followup=True)


def lite_bundle(output,report):
    paths = [output/name for name in ("RUN.json","resolved_protocol.json","TRAIN_manifest.csv","train_identity.json","concept_order.json",
        "student_environment.json","student_plan_audit.json","prototype_L_members.csv",
        "TRAIN_teacher_reliability.csv","semantic_pair_audit.csv","ALL_STUDENTS_COMPLETE.json",
        "FINAL_EVALUATION_COMPLETE.json")]
    paths += [p for p in (output/"source_snapshot").rglob("*") if p.is_file()]
    paths += [output/"teacher"/name for name in ("assets/official_identity.json","train_features_audit.json",
        "probe_audit.json","probe_epoch_curves.csv","final_VAL_audit.json","final_VAL_200_class_metrics.csv")]
    for arm in ("A","B","C"):
        paths += [output/arm/name for name in ("initialization_and_scope.json","training_audit.json",
            "epoch_curves.csv","TRAIN_200_class_teacher_coverage.csv","batch_receipts.csv","loss_gradient_audit.json")]
    paths += [p for p in report.rglob("*") if p.is_file() and p.suffix in {".md",".json",".csv",".py"}
              and p.name != "bundle_input_sha256.json"]
    target = output/"RCED_SEED0_RESULTS_LITE.zip"
    require(not target.exists(),"result archive exists")
    identities = {p.relative_to(output).as_posix():sha(p) for p in paths}
    manifest = report/"bundle_input_sha256.json"
    if manifest.exists():
        require(read_json(manifest) == identities,"bundle inputs changed")
    else:
        json_new(manifest,identities)
    paths.append(manifest)
    partial = output/("RCED_SEED0_RESULTS_LITE.zip.part_"+str(time.time_ns()))
    with zipfile.ZipFile(partial,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as packed:
        for path in paths:
            packed.write(path,path.relative_to(output).as_posix())
    partial.rename(target)
    json_new(output/"RESULT_ARCHIVE.json",dict(path=target.name,sha256=sha(target),
        input_manifest_sha256=sha(manifest),size_bytes=target.stat().st_size))
    return target


def write_brief(report,metrics,deltas,decision,teacher_audit):
    lines = ["# R-CED fixed Seed0 results","","Decision: **"+decision["verdict"]+"**.","",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | ClassLevel native concept % |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        concept = row["ClassLevel_native_concept_accuracy"]
        values = [100*row[k] for k in ("Overall","Macro_F1","Balanced","Worst")]
        lines.append("| "+row["model"]+" | "+" | ".join(f"{v:.4f}" for v in values)
                     +" | "+("NA" if concept is None else f"{100*concept:.4f}")+" |")
    lines += ["","| Comparison | Overall pp | Macro-F1 pp | Corrected | New errors | Net |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | '
                     f'{row["Macro_F1_delta_pp"]:.4f} | {row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["",decision["rule"],
        f'Teacher final TRAIN accuracy: {100*teacher_audit["teacher_TRAIN_accuracy"]:.4f}%; '
        f'evidence-eligible images: {teacher_audit["teacher_reliable_TRAIN_images"]}/4796.',
        "All students use the same clean C0 initialization, F0 views/scope/budget and DINO cache.",
        "A=ordinary KD; B=the same rival loss with a fixed per-pair permutation of semantic weights; C=semantic weights.",
        "C-A and C-B test the additional rival/semantic mechanism. C-F0 includes external DINO knowledge.",
        "If C does not beat A, improvement over F0 cannot be attributed to R-CED. If C matches B, semantic weights have no demonstrated independent benefit.",
        "One StageA Seed0 only; descriptive paired differences do not establish statistical significance or publication readiness.",
        "Concept accuracy here is against preprocessed CLASS-level labels, not image-level Oracle truth.",
        "Prototypes/BCE use only the original600 TRAIN-L images. TRAIN-U concept GT is not extracted.",
        "Full original VAL1198 is primary; the inherited TRAIN3340/VAL3310 byte duplicate has separate1197 sensitivity.",
        "No TEST, validation selection, best epoch or parameter search. Stop if unsupported.",
        "Large official weights, feature caches, student checkpoints and raw NPZ predictions remain local and are omitted from the LITE ZIP.",""]
    with (report/"RESULTS.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def evaluate_run(output,c,source,device_name,teacher_only=False,report_tag="evaluation"):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import infer,task_metrics,concept_metrics,verify_c0_replay,compare

    guard = Guard(c,source,output)
    train_rows,train_labels,permission,concepts,names = load_train(c,source,guard,output)
    plan,meta = teacher_plan(output,c,train_rows,train_labels,permission,concepts)
    gate = gate_for_evaluation(output,c,meta)
    complete = output/"FINAL_EVALUATION_COMPLETE.json"
    if complete.is_file():
        done = read_json(complete)
        report = output/done["report_directory"]
        require(sha(report/"evaluation_audit.json") == done["evaluation_audit_sha256"]
                and sha(report/"decision.json") == done["decision_sha256"],"completed final report changed")
        archive = output/"RCED_SEED0_RESULTS_LITE.zip"
        if not archive.exists():
            archive = lite_bundle(output,report)
        else:
            receipt = read_json(output/"RESULT_ARCHIVE.json")
            require(sha(archive) == receipt["sha256"],"completed result archive changed")
        print("REUSE_COMPLETE_EVALUATION additional_VAL_forwards=0",flush=True)
        print("RETURN_FILE",archive,flush=True)
        return
    require(report_tag and len(report_tag) <= 64
            and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in report_tag),"invalid report-tag")
    report = output/report_tag
    if not teacher_only:
        require(not report.exists(),"report exists; failed export repair may use a new --report-tag without any training")
        report.mkdir()
    device = runtime(device_name)
    env = read_json(output/"student_environment.json")
    require(environment(device) == env,"evaluation backend differs from student training")
    if not teacher_only:
        current_sources = report/"evaluation_source_snapshot"
        current_sources.mkdir()
        for name in ("evaluate.py","README_RUN_BY_OWNER.md"):
            with (current_sources/name).open("xb") as stream:
                stream.write((ROOT/"rced"/name).read_bytes())
    # This is the only transition admitting VAL. All three final endpoints already exist and are hash-bound.
    guard.phase = "EVALUATION_ONLY"
    rows,truth,overlap = load_val_for_evaluation(c,source,train_rows,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    if teacher_only:
        _,audit = teacher_final_val(output,c,rows,labels,device,gate)
        guard.clean()
        print("TEACHER_FINAL_VAL_ONLY Overall",audit["VAL_scores"]["Overall"],flush=True)
        print("RETURN_FILE",output/"teacher/final_VAL_audit.json",flush=True)
        return
    predictions,scores,concept_scores,per_class,timing,checkpoints,matrices = {},{},{},{},{},{},{}
    metrics,classes,concept_rows,image_rows,sensitivity = [],[],[],[],[]
    c0,original = restore_clean(c,source,0,device)
    started = time.perf_counter()
    keep = ids != "3310"
    for name in ("C0","F0","A","B","C"):
        if name == "C0":
            model,receipt = c0,dict(checkpoint=source["checkpoint"],checkpoint_sha256=source["checkpoint_sha256"],strict=True)
        else:
            model,receipt = load_student(name,c,source,output,gate,device,original)
        values,timing[name] = infer(model,rows,c,device,verify_every_batch=(name == "C0"))
        predictions[name] = values
        scores[name],per_class[name],matrices[name] = task_metrics(labels,values["logits"])
        concept_scores[name],concept_details = concept_metrics(values["p"],truth)
        metrics.append(dict(model=name,**{k:v for k,v in scores[name].items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=concept_scores[name]["accuracy"],
            ClassLevel_native_concept_macro_F1=concept_scores[name]["macro_F1"]))
        classes.extend(dict(model=name,class_name=names[r["class_id"]],**r) for r in per_class[name])
        concept_rows.extend(dict(model=name,annotation_scope="preprocessed_CLASS_level_VAL_reporting_only",**r)
                            for r in concept_details)
        sub,_,_ = task_metrics(labels[keep],values["logits"][keep])
        subconcept,_ = concept_metrics(values["p"][keep],truth[keep])
        sensitivity.append(dict(model=name,excluded_VAL_image_id="3310",
            **{k:v for k,v in sub.items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=subconcept["accuracy"]))
        for i,row in enumerate(rows):
            image_rows.append(dict(model=name,image_id=row["image_id"],class_id=int(labels[i]),
                physical_key=row["physical_key"],prediction=int(values["logits"][i].argmax()),
                correct=bool(values["logits"][i].argmax() == labels[i]),
                ClassLevel_native_concept_accuracy=float(((values["p"][i]>=.5) == truth[i].astype(bool)).mean())))
        checkpoints[name] = receipt
        if name == "C0":
            verify_c0_replay(values,rows,c,source,report)
            verify_state(c0,original)
        else:
            packed = torch.load(ROOT/receipt["checkpoint"],map_location="cpu",weights_only=True)
            verify_state(model,packed["state_dict"])
            del packed,model
            torch.cuda.empty_cache()
        print("FIXED_FINAL_VAL",name,"1198 images",flush=True)
    verify_state(c0,original)
    del c0
    torch.cuda.empty_cache()
    teacher_logits,teacher_audit = teacher_final_val(output,c,rows,labels,device,gate)
    teacher_scores,teacher_classes,matrices["DINO_TEACHER"] = task_metrics(labels,teacher_logits)
    metrics.append(dict(model="DINO_TEACHER",**{k:v for k,v in teacher_scores.items() if k != "worst_class_ids"},
        ClassLevel_native_concept_accuracy=None,ClassLevel_native_concept_macro_F1=None))
    classes.extend(dict(model="DINO_TEACHER",class_name=names[r["class_id"]],**r) for r in teacher_classes)
    sub,_,_ = task_metrics(labels[keep],teacher_logits[keep])
    sensitivity.append(dict(model="DINO_TEACHER",excluded_VAL_image_id="3310",
        **{k:v for k,v in sub.items() if k != "worst_class_ids"},ClassLevel_native_concept_accuracy=None))
    image_rows.extend(dict(model="DINO_TEACHER",image_id=row["image_id"],class_id=int(labels[i]),
        physical_key=row["physical_key"],prediction=int(teacher_logits[i].argmax()),
        correct=bool(teacher_logits[i].argmax() == labels[i]),ClassLevel_native_concept_accuracy=None)
        for i,row in enumerate(rows))
    deltas,changes,class_deltas = [],[],[]
    for candidate,reference in (("C","A"),("C","B"),("C","F0"),("A","F0"),("B","F0")):
        delta,details = compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        # Label the reused concept metric explicitly; this is not an image-level annotation metric.
        delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        deltas.append(delta)
        changes.extend(details)
        for y in range(200):
            current,old = per_class[candidate][y],per_class[reference][y]
            class_deltas.append(dict(candidate=candidate,reference=reference,class_id=y,class_name=names[y],
                support=current["support"],accuracy_delta_pp=100*(current["accuracy"]-old["accuracy"]),
                F1_delta_pp=100*(current["F1"]-old["F1"]),net_corrected=current["correct"]-old["correct"]))
    decision = decide(deltas,c)
    csv_new(report/"metrics.csv",metrics)
    csv_new(report/"paired_deltas.csv",deltas)
    csv_new(report/"paired_image_changes.csv",changes)
    csv_new(report/"VAL_image_predictions.csv",image_rows)
    csv_new(report/"all_200_class_metrics.csv",classes)
    csv_new(report/"all_200_class_deltas.csv",class_deltas)
    csv_new(report/"ClassLevel_all_112_native_concept_metrics.csv",concept_rows)
    csv_new(report/"VAL1197_duplicate_sensitivity.csv",sensitivity)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,teacher_logits=teacher_logits,
            **{name+"_"+key:v for name,values in predictions.items() for key,v in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"split_access_and_inherited_overlap.json",overlap)
    json_new(report/"decision.json",decision)
    json_new(report/"teacher_summary.json",teacher_audit)
    guard.clean()
    json_new(report/"evaluation_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,
        gate_sha256=sha(output/"ALL_STUDENTS_COMPLETE.json"),checkpoints=checkpoints,
        evaluation_source_sha256=source_hashes(),native_inference_only=True,strict_all_states=True,
        no_GT_in_model_inputs=True,all_students_fixed_epoch20_before_VAL=True,
        VAL_class_concepts_used_only_for_final_metrics=True,TRAIN_U_concept_GT_used=0,TEST_opened=False,
        teacher_TRAIN_accuracy=teacher_audit["teacher_TRAIN_accuracy"],
        teacher_reliable_fraction=meta["reliable_fraction"],plan_sha256=meta["plan_sha256"],
        probe_sha256=meta["probe_sha256"],teacher_VAL_not_used_for_tuning=True,
        BN_and_frozen_states_unchanged=True,no_best_checkpoint=True,timing=timing,
        seconds=time.perf_counter()-started,access_violations=guard.events))
    write_brief(report,metrics,deltas,decision,teacher_audit)
    json_new(complete,dict(status="COMPLETE",report_directory=report_tag,
        evaluation_audit_sha256=sha(report/"evaluation_audit.json"),decision_sha256=sha(report/"decision.json")))
    archive = lite_bundle(output,report)
    print("DECISION",decision["verdict"],flush=True)
    print("RESULT_DIRECTORY",report,flush=True)
    print("RETURN_FILE",archive,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",default="rced/runs/seed0")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--teacher-only",action="store_true",help="final teacher VAL only; requires all three students complete")
    parser.add_argument("--report-tag",default="evaluation",help="output-only repair name; no retraining or tuning")
    args = parser.parse_args()
    output = setup(run_dir=args.run_dir)
    try:
        c,source = config()
        init_run(output,c)
        evaluate_run(output,c,source,args.device,args.teacher_only,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_evaluation_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),
                      training_resumed=False,no_hyperparameter_search=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Owner-only saved-output summary and optional lightweight ZIP. No model load, training or TEST."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
import statistics
import time
import traceback
import zipfile
from .method import (ROOT,PROTOCOL,FILES,require,sha,read_json,json_new,csv_new,setup,config,init_run,
    sources,training_sources,Guard,verify_technical,seed_dir)


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(columns,rows):
    values = ["| "+" | ".join(label for _,label in columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for row in rows:
        values.append("| "+" | ".join("" if row[key] is None else "%.6f"%row[key]
            if isinstance(row[key],float) else str(row[key]) for key,_ in columns)+" |")
    return "\n".join(values)


def execute(output,c,source,repeat,p,tag):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    guard = Guard(c,source,output,repeat,p)
    verify_technical(output,p)
    require(training_sources(sources(p))==read_json(output/"RUN.json")["training_source_sha256"],"critical sources changed")
    markers = {}
    for stage,filename in (("train","TRAIN_DIAGNOSTIC_COMPLETE.json"),("val","VAL_COMPLETE.json")):
        record = read_json(output/filename)
        directory = output/record["directory"]
        require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL and not record["TEST_opened"]
            and all(sha(directory/name)==digest for name,digest in record["artifact_sha256"].items()),
            "complete and preserve both final collections first")
        markers[stage] = record
    marker = output/"SUMMARY_COMPLETE.json"
    if marker.exists():
        record = read_json(marker)
        directory = output/record["directory"]
        require(all(sha(directory/name)==digest for name,digest in record["artifact_sha256"].items()),"completed summary changed")
        print("REUSE_COMPLETE_SUMMARY",directory,flush=True)
        return directory
    require(tag and len(tag)<=64 and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in tag),"simple output-only summary tag")
    directory = output/tag
    require(not directory.exists(),"partial summary preserved; use output-only --summary-tag for export repair")
    directory.mkdir()
    val_dir = output/markers["val"]["directory"]
    train_dir = output/markers["train"]["directory"]
    rows = read_csv(val_dir/"image_manifest.csv")
    with np.load(val_dir/"predictions_and_geometry.npz",allow_pickle=False) as data:
        ids,labels,truth = data["image_ids"],data["labels"],data["concept_truth"]
        predictions = {seed:{arm:{field:data["seed"+str(seed)+"_"+arm+"_"+field] for field in ("p","logits")}
            for arm in p["evaluation"]["groups"]} for seed in p["finetune_seeds"]}
    np.testing.assert_array_equal(ids,[r["image_id"] for r in rows])
    np.testing.assert_array_equal(labels,[int(r["class_id"]) for r in rows])
    require(len(ids)==1198 and truth.shape==(1198,112) and np.isfinite(truth).all()
        and np.isin(truth,[0,1]).all(),"wrong original VAL concept/split cohort")
    metrics,classes,concepts,images,paired,changes,class_deltas,sensitivity = [],[],[],[],[],[],[],[]
    for seed in p["finetune_seeds"]:
        scores,cs,perclass = {},{},{}
        for arm,values in predictions[seed].items():
            scores[arm],perclass[arm],_ = task_metrics(labels,values["logits"])
            cs[arm],detail = concept_metrics(values["p"],truth)
            metrics.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,epoch=20,optimizer_updates=1500,
                **{k:v for k,v in scores[arm].items() if k!="worst_class_ids"},
                ClassLevel_concept_accuracy=cs[arm]["accuracy"],ClassLevel_concept_macro_F1=cs[arm]["macro_F1"]))
            classes.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,**row) for row in perclass[arm])
            concepts.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,GT_scope="VAL_CLASS_LEVEL_PROXY",**row) for row in detail)
            prediction = values["logits"].argmax(1)
            images.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,image_id=row["image_id"],
                class_id=int(labels[i]),prediction=int(prediction[i]),correct=bool(prediction[i]==labels[i]),
                ClassLevel_concept_accuracy=float(((values["p"][i]>=.5)==truth[i].astype(bool)).mean()))
                for i,row in enumerate(rows))
            keep = ids!="3310"
            require(int(keep.sum())==1197,"known duplicate sensitivity ID changed; do not guess removal")
            subscore,_,_ = task_metrics(labels[keep],values["logits"][keep])
            sensitivity.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,excluded_VAL_image_id="3310",
                scope="SECONDARY_FIXED_DUPLICATE_SENSITIVITY_NOT_MODEL_SELECTION",
                **{k:v for k,v in subscore.items() if k!="worst_class_ids"}))
        for candidate,reference in (("M","D"),("M","S"),("S","D")):
            delta,detail = compare(candidate,reference,predictions[seed],labels,rows,scores,cs)
            delta["ClassLevel_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
            delta["ClassLevel_concept_macro_F1_delta_pp"] = 100*(cs[candidate]["macro_F1"]-cs[reference]["macro_F1"])
            paired.append(dict(stagea_seed=0,finetune_seed=seed,**delta))
            changes.extend(dict(stagea_seed=0,finetune_seed=seed,**row) for row in detail)
            class_deltas.extend(dict(stagea_seed=0,finetune_seed=seed,candidate=candidate,reference=reference,class_id=k,
                accuracy_delta_pp=100*(perclass[candidate][k]["accuracy"]-perclass[reference][k]["accuracy"]),
                F1_delta_pp=100*(perclass[candidate][k]["F1"]-perclass[reference][k]["F1"]),
                net_correct=perclass[candidate][k]["correct"]-perclass[reference][k]["correct"]) for k in range(200))
    means,effects = [],[]
    for arm in p["evaluation"]["groups"]:
        for metric in ("Overall","Macro_F1","Balanced","Worst","ClassLevel_concept_accuracy","ClassLevel_concept_macro_F1"):
            values = [r[metric] for r in metrics if r["arm"]==arm]
            require(len(values)==4,"all four fine-tune seeds required")
            means.append(dict(arm=arm,metric=metric,n=4,mean_percent=100*statistics.mean(values),
                sample_std_pp=100*statistics.stdev(values),std_ddof=1,independent_StageA_seeds=1))
    for candidate,reference in (("M","D"),("M","S"),("S","D")):
        for metric in ("Overall","Macro_F1","Balanced","Worst"):
            values = [r[metric+"_delta_pp"] for r in paired if r["candidate"]==candidate and r["reference"]==reference]
            require(len(values)==4,"missing paired seeds")
            effects.append(dict(candidate=candidate,reference=reference,metric=metric,n=4,
                mean_delta_pp=statistics.mean(values),sample_std_pp=statistics.stdev(values),
                positive_seeds=sum(value>0 for value in values),std_ddof=1))
    support = all(next(row["mean_delta_pp"] for row in effects if row["candidate"]=="M" and row["reference"]==reference
        and row["metric"]==metric)>0 for reference in ("D","S") for metric in ("Overall","Macro_F1"))
    verdict = ("FIXED_FOUR_FINETUNE_SEED_POSITIVE_SIGNAL_NOT_CAUSAL_OR_INDEPENDENT_STAGEA_CONFIRMATION" if support
        else "NO_GO_STOP_ROUTE_NO_TOPK_WEIGHT_OR_TEMPERATURE_SEARCH")
    train_stats,train_class = [],[]
    with np.load(train_dir/"C0_fixed_coordinate.npz",allow_pickle=False) as data:
        common_mask = data["mask"]
        train_ids = data["image_ids"]
    with np.load(train_dir/"predictions_and_geometry.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],train_ids)
        require(len(train_ids)==600,"only certified TRAIN-L600 geometry")
        train_labels = data["labels"]
        for seed in p["finetune_seeds"]:
            for arm in p["evaluation"]["groups"]:
                key = "seed"+str(seed)+"_"+arm+"_"
                mask,h,first = data[key+"Top3_mask"],data[key+"Top3_h"],data[key+"Top3_first_legal_rank"]
                np.testing.assert_array_equal(mask.sum(1),h)
                np.testing.assert_array_equal(first,np.where(h>0,mask.argmax(1),-1))
                defined = data[key+"fixed_C0_cosine_defined"]&common_mask
                count = int(mask.sum())
                top1_count = int(mask[:,0].sum())
                row = dict(stagea_seed=0,finetune_seed=seed,arm=arm,scope="TRAIN_L600_FINAL_POSTHOC_Top3",
                    valid_triples=count,unique_image_concept_slots=int((h>0).sum()),
                    top1_valid_slots=top1_count,triples_to_Top1_ratio=count/top1_count if top1_count else None,
                    added_unique_slots=int(((h>0)&~mask[:,0]).sum()),defined_C0_direction_slots=int(defined.sum()),
                    missing_C0_direction_slots=int((common_mask&~defined).sum()),
                    fixed_C0_signed_cosine_mean=float(data[key+"fixed_C0_signed_cosine"][defined].mean()) if defined.any() else None,
                    half_difference_norm_mean=float(data[key+"half_difference_norm"].mean()),
                    midpoint_norm_mean=float(data[key+"midpoint_norm"].mean()),
                    selected_current_head_difference_norm_mean=float(data[key+"current_head_difference_norm"][common_mask].mean()) if common_mask.any() else None,
                    native_margin_vs_C0_rival_mean=float(data[key+"native_margin_vs_C0_rival"].mean()),
                    native_p_saturated_fraction=float(((data[key+"p"]<=.01)|(data[key+"p"]>=.99)).mean()))
                row.update({"rank"+str(j+1)+"_valid_triples":int(mask[:,j].sum()) for j in range(3)})
                train_stats.append(row)
                for cls in range(200):
                    selected = train_labels==cls
                    require(int(selected.sum())==3,"not the original three legal L/class")
                    train_class.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,class_id=cls,
                        scope="FINAL_POSTHOC_SAME_STATE_NOT_HISTORICAL_TRAINING_EXPOSURES",
                        legal_L_images=3,valid_triples=int(mask[selected].sum()),unique_slots=int((h[selected]>0).sum())))
    curves = []
    for seed in p["finetune_seeds"]:
        for arm in p["arms"]:
            records = read_csv(seed_dir(output,seed)/arm/"epoch_curves.csv")
            require(len(records)==20 and records[-1]["epoch"]=="20" and records[-1]["optimizer_updates"]=="1500","wrong fixed budget")
            curves.extend(dict(stagea_seed=0,finetune_seed=seed,**row) for row in records)
    files = (("VAL_metrics.csv",metrics),("VAL_all_200_class_metrics.csv",classes),
        ("VAL_all_200_class_deltas.csv",class_deltas),("VAL_class_level_112_concept_metrics.csv",concepts),
        ("VAL_image_predictions.csv",images),("VAL_paired_deltas.csv",paired),("VAL_paired_image_changes.csv",changes),
        ("group_mean_sample_std.csv",means),("paired_mean_sample_std.csv",effects),
        ("VAL1197_duplicate_sensitivity.csv",sensitivity),("TRAIN_L600_fixed_coordinate_geometry.csv",train_stats),
        ("TRAIN_L600_class_coverage.csv",train_class),("M_S_training_curves.csv",curves))
    for filename,records in files:
        csv_new(directory/filename,records)
    lines = ["# Multi-Competitor C3T fixed experiment","",
        "**Decision: "+verdict+"**","",
        "All four fine-tune seeds0-3 share StageA0. Original Top-1 D is frozen/read-only; M/S are eight new epoch20 endpoints.",
        "Technical checks used synthetic tensors and a fixed TRAIN probe only, zero optimizer updates and no performance selection.",
        "No TEST was accessed. No best epoch/seed or Top-K/weight/temperature search is permitted.","",
        table([("finetune_seed","FT seed"),("arm","Arm"),("Overall","Overall fraction"),("Macro_F1","Macro-F1 fraction"),
            ("Balanced","Balanced fraction"),("ClassLevel_concept_accuracy","Class concept accuracy fraction")],metrics),"",
        table([("arm","Arm"),("metric","Metric"),("mean_percent","Mean %"),("sample_std_pp","Sample SD pp")],means),"",
        table([("finetune_seed","FT seed"),("candidate","Candidate"),("reference","Reference"),
            ("Overall_delta_pp","Overall pp"),("Macro_F1_delta_pp","Macro-F1 pp"),("corrected","Corrected"),
            ("added_errors","Added errors"),("net_correct","Net correct")],paired),"",
        table([("candidate","Candidate"),("reference","Reference"),("metric","Metric"),
            ("mean_delta_pp","Mean delta pp"),("sample_std_pp","Sample SD pp"),("positive_seeds","Positive seeds")],effects),"",
        "M pools all valid (image,rival,concept) terms. S has the same support and per-position coefficient mass at the same model state, but repeats the first legal evidence.",
        "Actual training rivals/masks may diverge across models. Identical coefficient .1 does not imply identical parameter gradient magnitude.",
        "Read rank-parameter VJPs, local orientation conflicts, coverage, Context/head norms and fixed-C0 TRAIN directions together.",
        "Negative pair cosine is not proof of incompatible constraints. No conflict projection, dynamic gradient matching or norm control was added.",
        "TRAIN-L diagnostics are in-training/posthoc and cannot demonstrate unseen generalization; D's posthoc Top-3 diagnostic did not change its original training.",
        "Class-level concept metrics measure proxy-attribute agreement, not image-level causal faithfulness.",
        "Full VAL1198 is primary. Known byte duplicate TRAIN3340/VAL3310 is disclosed; VAL1197 sensitivity is secondary and never selects a model.",
        "Positive four-seed means satisfy only the preregistered minimum signal; they do not establish statistical significance, pure directional causality or independent StageA replication.",
        "If M fails either D/S comparison in Overall or Macro-F1, STOP this route. Do not search Top-K, weights or temperature.",""]
    with (directory/"SUMMARY.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    json_new(directory/"DECISION.json",dict(verdict=verdict,minimum_positive_signal=support,
        rule="mean M-D and M-S Overall/Macro_F1 deltas must ALL be strictly positive",
        no_followup_search_if_failed=True,no_automatic_further_training=True,not_statistical_significance=True,
        stagea_seed=0,finetune_seeds=[0,1,2,3],independent_StageA_seeds=1,TEST_opened=False))
    guard.clean()
    json_new(directory/"summary_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,
        source_sha256=sources(p),input_markers=markers,technical_gate_sha256=sha(output/"TECHNICAL_CHECK_COMPLETE.json"),
        no_model_load_or_original_dataset_read=True,original_D_retrained=False,TEST_opened=False,
        no_best_seed_or_epoch_selection=True,access_violations=guard.events))
    artifacts = {path.name:sha(path) for path in directory.iterdir() if path.is_file()}
    json_new(marker,dict(status="COMPLETE",protocol=PROTOCOL,directory=tag,artifact_sha256=artifacts,TEST_opened=False))
    print("SUMMARY_DIRECTORY",directory,verdict,flush=True)
    return directory


def bundle_results(output,p,summary):
    marker = output/"BUNDLE_COMPLETE.json"
    target = output/"MULTI_COMPETITOR_C3T_RESULTS_LITE.zip"
    if marker.exists():
        record = read_json(marker)
        require(record["status"]=="COMPLETE" and sha(target)==record["zip_sha256"],"completed ZIP changed")
        print("DELIVERY_ZIP",target,flush=True)
        return
    require(not target.exists(),"partial ZIP preserved; do not overwrite silently")
    selected = {}
    def add(path,archive):
        require(path.is_file() and path.suffix.lower() in {".json",".csv",".npz",".py",".md"},
            "only code/metadata/derived arrays allowed in lightweight ZIP")
        require(archive not in selected,"duplicate ZIP name")
        selected[archive] = path
    root_names = ("RUN.json","resolved_protocol.json","TRAIN_INPUTS.json","TRAIN_manifest.csv","concept_order.json",
        "TRAIN_ONLY_PREFLIGHT.json","TRAIN_L_attributes.npz","TRAIN_L_attribute_members.csv","TRAIN_L_class_attributes.csv",
        "TRAIN_only_class_pair_coverage.csv","TRAIN_only_class_coverage.csv","FROZEN_TRAIN_L_IDENTITY.json",
        "student_environment.json","ALGEBRA_CHECK.json","NATIVE_CHECK.json","TECHNICAL_CHECK_COMPLETE.json",
        "ALL_TRAINING_COMPLETE.json","TRAIN_DIAGNOSTIC_COMPLETE.json","VAL_COMPLETE.json","SUMMARY_COMPLETE.json")
    for name in root_names:
        add(output/name,"run/"+name)
    for path in output.glob("failure_*.json"):
        add(path,"run/"+path.name)
    for marker_name in ("SUMMARY_COMPLETE.json","TRAIN_DIAGNOSTIC_COMPLETE.json","VAL_COMPLETE.json"):
        complete = read_json(output/marker_name)
        directory = output/complete["directory"]
        for name,digest in complete["artifact_sha256"].items():
            path = directory/name
            require(sha(path)==digest,"collection changed before ZIP")
            add(path,"run/"+path.relative_to(output).as_posix())
    endpoint_names = ("initialization_and_scope.json","K1_and_duplication_equivalence.json","batch_receipts.csv",
        "epoch_curves.csv","q_derivative_and_gradient_routes.json","auxiliary_gradient_magnitudes.json",
        "gradient_and_freeze_audit.json","TRAIN_actual_class_supervision.csv","TRAIN_actual_concept_supervision.csv",
        "TRAIN_actual_pair_supervision.csv","TRAIN_actual_image_slot_supervision.npz","TRAIN_200_class_exposures.csv",
        "image_exposure_counts.npz","zero_adapter_C0_replay.json","training_audit.json")
    for seed in p["finetune_seeds"]:
        for arm in p["arms"]:
            directory = seed_dir(output,seed)/arm
            for name in list(endpoint_names)+["epoch%02d_receipt.json"%epoch for epoch in range(1,21)]:
                path = directory/name
                add(path,"run/"+path.relative_to(output).as_posix())
    for name,digest in read_json(output/"RUN.json")["source_sha256"].items():
        path = output/"source_snapshot"/name
        require(sha(path)==digest,"frozen source snapshot changed")
        add(path,"run/"+path.relative_to(output).as_posix())
    for name in FILES:
        add(ROOT/"multi_competitor_c3t"/name,"current_code/multi_competitor_c3t/"+name)
    add(ROOT/p["approved_design"],"current_code/"+p["approved_design"])
    manifest = dict(protocol=PROTOCOL,models_weights_images_feature_caches_excluded=True,TEST_opened=False,
        files={name:dict(sha256=sha(path),bytes=path.stat().st_size) for name,path in sorted(selected.items())})
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,path in sorted(selected.items()):
            archive.write(path,name)
        archive.writestr("BUNDLE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    json_new(marker,dict(status="COMPLETE",protocol=PROTOCOL,zip_path=target.relative_to(ROOT).as_posix(),
        zip_sha256=sha(target),bytes=target.stat().st_size,files=len(selected)+1,TEST_opened=False))
    print("DELIVERY_ZIP",target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag")
    parser.add_argument("--summary-tag",default="summary",help="output-only export repair, never a new experiment")
    parser.add_argument("--bundle",action="store_true",help="owner creates a lightweight ZIP from complete saved results")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,repeat,p = config()
        init_run(output,c,p)
        summary = execute(output,c,source,repeat,p,args.summary_tag)
        if args.bundle:
            bundle_results(output,p,summary)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_summary_"+str(time.time_ns())+".json"),dict(status="STOPPED",
            error=repr(error),traceback=traceback.format_exc(),no_automatic_training_or_evaluation=True,TEST_opened=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

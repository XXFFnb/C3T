"""Owner-only final VAL replay of B/C/D fine-tune seeds0-3; no training or TEST."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import time
import traceback

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,
    setup,config,init_run,sources,Guard,load_train,runtime,environment,
    existing_inputs,attributes,make_student,assert_frozen,seed_dir,reference_dir,finish_all)
from c3t.evaluate import infer,norm_summary


def load_final(seed,arm,output,c,source,plan,gate,device):
    import torch
    from concept_consistent_reweight.audit import state_sha,verify_state
    model,original = make_student(c,source,"B",device)  # Always clean StageA0 architecture.
    if seed==0:
        directory = ROOT/plan["original_B_run"]/"B" if arm=="B" else ROOT/plan["historical_C3T_run"]/arm
        digest = plan["seed0_reference_B"]["checkpoint_sha256"] if arm=="B" else plan["seed0_C_D"]["checkpoint_sha256"][arm]
    elif arm=="B":
        directory = reference_dir(plan,seed)/"B"
        digest = plan["B_seeds"][str(seed)]["checkpoint_sha256"]
    else:
        directory = seed_dir(output,seed)/arm
        digest = gate["endpoints"][str(seed)][arm]["checkpoint_sha256"]
    path = directory/"model_epoch20.pt"
    require(sha(path)==digest,"fixed epoch20 checkpoint changed")
    audit = read_json(directory/"training_audit.json")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["arm"]==arm and packed["epoch"]==20 and packed["global_step"]==1500
        and packed["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
        and audit["status"]=="COMPLETE" and audit["checkpoint_sha256"]==digest
        and audit["epoch"]==20 and audit["optimizer_updates"]==1500,"wrong final budget/initialization")
    if seed>0 and arm=="B":
        require(packed["protocol"]==plan["paired_B_protocol"] and packed["stagea_seed"]==0
            and packed["finetune_seed"]==seed and packed["original_adapter_config"]==c["adapter"]
            and packed["original_patch_config"] is None and not packed["local_state_dict"] and not packed["query_state_dict"]
            and packed["architecture_protocol"]==c["protocol"]
            and packed["cache_audit"]==audit["cache_audit"]
            and packed["cache_audit"]["CLS_sha256"]==plan["seed0_reference_B"]["TRAIN_cache_sha256"]
            and packed["schedule_sha256"]==plan["B_seeds"][str(seed)]["schedule_sha256"]
            and packed["training_source_sha256"]==read_json(ROOT/plan["paired_B_run"]/"RUN.json")["training_source_sha256"],
            "historical B fine-tune identity/architecture changed")
    else:
        expected_protocol = c["protocol"] if seed==0 and arm=="B" else (
            plan["seed0_C_D"]["protocol"] if seed==0 else PROTOCOL)
        schedule_sha = plan["seed0_C_D"]["schedule_sha256"] if seed==0 else plan["B_seeds"][str(seed)]["schedule_sha256"]
        require(packed["protocol"]==expected_protocol and packed["adapter_config"]==c["adapter"]
            and packed["fusion_interface"]==c["fusion_interface"]
            and packed["cache_sha256"]==plan["seed0_reference_B"]["TRAIN_cache_sha256"]
            and packed["schedule_sha256"]==schedule_sha,"C3T/B native interface or data identity changed")
        if seed==0:
            require(packed["seed"]==0,"historical seed0 changed")
        if arm!="B":
            attribute_sha = plan["seed0_C_D"]["attributes_sha256"] if seed==0 else gate["attributes_sha256"]
            run = ROOT/plan["historical_C3T_run"] if seed==0 else output
            require(packed["stagea_seed"]==0 and packed["finetune_seed"]==seed
                and packed["auxiliary_loss"]==plan[arm] and packed["attributes_sha256"]==attribute_sha
                and packed["training_source_sha256"]==read_json(run/"RUN.json")["training_source_sha256"],
                "C3T loss/attribute/source/fine-tune seed mismatch")
    require(len(packed["state_dict"])==450 and len(packed["adapter_state_dict"])==4,
        "incomplete or unexpected native/adapter state")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    verify_state(model.core,original,frozen_only=True)
    if seed>0 and arm=="B":
        require(state_sha(model.state_dict())==packed["final_model_state_sha256"]==audit["final_model_state_sha256"],
            "historical B full state not exactly restored")
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    return model,packed,dict(stagea_seed=0,finetune_seed=seed,arm=arm,epoch=20,optimizer_updates=1500,
        path=path.relative_to(ROOT).as_posix(),checkpoint_sha256=digest,strict_loaded=True,
        training_audit_sha256=sha(directory/"training_audit.json"),full_state_sha256=state_sha(model.state_dict()),
        retrained_here=seed>0 and arm in ("C","D"),TEST_opened=False)


def certify_final_references(plan):
    for name,digest in plan["final_reference_pins"].items():
        require(sha(ROOT/name)==digest,"historical final reference changed: "+name)
    old = ROOT/plan["historical_C3T_run"]
    require(read_json(old/"ALL_TRAINING_COMPLETE.json")==plan["seed0_C_D"]
        and sha(old/"evaluation/audit.json")==plan["seed0_evaluation_audit_sha256"],
        "historical Seed0 final evaluation identity changed")
    for arm in ("C","D"):
        require(sha(old/arm/"training_audit.json")==plan["seed0_C_D"]["training_audit_sha256"][arm],
            "historical Seed0 training audit changed")
    b = ROOT/plan["original_B_run"]
    require(sha(b/"B/training_audit.json")==plan["seed0_reference_B"]["training_audit_sha256"],
        "historical B0 training audit changed")


def val_features(plan,rows,labels):
    import numpy as np
    path = ROOT/plan["original_B_run"]/"evaluation/VAL_DINO_features.npz"
    require(sha(path)==plan["seed0_reference_B"]["VAL_cache_sha256"],"original VAL CLS cache changed")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in rows])
        features = data["features"]
    require(features.shape==(1198,768) and features.dtype==np.float32 and np.isfinite(features).all(),
        "invalid real frozen DINO VAL features")
    return features


def replay_historical(seed,arm,values,metric,plan,c,rows,labels):
    import numpy as np
    if seed>0 and arm!="B":
        return None
    path = ROOT/(plan["historical_C3T_run"] if seed==0 else plan["paired_B_run"])/"evaluation/VAL_predictions.npz"
    prefix = arm if seed==0 else "seed"+str(seed)+"_B"
    with np.load(path,allow_pickle=False) as old:
        np.testing.assert_array_equal(old["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(old["labels"],labels)
        np.testing.assert_allclose(values["logits"],old[prefix+"_logits"],
            atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
        np.testing.assert_allclose(values["p"],old[prefix+"_p"],atol=c["replay_p_atol"],rtol=0)
        np.testing.assert_array_equal(values["logits"].argmax(1),old[prefix+"_logits"].argmax(1))
        maximum_logit_error = float(np.abs(values["logits"]-old[prefix+"_logits"]).max())
    expected = plan["historical_expected_metrics"][str(seed)+"_"+arm]
    for key,value in expected.items():
        require(abs(metric[key]-value)<1e-14,"historical metric changed: "+str(seed)+"/"+arm+"/"+key)
    return dict(status="PASS",finetune_seed=seed,arm=arm,source=path.relative_to(ROOT).as_posix(),
        predictions_sha256=sha(path),all_top1_equal=True,maximum_logit_error=maximum_logit_error,
        historical_task_and_concept_metrics_reproduced=True,no_retraining=True)


def norm_comparisons(seed,norms):
    lookup = {row["model"]:row for row in norms if row["scope"]=="fixed_B_rival"}
    rows = []
    for reference in ("B","C"):
        d,r = lookup["D"],lookup[reference]
        def difference(key):
            return d[key]-r[key] if d[key] is not None and r[key] is not None else None
        def ratio(key):
            return d[key]/r[key] if d[key] is not None and r[key] is not None and r[key]>0 else None
        cosine_delta = difference("signed_cosine_mean")
        aligned_delta = difference("aligned_fraction")
        loss_delta = difference("C3T_diagnostic_softplus")
        norm_ratio = ratio("selected_difference_norm_mean")
        rows.append(dict(stagea_seed=0,finetune_seed=seed,candidate="D",reference=reference,
            scope="within_seed_fixed_B_rival_and_identical_opposite_class_slots",
            difference_norm_mean_ratio=ratio("difference_norm_mean"),selected_difference_norm_ratio=norm_ratio,
            q_abs_ratio=ratio("q_abs_mean"),selected_W_difference_norm_ratio=ratio("selected_W_difference_norm_mean"),
            signed_q_delta=difference("signed_q_mean"),signed_cosine_delta=cosine_delta,
            aligned_fraction_delta=aligned_delta,C3T_diagnostic_softplus_delta=loss_delta,
            compatible_with_scale_growth_without_mean_direction_gain=bool(loss_delta is not None and loss_delta<0
                and norm_ratio is not None and norm_ratio>1 and cosine_delta is not None and cosine_delta<=0
                and aligned_delta is not None and aligned_delta<=0),
            norm_scaling_not_causally_ruled_out=True,
            scope_limitation="posthoc frozen VAL algebra; W differs across independently fine-tuned arms"))
    return rows


def execute(output,c,source,plan,device_name,tag):
    import numpy as np
    import torch
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    guard = Guard(c,source,output,plan)
    train_rows,train_y,legal,targets,names = load_train(c,source,guard,output)
    attribute,_ = attributes(output,c,source,train_rows,train_y,legal,targets,plan)
    _,cache_audit = existing_inputs(output,c,plan,train_rows,train_y)
    require(finish_all(output,c,plan),"all six new C/D fixed epoch20 checkpoints required before VAL")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    marker = output/"FINAL_VAL_COMPLETE.json"
    if marker.exists():
        completed = read_json(marker)
        report = output/completed["report_directory"]
        require(all(sha(report/name)==digest for name,digest in completed["artifact_sha256"].items()),
            "completed VAL outputs changed")
        print("REUSE_COMPLETE_VAL additional_VAL_forwards=0",report,flush=True)
        return
    require(tag and len(tag)<=64 and all(x.isascii() and (x.isalnum() or x in "_-") for x in tag),
        "invalid output-only evaluation tag")
    report = output/tag
    require(not report.exists(),"partial report preserved; use another output-only report tag")
    report.mkdir()
    device = runtime(device_name)
    require(environment(device)==cache_audit["environment"]==read_json(output/"student_environment.json"),
        "historical numerical environment differs")
    guard.phase = "EVALUATION_ONLY"
    certify_final_references(plan)
    rows,truth,overlap = load_val_for_evaluation(c,source,train_rows,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    require(len(rows)==1198 and truth.shape==(1198,112) and np.isfinite(truth).all()
        and np.isin(truth,[0,1]).all(),"original VAL identity/class-level attribute schema changed")
    features = val_features(plan,rows,labels)
    predictions,matrices,identities,timings = {},{},{},{}
    metrics,classes,concepts,image_rows,norm_rows,deltas,changes,class_deltas,sensitivity = [],[],[],[],[],[],[],[],[]
    replay_rows,tradeoffs,training_diagnostics = [],[],[]
    for seed in (0,1,2,3):
        scores,concept_scores,perclass,current = {},{},{},{}
        seed_norms = []
        fixed_B_rivals = None
        for arm in ("B","C","D"):
            key = "seed"+str(seed)+"_"+arm
            model,packed,identities[key] = load_final(seed,arm,output,c,source,plan,gate,device)
            values,norms,timings[key] = infer(model,rows,labels,c,features,attribute,device,fixed_B_rivals)
            if arm=="B":
                fixed_B_rivals = values["own_rival"]
            np.testing.assert_array_equal(values["fixed_B_rival"],fixed_B_rivals)
            scores[arm],perclass[arm],matrices[key] = task_metrics(labels,values["logits"])
            concept_scores[arm],detail = concept_metrics(values["p"],truth)
            metric = dict(stagea_seed=0,finetune_seed=seed,arm=arm,epoch=20,optimizer_updates=1500,
                **{k:v for k,v in scores[arm].items() if k!="worst_class_ids"},
                ClassLevel_concept_accuracy=concept_scores[arm]["accuracy"],
                ClassLevel_concept_macro_F1=concept_scores[arm]["macro_F1"],
                checkpoint_sha256=identities[key]["checkpoint_sha256"])
            metrics.append(metric)
            replay = replay_historical(seed,arm,values,metric,plan,c,rows,labels)
            if replay is not None:
                replay_rows.append(replay)
            classes.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,class_name=names[r["class_id"]],**r) for r in perclass[arm])
            concepts.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,
                annotation_scope="CLASS_level_VAL_reporting_proxy_only",**r) for r in detail)
            measured = norm_summary(arm,values,norms)
            seed_norms.extend(measured)
            norm_rows.extend(dict(stagea_seed=0,finetune_seed=seed,**r) for r in measured)
            for i,row in enumerate(rows):
                mask = values["fixed_mask"][i]&values["fixed_cosine_valid"][i]
                image_rows.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,image_id=row["image_id"],
                    class_id=int(labels[i]),prediction=int(values["logits"][i].argmax()),
                    correct=bool(values["logits"][i].argmax()==labels[i]),
                    context_difference_norm_mean=float(norms["difference"][i].mean()),
                    signed_cosine_fixed_B_rival_mean=float(values["fixed_signed_cosine"][i][mask].mean()) if mask.any() else None,
                    ClassLevel_concept_accuracy=float(((values["p"][i]>=.5)==truth[i].astype(bool)).mean())))
            keep = ids!="3310"
            sub,_,_ = task_metrics(labels[keep],values["logits"][keep])
            subc,_ = concept_metrics(values["p"][keep],truth[keep])
            sensitivity.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,excluded_VAL_image_id="3310",
                **{k:v for k,v in sub.items() if k!="worst_class_ids"},ClassLevel_concept_accuracy=subc["accuracy"]))
            verify_state(model.core,packed["state_dict"])
            verify_state(model.adapter,packed["adapter_state_dict"])
            require(all(not p.requires_grad and p.grad is None for p in model.parameters()),"inference weights acquired gradients")
            current[arm] = values
            predictions[key] = {k:values[k] for k in ("p","logits","own_rival","fixed_B_rival")}
            del model,packed,norms
            torch.cuda.empty_cache()
            print("FIXED_VAL_COMPLETE",seed,arm,flush=True)
        if seed==0:
            with (ROOT/plan["historical_C3T_run"]/"evaluation/VAL_context_direction_norm_summary.csv").open(
                    newline="",encoding="utf-8") as stream:
                saved = {(r["model"],r["scope"]):r for r in csv.DictReader(stream)}
            for row in seed_norms:
                old = saved[(row["model"],row["scope"])]
                for name,value in row.items():
                    if isinstance(value,(int,float)) and value is not None:
                        np.testing.assert_allclose(value,float(old[name]),atol=3e-6,rtol=3e-6)
        tradeoffs.extend(norm_comparisons(seed,seed_norms))
        for candidate,reference in (("D","B"),("D","C"),("C","B")):
            delta,details = compare(candidate,reference,current,labels,rows,scores,concept_scores)
            delta["ClassLevel_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
            delta["ClassLevel_concept_macro_F1_delta_pp"] = 100*(concept_scores[candidate]["macro_F1"]-concept_scores[reference]["macro_F1"])
            deltas.append(dict(stagea_seed=0,finetune_seed=seed,**delta))
            changes.extend(dict(stagea_seed=0,finetune_seed=seed,**r) for r in details)
            class_deltas.extend(dict(stagea_seed=0,finetune_seed=seed,candidate=candidate,reference=reference,
                class_id=k,class_name=names[k],accuracy_delta_pp=100*(perclass[candidate][k]["accuracy"]-perclass[reference][k]["accuracy"]),
                net_corrected=perclass[candidate][k]["correct"]-perclass[reference][k]["correct"]) for k in range(200))
        for arm in ("C","D"):
            directory = ROOT/plan["historical_C3T_run"]/arm if seed==0 else seed_dir(output,seed)/arm
            with (directory/"epoch_curves.csv").open(newline="",encoding="utf-8") as stream:
                last = list(csv.DictReader(stream))[-1]
            require(int(last["epoch"])==20 and int(last["optimizer_updates"])==1500,"training diagnostics not final")
            training_diagnostics.append(dict(stagea_seed=0,finetune_seed=seed,**last))
        del current
    for filename,values in (("metrics.csv",metrics),("paired_deltas.csv",deltas),
        ("paired_image_changes.csv",changes),("all_200_class_metrics.csv",classes),
        ("all_200_class_deltas.csv",class_deltas),("ClassLevel_all_112_concept_metrics.csv",concepts),
        ("VAL_image_predictions.csv",image_rows),("VAL_context_direction_norm_summary.csv",norm_rows),
        ("context_scale_direction_comparisons.csv",tradeoffs),("TRAIN_final_epoch_context_diagnostics.csv",training_diagnostics),
        ("VAL1197_duplicate_sensitivity.csv",sensitivity)):
        csv_new(report/filename,values)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,
        **{key+"_"+field:value for key,values in predictions.items() for field,value in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"historical_replay_audit.json",dict(status="PASS",replays=replay_rows,
        Seed0_context_norms_and_cosines_reproduced=True,old_results_untouched=True))
    json_new(report/"checkpoint_identities.json",identities)
    json_new(report/"split_access_and_duplicate_sensitivity_audit.json",overlap)
    guard.clean()
    json_new(report/"audit.json",dict(status="COMPLETE",protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[0,1,2,3],
        independent_StageA_seeds=1,new_finetune_seeds=[1,2,3],seed0_was_development_seed=True,
        all_six_new_C_D_epoch20_before_VAL=True,no_best_epoch_or_seed_selection=True,
        TEST_opened=False,VAL1198=True,GT_model_interventions=False,
        attribute_source="only original600 StageA0 TRAIN-L",VAL_concepts_for_reporting_only=True,
        class_level_concepts_are_not_image_level_faithfulness=True,no_new_DINO_encoder_forward=True,
        same_native3584_head_path=True,checkpoints=identities,source_sha256=sources(plan),
        environment=environment(device),timings=timings,access_violations=guard.events,
        norm_scaling_not_causally_ruled_out=True))
    artifacts = {path.name:sha(path) for path in report.iterdir() if path.is_file()}
    json_new(marker,dict(status="COMPLETE",report_directory=tag,artifact_sha256=artifacts,
        stagea_seed=0,finetune_seeds=[0,1,2,3],TEST_opened=False))
    print("VAL_RESULTS_DIRECTORY",report,"run summarize next; TEST unopened",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag",help="same output-only tag as train")
    parser.add_argument("--report-tag",default="evaluation")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,plan = config()
        init_run(output,c,plan)
        execute(output,c,source,plan,args.device,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_evaluation_"+str(time.time_ns())+".json"),
            dict(status="FAIL_STOPPED",error=repr(error),traceback=traceback.format_exc(),
                 training_resumed=False,no_auto_repair=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

"""Fixed epoch20 unified VAL-only evaluation for the paired no-DINO A/B/C run."""
import sys
sys.dont_write_bytecode = True
import argparse

from .common import (PROTOCOL, settings, Guard, register, inputs, numeric, require, sha,
                     read_json, json_new, csv_new, npz_new, failure)


def execute(p,c,source,out,guard,data,device_name):
    import numpy as np
    import torch
    from .run import finish
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.evaluation import infer,task_metrics,concept_metrics,compare
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.audit import verify_state,state_sha
    require(finish(p,out),"all three final endpoints and A replay must complete before VAL")
    gate=read_json(out/"ALL_TRAINING_COMPLETE.json")
    require(not (out/"evaluation").exists(),"evaluation already exists; preserve outputs, no automatic replay")
    device,env=numeric(device_name,p)
    require(env==read_json(out/"TECHNICAL_PASS.json")["environment"],"final inference backend differs")
    train_rows,_,_,_,names,_,_,_,_=data
    guard.phase="EVALUATION_ONLY"
    rows,truth,overlap=load_val_for_evaluation(c,source,train_rows,names,guard)
    labels=np.asarray([r["label"] for r in rows],np.int64)
    predictions,audits,scores,concept_scores={},{},{},{}
    metrics,classes,concepts,sensitivity=[],[],[],[]
    for arm in p["arms"]:
        path=out/arm/"model_epoch20.pt"
        require(sha(path)==gate["checkpoint_sha256"][arm],"fixed checkpoint changed: "+arm)
        packed=torch.load(path,map_location="cpu",weights_only=True)
        require(packed["protocol"]==PROTOCOL and packed["arm"]==arm and packed["seed"]==0
                and packed["epoch"]==20 and packed["global_step"]==1500
                and packed["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
                and packed["frozen_train_weights_sha256"]==sha(out/"frozen_train_weights.npz"),
                "wrong actual no-DINO endpoint")
        model,original=restore_clean(c,source,0,device)
        result=model.load_state_dict(packed["state_dict"],strict=True)
        require(not result.missing_keys and not result.unexpected_keys and len(packed["state_dict"])==450,
                "strict native restore failed")
        verify_state(model,packed["state_dict"])
        verify_state(model,original,frozen_only=True)
        model.eval().requires_grad_(False)
        assert_frozen_modes(model,teacher=True)
        before=state_sha(model.state_dict())
        predictions[arm],audits[arm]=infer(model,rows,c,device,verify_every_batch=True)
        require(state_sha(model.state_dict())==before,"evaluation modified weights/BN")
        scores[arm],per_class,_=task_metrics(labels,predictions[arm]["logits"])
        concept_scores[arm],per_concept=concept_metrics(predictions[arm]["p"],truth)
        metrics.append(dict(arm=arm,stagea_seed=0,finetune_seed=0,
            **{k:scores[arm][k] for k in ("Overall","Macro_F1","Balanced","Worst","images","correct")},
            ClassLevel_concept_accuracy=concept_scores[arm]["accuracy"],
            ClassLevel_concept_macro_F1=concept_scores[arm]["macro_F1"]))
        classes.extend(dict(arm=arm,**r) for r in per_class)
        concepts.extend(dict(arm=arm,**r) for r in per_concept)
        keep=np.asarray([r["image_id"]!="3310" for r in rows])
        sub,_,_=task_metrics(labels[keep],predictions[arm]["logits"][keep])
        cs,_=concept_metrics(predictions[arm]["p"][keep],truth[keep])
        sensitivity.append(dict(arm=arm,**{k:sub[k] for k in ("Overall","Macro_F1","Balanced","Worst","images")},
            ClassLevel_concept_accuracy=cs["accuracy"],ClassLevel_concept_macro_F1=cs["macro_F1"]))
        del model,packed,original
        torch.cuda.empty_cache()
    paired,changes=[],[]
    for candidate,reference in (("C","A"),("C","B"),("B","A")):
        delta,per_image=compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        paired.append(delta)
        changes.extend(per_image)
    report=out/"evaluation"
    report.mkdir(exist_ok=False)
    csv_new(report/"VAL_metrics.csv",metrics)
    csv_new(report/"VAL_paired_deltas.csv",paired)
    csv_new(report/"VAL_paired_image_changes.csv",changes)
    csv_new(report/"VAL_200_class_metrics.csv",classes)
    csv_new(report/"VAL_112_ClassLevel_concept_metrics.csv",concepts)
    csv_new(report/"VAL1197_duplicate_sensitivity.csv",sensitivity)
    csv_new(report/"VAL_manifest.csv",(
        dict(global_index=i,image_id=r["image_id"],class_id=r["label"],physical_key=r["physical_key"],
             image_sha256=r["image_sha256"]) for i,r in enumerate(rows)))
    csv_new(report/"VAL_image_predictions.csv",(
        dict(arm=arm,image_id=r["image_id"],class_id=int(labels[i]),prediction=int(v["logits"][i].argmax()),
             correct=bool(v["logits"][i].argmax()==labels[i]),physical_key=r["physical_key"])
        for arm,v in predictions.items() for i,r in enumerate(rows)))
    arrays=dict(image_ids=np.asarray([r["image_id"] for r in rows]),labels=labels)
    for arm,v in predictions.items():
        arrays[arm+"_p"],arrays[arm+"_logits"]=v["p"],v["logits"]
    npz_new(report/"VAL_predictions.npz",**arrays)
    supported=all(delta["Overall_delta_pp"]>0 and delta["Macro_F1_delta_pp"]>0 for delta in paired[:2])
    verdict="DESCRIPTIVE_NO_DINO_INCREMENTAL_SIGNAL_SINGLE_FT_SEED" if supported else "NO_CLEAR_ADVANTAGE_OVER_BOTH_FIXED_CONTROLS_NO_SEARCH"
    guard.clean()
    register(p,c,source,out,guard)
    lines=["# C3T no-DINO: fixed paired Seed0 ablation","",
        "A=fresh F0; B=extra0.1 ordinary L BCE; C=extra0.1 original Top1 C3T. No adapter/new parameters.","",
        "| Arm | Overall % | Macro-F1 % | Balanced % | Worst % | Class concept Acc % | Class concept Macro-F1 % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in metrics:
        lines.append("| "+r["arm"]+" | "+" | ".join(f"{100*r[k]:.4f}" for k in
            ("Overall","Macro_F1","Balanced","Worst","ClassLevel_concept_accuracy","ClassLevel_concept_macro_F1"))+" |")
    lines += ["","Decision: "+verdict,"",p["decision"],"",
        "Primary comparisons C-A and C-B; B-A is the ordinary concept-supervision control.",
        "One shared StageA0 and one paired FT0; not independent StageA replication or statistical significance.",
        "A replay checked450 original F0 state tensors before B/C; new file SHA differs because metadata labels differ.",
        "B/C masks and gradient magnitudes differ; equal0.1 coefficients do not imply equal gradients.",
        "C3T remains free-norm: any gain cannot be assigned solely to Context direction.",
        "Concept scores are class-level proxy agreement, not image-specific or causal faithfulness.",
        "Known TRAIN3340/VAL3310 content duplicate retained in1198 primary;1197 sensitivity separate.",
        "No TEST access, best-epoch selection or hyperparameter search follows these outputs.",""]
    with (report/"RESULTS.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    json_new(report/"EVALUATION_AUDIT.json",dict(status="COMPLETE",protocol=PROTOCOL,
        RUN_sha256=sha(out/"RUN.json"),training_gate_sha256=sha(out/"ALL_TRAINING_COMPLETE.json"),
        checkpoints=gate["checkpoint_sha256"],environment=env,forward_audits=audits,overlap=overlap,
        DINO_features_or_weights_used=False,new_parameters=0,model_inputs="images only; no GT/interventions",
        metrics_sha256=sha(report/"VAL_metrics.csv"),predictions_sha256=sha(report/"VAL_predictions.npz"),
        verdict=verdict,TEST_opened=False,no_best_epoch_or_seed_selection=True))
    json_new(out/"FINAL_VAL_COMPLETE.json",dict(status="COMPLETE",protocol=PROTOCOL,
        report=report.relative_to(out).as_posix(),report_sha256=sha(report/"RESULTS.md"),
        evaluation_audit_sha256=sha(report/"EVALUATION_AUDIT.json"),TEST_opened=False))
    print("NO_DINO_FIXED_FINAL_VAL_COMPLETE",report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    p,c,source,out=settings()
    guard=Guard(p,c,source,out)
    try:
        register(p,c,source,out,guard)
        data=inputs(p,c,source,out,guard)
        execute(p,c,source,out,guard,data,args.device)
        guard.clean()
    except BaseException as error:
        failure(out,"evaluation",error)
        raise


if __name__=="__main__":
    main()


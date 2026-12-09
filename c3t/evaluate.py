"""Owner-only fixed epoch20 B/C/D VAL evaluation. No training, TEST, best-epoch selection or tuning."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,setup,config,init_run,
    sources,Guard,load_train,runtime,environment,existing_inputs,attributes,make_student,assert_frozen,direction)


def load_final(name,output,c,source,plan,gate,original,device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    model,initial = make_student(c,source,"B",device)
    del initial
    path = ROOT/plan["reference_B"]["checkpoint"] if name=="B" else output/name/"model_epoch20.pt"
    digest = plan["reference_B"]["checkpoint_sha256"] if name=="B" else gate["checkpoint_sha256"][name]
    require(sha(path)==digest,"final checkpoint changed: "+name)
    packed = torch.load(path,map_location="cpu",weights_only=True)
    require(packed["protocol"]==(c["protocol"] if name=="B" else PROTOCOL)
        and packed["arm"]==name and packed["seed"]==0 and packed["epoch"]==20 and packed["global_step"]==1500
        and packed["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
        and packed["adapter_config"]==c["adapter"] and packed["fusion_interface"]==c["fusion_interface"]
        and packed["cache_sha256"]==gate["cache_sha256"] and packed["schedule_sha256"]==gate["schedule_sha256"],
        "not the fixed final B/C/D state")
    if name!="B":
        require(packed["stagea_seed"]==packed["finetune_seed"]==0
            and packed["auxiliary_loss"]==plan[name] and packed["attributes_sha256"]==gate["attributes_sha256"]
            and packed["training_source_sha256"]==read_json(output/"RUN.json")["training_source_sha256"],
            "C/D initialization/attribute/source binding mismatch")
    require(len(packed["state_dict"])==450 and len(packed["adapter_state_dict"])==4,"incomplete core/adapter state")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    verify_state(model.core,original,frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    return model,packed,dict(path=path.relative_to(ROOT).as_posix(),sha256=digest,epoch=20,updates=1500,strict=True)


def val_features(c,plan,rows,labels):
    import numpy as np
    origin = ROOT/plan["reference_B"]["run"]
    path = origin/"evaluation/VAL_DINO_features.npz"
    require(sha(path)==plan["reference_B"]["VAL_cache_sha256"],"original B VAL CLS cache changed")
    audit = read_json(origin/"evaluation/evaluation_audit.json")
    require(audit["status"]=="COMPLETE" and audit["checkpoints"]["B"]["checkpoint_sha256"]
            ==plan["reference_B"]["checkpoint_sha256"],"not the authentic B VAL identity")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in rows])
        features = data["features"]
    require(features.shape==(1198,768) and features.dtype==np.float32 and np.isfinite(features).all(),"invalid VAL CLS cache")
    return features


def infer(model,rows,labels,c,features,attribute,device,fixed_rivals=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    arrays = {k:[] for k in ("p","logits","own_rival","fixed_B_rival",
        "fixed_q","fixed_t","fixed_mask","fixed_signed_cosine","fixed_cosine_valid","fixed_W_difference_norm",
        "own_q","own_t","own_mask","own_signed_cosine","own_cosine_valid")}
    norms = {k:[] for k in ("positive","negative","difference","midpoint","native_z")}
    started = time.perf_counter()
    attr = {k:torch.from_numpy(v).to(device) for k,v in attribute.items()}
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            values = model(images.to(device),torch.from_numpy(features[ix]).to(device))
            rebuilt = model.core.c2y_model(values["z"].flatten(1))
            torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)
            require(values["z"].shape[1:]==(112,32),"native concept path changed")
            y = torch.from_numpy(labels[ix]).to(device)
            own = direction(model,values,y,attr)
            r = own["rival"] if fixed_rivals is None else torch.from_numpy(fixed_rivals[ix]).to(device)
            fixed = direction(model,values,y,attr,rival=r)
            positive,negative = values["positive"].double(),values["negative"].double()
            difference = positive-negative
            for key,array in (("positive",positive),("negative",negative),("difference",difference),
                              ("midpoint",(positive+negative)/2),("native_z",values["z"].double())):
                norms[key].append(array.norm(dim=-1).cpu().numpy())
            arrays["p"].append(values["p"].cpu().numpy())
            arrays["logits"].append(values["logits"].cpu().numpy())
            arrays["own_rival"].append(own["rival"].cpu().numpy())
            arrays["fixed_B_rival"].append(r.cpu().numpy())
            for prefix,bundle in (("own",own),("fixed",fixed)):
                denominator = bundle["w"].double().norm(dim=-1)*difference.norm(dim=-1)
                valid = denominator>0
                cosine = torch.zeros_like(bundle["q"],dtype=torch.float64)
                cosine[valid] = (bundle["t"][valid].double()*(bundle["w"].double()*difference).sum(-1)[valid]/denominator[valid])
                arrays[prefix+"_q"].append(bundle["q"].cpu().numpy())
                arrays[prefix+"_t"].append(bundle["t"].cpu().numpy())
                arrays[prefix+"_mask"].append(bundle["class_opposite"].cpu().numpy())
                arrays[prefix+"_signed_cosine"].append(cosine.cpu().numpy())
                arrays[prefix+"_cosine_valid"].append(valid.cpu().numpy())
            arrays["fixed_W_difference_norm"].append(fixed["w"].double().norm(dim=-1).cpu().numpy())
    return ({k:np.concatenate(v) for k,v in arrays.items()},{k:np.concatenate(v) for k,v in norms.items()},
            dict(images=len(rows),seconds=time.perf_counter()-started,all_logits_from_native3584=True,
                 no_GT_model_inputs=True,diagnostic_class_states_from_TRAIN_L_only=True))


def norm_summary(name,values,norms):
    import numpy as np
    rows = []
    for scope in ("own","fixed"):
        mask = values[scope+"_mask"]
        valid = mask&values[scope+"_cosine_valid"]
        count = int(mask.sum())
        q,t = values[scope+"_q"][mask].astype(np.float64),values[scope+"_t"][mask].astype(np.float64)
        row = dict(model=name,scope="own_rival" if scope=="own" else "fixed_B_rival",
            eligible_slots=count,eligible_images=int(mask.any(1).sum()),
            annotation_scope="TRAIN_L_class_attributes_posthoc_VAL_diagnostic_only",
            signed_q_mean=float((t*q).mean()) if count else None,
            q_abs_mean=float(np.abs(q).mean()) if count else None,
            aligned_fraction=float((t*q>0).mean()) if count else None,
            C3T_diagnostic_softplus=float(np.logaddexp(0,-t*q).mean()) if count else None,
            signed_cosine_mean=float(values[scope+"_signed_cosine"][valid].mean()) if valid.any() else None,
            cosine_defined_slots=int(valid.sum()))
        for key,array in norms.items():
            row[key+"_norm_mean"] = float(array.mean())
            row[key+"_norm_max"] = float(array.max())
        row["selected_difference_norm_mean"] = float(norms["difference"][mask].mean()) if count else None
        row["selected_W_difference_norm_mean"] = float(values["fixed_W_difference_norm"][mask].mean()) if (
            count and scope=="fixed") else None
        rows.append(row)
    return rows


def replay_B(plan,c,rows,labels,values):
    import numpy as np
    path = ROOT/plan["reference_B"]["run"]/"evaluation/VAL_predictions.npz"
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_allclose(values["logits"],data["B_logits"],atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
        np.testing.assert_allclose(values["p"],data["B_p"],atol=c["replay_p_atol"],rtol=0)
        np.testing.assert_array_equal(values["logits"].argmax(1),data["B_logits"].argmax(1))
    require(abs(float((values["logits"].argmax(1)==labels).mean())-plan["reference_B"]["expected_Overall"])<1e-14,
            "historical B Overall not reproduced")
    return dict(status="PASS",B_retrained=False,checkpoint_sha256=plan["reference_B"]["checkpoint_sha256"],
        original_predictions_sha256=sha(path),all_top1_equal=True)


def write_brief(report,metrics,deltas,norms,decision):
    def table(columns,rows):
        lines = ["| "+" | ".join(label for _,label in columns)+" |",
                 "| "+" | ".join("---" for _ in columns)+" |"]
        for row in rows:
            lines.append("| "+" | ".join("" if row[key] is None else
                "%.6f"%row[key] if isinstance(row[key],float) else str(row[key]) for key,_ in columns)+" |")
        return "\n".join(lines)
    lines = ["# C3T fixed Seed0 results","",
        "Same StageA0 and fine-tuning seed0. B is the existing epoch20 reference; C/D start independently from C0.",
        "No TEST or best-epoch selection. Class-level concept metrics are proxies, not image-level causal fidelity.","",
        table([("model","Model"),("Overall","Overall fraction"),("Macro_F1","Macro-F1 fraction"),
            ("Balanced","Balanced fraction"),("ClassLevel_concept_accuracy","Class concept accuracy"),
            ("ClassLevel_concept_macro_F1","Concept macro-F1")],metrics),"",
        table([("candidate","Candidate"),("reference","Reference"),("Overall_delta_pp","Overall pp"),
            ("Macro_F1_delta_pp","Macro-F1 pp"),("corrected","Corrected"),("added_errors","Worsened"),
            ("net_correct","Net")],deltas),"",
        "Verdict: **"+decision["verdict"]+"**","",
        "C has extra BCE over all legal primary-L slots; D uses only reliable opposite slots. Coefficient equality does not match gradient magnitudes.",
        "Inspect auxiliary_gradient_magnitudes.json and actual class/concept/pair/image supervision counts.",
        "Inspect VAL_context_direction_norm_summary.csv (especially fixed_B_rival) and norm_tradeoff_diagnostics.json.",
        "Lower softplus/larger signed q can result from larger context differences; compare signed cosine and absolute norms. No scale-free guarantee.",
        "The head and probability generator receive no DIRECT C3T gradient; original base losses still train them.",
        "No independent causal-concept, novelty, multi-StageA or statistical-significance claim. No loss-weight search.",""]
    with (report/"RESULTS.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def execute(output,c,source,plan,device_name,tag):
    import numpy as np
    import torch
    from .train import finish_gate
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    require(finish_gate(output,c,plan),"finish C and D epoch20 before any VAL read")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    done = output/"FINAL_EVALUATION_COMPLETE.json"
    if done.exists():
        receipt = read_json(done)
        report = output/receipt["report_directory"]
        require(sha(report/"audit.json")==receipt["audit_sha256"],"completed evaluation changed")
        print("REUSE_COMPLETE additional_VAL_forwards=0",report,flush=True)
        return
    require(tag and len(tag)<=64 and all(x.isascii() and (x.isalnum() or x in "_-") for x in tag),"invalid report-only tag")
    report = output/tag
    require(not report.exists(),"partial report cannot overwrite; use a fresh report tag")
    report.mkdir()
    guard = Guard(c,source,output,plan)
    train_rows,train_y,L,targets,names = load_train(c,source,guard,output)
    attribute,meta = attributes(output,c,source,train_rows,train_y,L,targets)
    _,cache_audit,_,_,_ = existing_inputs(output,c,plan,train_rows,train_y)
    device = runtime(device_name)
    require(environment(device)==cache_audit["environment"]==read_json(output/"student_environment.json"),"backend differs")
    guard.phase = "EVALUATION_ONLY"
    rows,truth,overlap = load_val_for_evaluation(c,source,train_rows,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    features = val_features(c,plan,rows,labels)
    c0,original = restore_clean(c,source,0,device)
    del c0
    predictions,scores,concept_scores,perclass,matrices,checkpoints,timings = {},{},{},{},{},{},{}
    metric_rows,class_rows,concept_rows,image_rows,norm_rows,sensitivity = [],[],[],[],[],[]
    fixed_B_rivals = None
    for name in ("B","C","D"):
        model,packed,checkpoints[name] = load_final(name,output,c,source,plan,gate,original,device)
        values,norms,timings[name] = infer(model,rows,labels,c,features,attribute,device,fixed_B_rivals)
        if name=="B":
            fixed_B_rivals = values["own_rival"]
            json_new(report/"unchanged_B_replay.json",replay_B(plan,c,rows,labels,values))
        np.testing.assert_array_equal(values["fixed_B_rival"],fixed_B_rivals)
        scores[name],perclass[name],matrices[name] = task_metrics(labels,values["logits"])
        concept_scores[name],details = concept_metrics(values["p"],truth)
        metric_rows.append(dict(model=name,**{k:v for k,v in scores[name].items() if k!="worst_class_ids"},
            ClassLevel_concept_accuracy=concept_scores[name]["accuracy"],ClassLevel_concept_macro_F1=concept_scores[name]["macro_F1"]))
        class_rows.extend(dict(model=name,class_name=names[r["class_id"]],**r) for r in perclass[name])
        concept_rows.extend(dict(model=name,annotation_scope="preprocessed_CLASS_level_VAL_reporting_only",**r) for r in details)
        norm_rows.extend(norm_summary(name,values,norms))
        image_rows.extend(dict(model=name,image_id=row["image_id"],class_id=int(labels[i]),
            prediction=int(values["logits"][i].argmax()),correct=bool(values["logits"][i].argmax()==labels[i]),
            context_difference_norm_mean=float(norms["difference"][i].mean()),
            ClassLevel_concept_accuracy=float(((values["p"][i]>=.5)==truth[i].astype(bool)).mean()))
            for i,row in enumerate(rows))
        keep = ids!="3310"
        sub,_,_ = task_metrics(labels[keep],values["logits"][keep])
        subconcept,_ = concept_metrics(values["p"][keep],truth[keep])
        sensitivity.append(dict(model=name,excluded_VAL_image_id="3310",
            **{k:v for k,v in sub.items() if k!="worst_class_ids"},ClassLevel_concept_accuracy=subconcept["accuracy"]))
        verify_state(model.core,packed["state_dict"])
        verify_state(model.adapter,packed["adapter_state_dict"])
        predictions[name] = values
        del model,packed
        torch.cuda.empty_cache()
        print("FIXED_EPOCH20_VAL_COMPLETE",name,flush=True)
    deltas,changes,class_deltas = [],[],[]
    for candidate,reference in (("D","B"),("D","C"),("C","B")):
        delta,detail = compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        delta["ClassLevel_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        delta["ClassLevel_concept_macro_F1_delta_pp"] = 100*(concept_scores[candidate]["macro_F1"]-concept_scores[reference]["macro_F1"])
        deltas.append(delta)
        changes.extend(detail)
        class_deltas.extend(dict(candidate=candidate,reference=reference,class_id=k,class_name=names[k],
            accuracy_delta_pp=100*(perclass[candidate][k]["accuracy"]-perclass[reference][k]["accuracy"]),
            net_corrected=perclass[candidate][k]["correct"]-perclass[reference][k]["correct"]) for k in range(200))
    lookup = {r["model"]:r for r in norm_rows if r["scope"]=="fixed_B_rival"}
    tradeoffs = []
    for ref in ("B","C"):
        d,r = lookup["D"],lookup[ref]
        tradeoffs.append(dict(reference=ref,
            D_to_reference_difference_norm_ratio=d["difference_norm_mean"]/r["difference_norm_mean"] if r["difference_norm_mean"]>0 else None,
            D_to_reference_q_abs_ratio=d["q_abs_mean"]/r["q_abs_mean"] if r["q_abs_mean"] and d["q_abs_mean"] is not None else None,
            D_to_reference_W_difference_norm_ratio=d["selected_W_difference_norm_mean"]/r["selected_W_difference_norm_mean"]
                if r["selected_W_difference_norm_mean"] and d["selected_W_difference_norm_mean"] is not None else None,
            signed_cosine_difference=d["signed_cosine_mean"]-r["signed_cosine_mean"]
                if d["signed_cosine_mean"] is not None and r["signed_cosine_mean"] is not None else None,
            C3T_diagnostic_softplus_difference=d["C3T_diagnostic_softplus"]-r["C3T_diagnostic_softplus"]
                if d["C3T_diagnostic_softplus"] is not None and r["C3T_diagnostic_softplus"] is not None else None))
    D_audit = read_json(output/"D/training_audit.json")
    observed = all(r["Overall_delta_pp"]>0 and r["Macro_F1_delta_pp"]>0 for r in deltas[:2])
    signal = (D_audit["eligible_C3T_slot_exposures"]>0 and D_audit["active_C3T_route_checked"]
              and D_audit["C3T_nonzero_context_gradient_observed"])
    decision = dict(verdict="DESCRIPTIVE_SINGLE_SEED_TASK_GAIN_OVER_B_AND_C" if observed and signal else
        "NO_INDEPENDENT_TASK_GAIN_OR_NO_ACTIVE_C3T_SUPERVISION",
        D_task_gain_over_B_and_C=observed,C3T_active_supervision=signal,
        norm_scaling_not_ruled_out=True,concept_tradeoffs_must_be_read=True,mask_and_gradient_budgets_differ=True,
        independent_causal_or_multiSeed_claim=False,no_parameter_search=True)
    for filename,data in (("metrics.csv",metric_rows),("paired_deltas.csv",deltas),("paired_image_changes.csv",changes),
        ("all_200_class_metrics.csv",class_rows),("all_200_class_deltas.csv",class_deltas),
        ("ClassLevel_all_112_concept_metrics.csv",concept_rows),("VAL_image_predictions.csv",image_rows),
        ("VAL_context_direction_norm_summary.csv",norm_rows),("VAL1197_duplicate_sensitivity.csv",sensitivity)):
        csv_new(report/filename,data)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,
        **{name+"_"+k:v for name,values in predictions.items() for k,v in values.items()})
    npz_new(report/"VAL_confusion_matrices.npz",**matrices)
    json_new(report/"norm_tradeoff_diagnostics.json",dict(comparisons=tradeoffs,no_norm_regularizer_added=True,
        normalized_cosine_is_diagnostic_only=True,norm_growth_alone_is_not_directional_or_task_success=True))
    json_new(report/"decision.json",decision)
    json_new(report/"split_access_and_inherited_overlap.json",overlap)
    guard.clean()
    json_new(report/"audit.json",dict(status="COMPLETE",protocol=PROTOCOL,checkpoints=checkpoints,source_sha256=sources(plan),
        all_C_D_epoch20_before_VAL=True,TEST_opened=False,GT_model_interventions=False,
        class_attributes_from_TRAIN_L_only=True,VAL_concepts_for_reporting_only=True,
        same_native3584_head_path=True,no_new_DINO_encoder_forward=True,environment=environment(device),timing=timings,
        access_violations=guard.events))
    write_brief(report,metric_rows,deltas,norm_rows,decision)
    json_new(done,dict(status="COMPLETE",report_directory=tag,audit_sha256=sha(report/"audit.json")))
    print("RESULT_DIRECTORY",report,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",default="c3t/runs/seed0")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--report-tag",default="evaluation")
    args = parser.parse_args()
    output = setup(run_dir=args.run_dir)
    try:
        c,source,plan = config()
        init_run(output,c,plan)
        execute(output,c,source,plan,args.device,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_evaluation_"+str(time.time_ns())+".json"),
                 dict(status="FAIL_STOPPED",error=repr(error),traceback=traceback.format_exc(),training_resumed=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

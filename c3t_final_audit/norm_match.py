"""Owner-only VAL1198 post-training d-norm sensitivity. No TRAIN images, TEST, training or scale search."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .common import (ROOT,PROTOCOL,require,sha,read_json,read_csv,json_new,csv_new,npz_new,setup,plan,
    Guard,config,freeze,check_sources,load_students,native_gate,unchanged,
    metric_record,assert_metrics,completed,artifact_hashes)


def train_identity_only(p,guard):
    require(sha(ROOT/p["train_manifest"])==p["train_manifest_sha256"],"TRAIN identity manifest changed")
    rows = []
    for r in read_csv(ROOT/p["train_manifest"]):
        path = (guard.image_root/r["physical_key"]).resolve()
        require(path.is_relative_to(guard.image_root),"identity path escapes image root")
        rows.append(dict(global_index=int(r["global_index"]),image_id=r["image_id"],label=int(r["class_id"]),physical_key=r["physical_key"],
            path=str(path),image_sha256=r["image_sha256"]))
    require(len(rows)==4796 and len({r["image_id"] for r in rows})==4796,"invalid certified TRAIN identity metadata")
    # Metadata-only membership and known duplicate audit; no TRAIN image/pickle/concept targets are opened.
    guard.train_images = {ROOT/r["path"] for r in rows}
    names = {r["label"]:r["physical_key"].split("/",1)[0].split(".",1)[1] for r in rows}
    require(set(names)==set(range(200)),"class identity names incomplete")
    return rows,names


def val_inputs(p,b,source,guard):
    import numpy as np
    from concept_consistent_reweight.data import load_val_for_evaluation
    train,names = train_identity_only(p,guard)
    rows,truth,overlap = load_val_for_evaluation(b,source,train,names,guard)
    ids = np.asarray([r["image_id"] for r in rows])
    labels = np.asarray([r["label"] for r in rows],np.int64)
    for name,digest in p["norm"]["reference_pins"].items():
        require(sha(ROOT/name)==digest,"frozen Seed0 VAL replay reference changed: "+name)
    cache = ROOT/p["norm"]["cached_VAL_CLS"]
    require(sha(cache)==p["norm"]["cached_VAL_CLS_sha256"],"certified VAL CLS cache changed")
    with np.load(cache,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],ids)
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in rows])
        features = data["features"]
    require(len(rows)==1198 and features.shape==(1198,768) and features.dtype==np.float32
        and np.isfinite(features).all(),"original complete VAL/real CLS layout changed")
    path = ROOT/p["norm"]["reference_run"]/"evaluation/VAL_predictions.npz"
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],ids)
        np.testing.assert_array_equal(data["labels"],labels)
        reference = {name:{key:data["seed0_"+name+"_"+key] for key in ("p","logits")} for name in ("B","D")}
    return rows,truth,labels,features,reference,names,overlap


def materials(model,values,p,b):
    import torch
    positive,negative = values["positive"].double(),values["negative"].double()
    probability = values["p"].double()
    m,d = (positive+negative)/2,(positive-negative)/2
    algebra = m+(2*probability-1).unsqueeze(-1)*d
    formula = model.core.compute_concept_embedding(positive,negative,probability)
    rule = p["norm"]["reconstruction"]
    torch.testing.assert_close(algebra,formula,atol=rule["double_atol"],rtol=rule["double_rtol"])
    converted = algebra.to(values["z"].dtype)
    torch.testing.assert_close(converted,values["z"],atol=rule["embedding_atol"],rtol=rule["embedding_rtol"])
    logits = model.core.c2y_model(converted.flatten(1))
    torch.testing.assert_close(logits,values["logits"],atol=b["replay_logits_atol"],rtol=b["replay_logits_rtol"])
    torch.testing.assert_close(logits.argmax(1),values["logits"].argmax(1),atol=0,rtol=0)
    return dict(m=m,d=d,probability=probability),dict(
        z_algebra_max_abs=float((converted-values["z"]).abs().max()),
        logits_identity_reconstruction_max_abs=float((logits-values["logits"]).abs().max()),
        float32_top1_identity=True)


def norm_arrays(positive,negative,z):
    return dict(m=((positive.double()+negative.double())/2).norm(dim=-1),
        d=((positive.double()-negative.double())/2).norm(dim=-1),
        positive=positive.double().norm(dim=-1),negative=negative.double().norm(dim=-1),
        native_z=z.double().norm(dim=-1))


def matched(model,original,material,target_d,p):
    import torch
    source_d = material["d"]
    source_norm,target_norm = source_d.norm(dim=-1),target_d.norm(dim=-1)
    eps = p["norm"]["eps"]
    zero_source,zero_target = source_norm==0,target_norm==0
    near_zero = (source_norm>0)&(source_norm<=eps)
    unmatchable = zero_source&~zero_target
    # Exact requested denominator. A zero source has no direction; NEVER fabricate one.
    scale = target_norm/(source_norm+eps)
    scale = torch.where(zero_source,torch.zeros_like(scale),scale)
    changed_d = source_d*scale.unsqueeze(-1)
    require(torch.isfinite(scale).all() and torch.isfinite(changed_d).all(),"nonfinite fixed norm match")
    actual_norm = changed_d.norm(dim=-1)
    expected = target_norm*source_norm/(source_norm+eps)
    rule = p["norm"]["reconstruction"]
    torch.testing.assert_close(actual_norm,expected,atol=rule["double_atol"],rtol=rule["double_rtol"])
    require((changed_d[zero_source]==0).all() and (changed_d[zero_target]==0).all(),"zero norm handling changed")
    cosine_valid = (source_norm>0)&(actual_norm>0)
    cosine = torch.zeros_like(source_norm)
    cosine[cosine_valid] = ((source_d*changed_d).sum(-1)[cosine_valid]/
        (source_norm[cosine_valid]*actual_norm[cosine_valid]))
    if bool(cosine_valid.any()):
        torch.testing.assert_close(cosine[cosine_valid],torch.ones_like(cosine[cosine_valid]),
            atol=rule["double_atol"],rtol=rule["double_rtol"])
    m,probability = material["m"],material["probability"]
    positive,negative = m+changed_d,m-changed_d
    z_formula = model.core.compute_concept_embedding(positive,negative,probability)
    algebra = m+(2*probability-1).unsqueeze(-1)*changed_d
    torch.testing.assert_close(z_formula,algebra,atol=rule["double_atol"],rtol=rule["double_rtol"])
    torch.testing.assert_close((positive+negative)/2,m,atol=rule["double_atol"],rtol=rule["double_rtol"])
    z = z_formula.to(original["z"].dtype)
    _,logits = model.core.predict_task_from_concept_embedding(z)
    rebuilt = model.core.c2y_model(z.flatten(1))
    torch.testing.assert_close(logits,rebuilt,atol=0,rtol=0)
    require(torch.isfinite(logits).all() and not logits.requires_grad,"invalid frozen norm-matched native logits")
    audit = dict(source_d_norm=source_norm,target_d_norm=target_norm,matched_d_norm=actual_norm,scale=scale,
        source_zero=zero_source,target_zero=zero_target,source_near_zero=near_zero,
        zero_source_positive_target_unmatchable=unmatchable,direction_cosine=cosine,direction_defined=cosine_valid,
        target_minus_actual_norm=target_norm-actual_norm)
    return dict(p=original["p"],logits=logits),norm_arrays(positive,negative,z),audit


def execute(output,p,b,source,c3t_plan,guard,device_name):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.audit import state_sha
    from dino_sscbe.method import runtime,environment
    frozen = freeze(output,p,"val_norm_match")
    require(not (output/"NORM_MATCH_STARTED.json").exists(),"partial diagnostic preserved; no automatic repeat or scale changes")
    device = runtime(device_name)
    require(environment(device)==read_json(ROOT/"dino_sscbe/runs/seed0/student_environment.json"),
        "original B numerical environment differs")
    models,identities = load_students(b,source,c3t_plan,p,device)
    json_new(output/"checkpoint_and_model_audit.json",identities)
    json_new(output/"environment.json",environment(device))
    json_new(output/"NORM_MATCH_STARTED.json",dict(protocol=PROTOCOL,VAL_images=1198,TEST_opened=False,
        eps=p["norm"]["eps"],no_scale_search=True,all_model_parameters_frozen=True))
    guard.phase = "EVALUATION_ONLY"
    rows,truth,labels,features,reference,names,overlap = val_inputs(p,b,source,guard)
    before = {name:state_sha(model.state_dict()) for name,model in models.items()}
    loader = DataLoader(EvalImages(rows,b),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    conditions = p["norm"]["conditions"]
    collected = {name:dict(p=[],logits=[]) for name in conditions}
    norms = {name:{key:[] for key in ("m","d","positive","negative","native_z")} for name in conditions}
    matching = {"D_DNORM_TO_B":{},"B_DNORM_TO_D":{}}
    formula_errors = []
    fixed_rivals = []
    started = time.perf_counter()
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            require(all(sha(rows[i]["path"])==rows[i]["image_sha256"] for i in ix),"VAL image changed after identity audit")
            images = images.to(device)
            cls = torch.from_numpy(features[ix]).to(device)
            original = {name:model(images,cls) for name,model in models.items()}
            material = {}
            for name,values in original.items():
                native_gate(models[name],values)
                for key in ("p","logits"):
                    np.testing.assert_allclose(values[key].cpu().numpy(),reference[name][key][ix],
                        atol=b["replay_p_atol"] if key=="p" else b["replay_logits_atol"],
                        rtol=0 if key=="p" else b["replay_logits_rtol"])
                np.testing.assert_array_equal(values["logits"].argmax(1).cpu().numpy(),reference[name]["logits"][ix].argmax(1))
                np.testing.assert_array_equal(values["p"].cpu().numpy()>=.5,reference[name]["p"][ix]>=.5)
                material[name],errors = materials(models[name],values,p,b)
                formula_errors.append(dict(batch=step,model=name,**errors))
                condition = name+"_NATIVE"
                for key in ("p","logits"):
                    collected[condition][key].append(values[key].cpu().numpy())
                for key,array in norm_arrays(values["positive"],values["negative"],values["z"]).items():
                    norms[condition][key].append(array.cpu().numpy())
            # True y is used only to define a POSTHOC reported fixed rival, never to select a scaling factor.
            competitors = original["B"]["logits"].detach().clone()
            competitors.scatter_(1,torch.from_numpy(labels[ix]).to(device)[:,None],float("-inf"))
            fixed_rivals.append(competitors.argmax(1).cpu().numpy())
            for condition,name,other in (("D_DNORM_TO_B","D","B"),("B_DNORM_TO_D","B","D")):
                values,measured,audit = matched(models[name],original[name],material[name],material[other]["d"],p)
                require(torch.equal(values["p"],original[name]["p"]),"probability changed during d-only intervention")
                for key in ("p","logits"):
                    collected[condition][key].append(values[key].cpu().numpy())
                for key,array in measured.items():
                    norms[condition][key].append(array.cpu().numpy())
                for key,array in audit.items():
                    matching[condition].setdefault(key,[]).append(array.cpu().numpy())
            print("FIXED_VAL_NORM_MATCH_PROGRESS",min((step+1)*64,len(rows)),"/1198 TEST unopened",flush=True)
    unchanged(models,before)
    predictions = {name:{key:np.concatenate(v) for key,v in arrays.items()} for name,arrays in collected.items()}
    norms = {name:{key:np.concatenate(v) for key,v in arrays.items()} for name,arrays in norms.items()}
    matching = {name:{key:np.concatenate(v) for key,v in arrays.items()} for name,arrays in matching.items()}
    for name in ("B","D"):
        assert_metrics(metric_record(labels,predictions[name+"_NATIVE"],truth),p["norm"]["expected_seed0_metrics"][name])
    for name,digest in p["norm"]["reference_pins"].items():
        require(sha(ROOT/name)==digest,"VAL reference changed during diagnostic")
    require(sha(ROOT/b["image_reference"])==p["norm"]["image_identity_reference"]["sha256"],
        "image identity reference changed during diagnostic")
    check_sources(frozen)
    require(all(sha(ROOT/v["path"])==v["sha256"] for v in p["models"].values()),"frozen checkpoint changed")
    csv_new(output/"VAL_manifest.csv",(dict(index=i,image_id=r["image_id"],class_id=r["label"],
        physical_key=r["physical_key"],image_sha256=r["image_sha256"]) for i,r in enumerate(rows)))
    npz_new(output/"VAL_predictions.npz",image_ids=np.asarray([r["image_id"] for r in rows]),
        labels=labels,concept_truth=truth,fixed_B_native_rival=np.concatenate(fixed_rivals),
        **{condition+"_"+key:array for condition,values in predictions.items() for key,array in values.items()})
    npz_new(output/"VAL_context_norm_blocks.npz",
        **{condition+"_"+key:array for condition,values in norms.items() for key,array in values.items()})
    npz_new(output/"VAL_matching_blocks.npz",
        **{condition+"_"+key:array for condition,values in matching.items() for key,array in values.items()})
    csv_new(output/"native_formula_reconstruction_audit.csv",formula_errors)
    json_new(output/"split_and_duplicate_audit.json",overlap)
    guard.clean()
    json_new(output/"norm_match_audit.json",dict(status="COMPLETE",eps=p["norm"]["eps"],
        zero_source_positive_target_unmatchable_slots={name:int(v["zero_source_positive_target_unmatchable"].sum())
            for name,v in matching.items()},
        near_zero_source_slots={name:int(v["source_near_zero"].sum()) for name,v in matching.items()},
        inputs_from_original_positive_negative_contexts=True,p_and_m_held_fixed=True,
        directions_preserved_when_defined=True,all_four_logits_through_own_frozen_native_head=True,
        context_math_float64_head_float32=True,normalization_matches_half_difference_d=True,
        original_B_and_D_historical_VAL_predictions_reproduced=True,
        parameter_BN_state_before_after_equal=True,TEST_opened=False,new_TRAIN_image_forwards=0,
        new_DINO_encoder_forwards=0,new_optimizer_updates=0,post_training_sensitivity_not_independent_causal_effect=True,
        not_a_training_time_norm_control=True,seconds=time.perf_counter()-started,access_violations=guard.events))
    json_new(output/"PREDICTIONS_COMPLETE.json",dict(status="COMPLETE",protocol=PROTOCOL,task="val_norm_match",
        images=1198,models=conditions,class_names=names,checkpoints=identities,TEST_opened=False,
        artifact_sha256=artifact_hashes(output)))
    print("VAL_NORM_MATCH_PREDICTIONS_COMPLETE",output,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--export-only",action="store_true",help="saved VAL outputs only; no images/models or TEST")
    parser.add_argument("--report-tag",default="report")
    parser.add_argument("--run-tag",help="VAL output directory only; does not change models, data, eps or matching")
    args = parser.parse_args()
    output = setup("val_norm_match",args.run_tag)
    try:
        p = plan()
        if args.export_only or completed(output):
            from .report import export
            export("val_norm_match",args.report_tag,run_tag=args.run_tag)
            return 0
        guard = Guard(p,output,"val_norm_match")
        b,source,c3t_plan = config(p,"val_norm_match")
        execute(output,p,b,source,c3t_plan,guard,args.device)
        from .report import export
        export("val_norm_match",args.report_tag,active_guard=guard,run_tag=args.run_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_"+str(time.time_ns())+".json"),dict(status="STOPPED",
            error=repr(error),traceback=traceback.format_exc(),TEST_opened=False,automatic_retry=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

"""Owner-only final frozen TRAIN geometry and VAL collection. No TEST, retraining or model selection."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,fixed_json,csv_new,npz_new,
    setup,config,init_run,sources,training_sources,Guard,data_bundle,verify_technical,finish_all,
    seed_dir,make_student,assert_frozen,reference_forward)


def ready(output,c,repeat,p):
    verify_technical(output,p)
    require(finish_all(output,c,repeat,p),"all eight fixed epoch20 endpoints required before final collection")
    return read_json(output/"ALL_TRAINING_COMPLETE.json")


def allow_final_models(guard,repeat,p):
    for pair in p["original_models"].values():
        for record in pair.values():
            path = ROOT/record["path"]
            guard.allowed.add(path.resolve())
            guard.allowed.add((path.parent/"training_audit.json").resolve())
    guard.allowed.add((ROOT/"c3t/runs/seed0/RUN.json").resolve())
    guard.allowed.add((ROOT/repeat["output"]/"RUN.json").resolve())


def load_model(seed,name,output,c,source,repeat,p,gate,device):
    import torch
    from concept_consistent_reweight.audit import state_sha,verify_state
    if name in ("B_free","D_free"):
        from c3t_finetune_seeds.evaluate import load_final as old_load
        old_gate = read_json(ROOT/repeat["output"]/"ALL_TRAINING_COMPLETE.json")
        model,packed,info = old_load(seed,name[0],ROOT/repeat["output"],c,source,repeat,old_gate,device)
        expected = p["original_models"][str(seed)][name[0]]
        require(info["checkpoint_sha256"]==expected["sha256"] and sha(ROOT/expected["path"])==expected["sha256"],
            "original frozen endpoint changed")
    else:
        require(name in p["arms"],"unexpected model")
        model,initial = make_student(c,source,"B",device,p)
        directory = seed_dir(output,seed)/name
        expected = gate["endpoints"][str(seed)][name]
        path = directory/"model_epoch20.pt"
        require(sha(path)==expected["checkpoint_sha256"]
            and sha(directory/"training_audit.json")==expected["training_audit_sha256"],"fixed endpoint identity changed")
        audit = read_json(directory/"training_audit.json")
        packed = torch.load(path,map_location="cpu",weights_only=True)
        require(packed["protocol"]==PROTOCOL and packed["stagea_seed"]==0 and packed["finetune_seed"]==seed
            and packed["arm"]==name and packed["epoch"]==20 and packed["global_step"]==1500
            and packed["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
            and packed["radius_C0_checkpoint_sha256"]==source["checkpoint_sha256"]
            and packed["radius_policy"]==p["projection"] and packed["auxiliary_loss"]==p[name]
            and packed["technical_gate_sha256"]==sha(output/"TECHNICAL_CHECK_COMPLETE.json")
            and packed["training_source_sha256"]==read_json(output/"RUN.json")["training_source_sha256"]
            and packed["adapter_config"]==c["adapter"] and packed["fusion_interface"]==c["fusion_interface"]
            and packed["cache_sha256"]==audit["cache_sha256"]
            and packed["schedule_sha256"]==audit["schedule_sha256"]
            and packed["attributes_sha256"]==gate["attributes_sha256"]
            and len(packed["state_dict"])==450 and len(packed["adapter_state_dict"])==4,
            "wrong fixed architecture/seed/budget/projection/source")
        model.core.load_state_dict(packed["state_dict"],strict=True)
        model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
        verify_state(model.core,packed["state_dict"])
        verify_state(model.adapter,packed["adapter_state_dict"])
        verify_state(model.core,initial,frozen_only=True)
        model.eval().requires_grad_(False)
        assert_frozen(model,inference=True)
        info = dict(checkpoint_sha256=sha(path),path=path.relative_to(ROOT).as_posix(),
            full_state_sha256=state_sha(model.state_dict()),strict_loaded=True,trainable_parameters=0)
    return model,packed,{**info,"stagea_seed":0,"finetune_seed":seed,"model":name,
        "retrained_here":False,"original_endpoint_read_only":name.endswith("_free")}


def references(teacher,rows,c,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.audit import state_sha
    before = state_sha(teacher.state_dict())
    arrays = dict(radius=[],logits=[])
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    for step,(indices,images) in enumerate(loader):
        np.testing.assert_array_equal(indices.numpy(),np.arange(step*64,step*64+len(indices)))
        require(all(sha(rows[i]["path"])==rows[i]["image_sha256"] for i in indices.tolist()),"reference image bytes changed")
        result = reference_forward(teacher,images.to(device))
        for key in arrays:
            arrays[key].append(result[key].cpu().numpy())
    require(state_sha(teacher.state_dict())==before and all(not v.requires_grad and v.grad is None for v in teacher.parameters()),
        "frozen C0 reference changed")
    return {key:np.concatenate(values) for key,values in arrays.items()}


def infer(model,name,rows,c,features,R,device,coordinate=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.audit import state_sha
    before = state_sha(model.state_dict())
    arrays = {key:[] for key in ("p","logits","raw_rho","rho","midpoint_norm","positive_norm","negative_norm",
        "z_norm","fixed_C0_cosine","fixed_C0_cosine_defined","current_head_difference_norm")}
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            require(all(sha(rows[i]["path"])==rows[i]["image_sha256"] for i in ix),"image changed during final collection")
            images,cls = images.to(device),torch.from_numpy(features[ix]).to(device)
            values = model(images,cls,torch.from_numpy(R[ix]).to(device)) if name.endswith("_fixed") else model(images,cls)
            require(values["z"].shape[1:]==(112,32) and values["p"].shape[1:]==(112,)
                and values["logits"].shape[1:]==(200,),"native bottleneck changed")
            rebuilt = model.core.c2y_model(values["z"].flatten(1))
            torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)
            positive,negative = values["positive"].double(),values["negative"].double()
            d,midpoint = (positive-negative)/2,(positive+negative)/2
            rawp = values.get("raw_positive",values["positive"]).double()
            rawn = values.get("raw_negative",values["negative"]).double()
            rho,raw = d.norm(dim=-1),((rawp-rawn)/2).norm(dim=-1)
            for key,value in (("p",values["p"]),("logits",values["logits"]),("raw_rho",raw),("rho",rho),
                ("midpoint_norm",midpoint.norm(dim=-1)),("positive_norm",positive.norm(dim=-1)),
                ("negative_norm",negative.norm(dim=-1)),("z_norm",values["z"].double().norm(dim=-1))):
                require(torch.isfinite(value).all() and not value.requires_grad,"invalid frozen output")
                arrays[key].append(value.cpu().numpy())
            if coordinate is not None:
                v = torch.from_numpy(coordinate["v"][ix]).to(device)
                t = torch.from_numpy(coordinate["t"][ix]).to(device)
                mask = torch.from_numpy(coordinate["mask"][ix]).to(device)
                denominator = v.norm(dim=-1)*rho
                defined = mask&(denominator>0)
                cosine = torch.zeros_like(denominator)
                cosine[defined] = t[defined]*(v*d).sum(-1)[defined]/denominator[defined]
                arrays["fixed_C0_cosine"].append(cosine.cpu().numpy())
                arrays["fixed_C0_cosine_defined"].append(defined.cpu().numpy())
                weight = model.core.c2y_model[0].weight.double().reshape(200,112,32)
                y = torch.from_numpy(coordinate["labels"][ix]).to(device)
                r = torch.from_numpy(coordinate["rival"][ix]).to(device)
                arrays["current_head_difference_norm"].append((weight[y]-weight[r]).norm(dim=-1).cpu().numpy())
            else:
                arrays["fixed_C0_cosine"].append(np.zeros((len(ix),112),np.float64))
                arrays["fixed_C0_cosine_defined"].append(np.zeros((len(ix),112),bool))
                arrays["current_head_difference_norm"].append(np.zeros((len(ix),112),np.float64))
    require(state_sha(model.state_dict())==before and all(not v.requires_grad and v.grad is None for v in model.parameters()),
        "inference changed model/BN")
    result = {key:np.concatenate(values) for key,values in arrays.items()}
    if name.endswith("_fixed"):
        active = R>0
        require((result["rho"][~active]==0).all()
            and (np.abs(result["rho"][active]-R[active])<=1e-5*R[active]).all(),"fixed native Context radius violated")
    return result,dict(student_state_unchanged=True,native3584_only=True,GT_in_model_inputs=False,
        fixed_C0_R_used=name.endswith("_fixed"),
        head_weight_norm=float(model.core.c2y_model[0].weight.double().norm()),
        images=len(rows))


def execute(output,c,source,repeat,p,stage,device_name):
    import numpy as np
    import torch
    from .method import runtime,environment
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    guard = Guard(c,source,output,repeat,p)
    rows_train,y_train,L,targets,names,attribute,meta,cache,cache_audit,inputs = data_bundle(output,c,source,repeat,p,guard)
    gate = ready(output,c,repeat,p)
    marker = output/("TRAIN_DIAGNOSTIC_COMPLETE.json" if stage=="train" else "VAL_COMPLETE.json")
    if marker.exists():
        record = read_json(marker)
        report = output/record["directory"]
        require(all(sha(report/name)==digest for name,digest in record["artifact_sha256"].items()),"completed collection changed")
        print("REUSE_COMPLETE_COLLECTION",stage,"additional_model_forwards=0",report,flush=True)
        return
    if stage=="val":
        train_done = read_json(output/"TRAIN_DIAGNOSTIC_COMPLETE.json")
        require(train_done["status"]=="COMPLETE" and train_done["protocol"]==PROTOCOL,
            "complete fixed TRAIN-L geometry collection before VAL")
        report_train = output/train_done["directory"]
        require(all(sha(report_train/name)==digest for name,digest in train_done["artifact_sha256"].items()),"TRAIN diagnostic changed")
    directory = output/("train_diagnostic" if stage=="train" else "evaluation")
    require(not directory.exists(),"partial collection preserved; inspect failure, never select another model/epoch")
    directory.mkdir()
    allow_final_models(guard,repeat,p)
    device = runtime(device_name)
    require(environment(device)==read_json(output/"student_environment.json")==cache_audit["environment"],"same backend required")
    if stage=="train":
        chosen = np.flatnonzero(L)
        require(len(chosen)==600,"only legal TRAIN-L600 for common-coordinate diagnostics")
        rows = [rows_train[i] for i in chosen]
        labels,truth,features = y_train[chosen],targets[chosen],cache["primary"][chosen]
        overlap = dict(scope="TRAIN_L600_FROZEN_FINAL_GEOMETRY_NOT_GENERALIZATION",
            TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False)
    else:
        guard.phase = "EVALUATION_ONLY"
        rows,truth,overlap = load_val_for_evaluation(c,source,rows_train,names,guard)
        labels = np.asarray([r["label"] for r in rows],np.int64)
        path = ROOT/repeat["original_B_run"]/"evaluation/VAL_DINO_features.npz"
        require(sha(path)==repeat["seed0_reference_B"]["VAL_cache_sha256"],"original VAL CLS cache changed")
        with np.load(path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
            np.testing.assert_array_equal(data["labels"],labels)
            np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in rows])
            features = data["features"]
        require(features.shape==(1198,768) and features.dtype==np.float32 and np.isfinite(features).all(),"bad VAL features")
        origin = ROOT/p["original_VAL_reference"]["run"]/p["original_VAL_reference"]["report"]
        for name,digest in p["original_VAL_reference"]["artifact_sha256"].items():
            require(sha(origin/name)==digest,"original frozen VAL reference changed")
    ids = np.asarray([r["image_id"] for r in rows])
    teacher,_ = restore_clean(c,source,0,device)
    reference = references(teacher,rows,c,device)
    R = reference["radius"]
    coordinate = None
    if stage=="train":
        competition = reference["logits"].copy()
        competition[np.arange(len(rows)),labels] = -np.inf
        rival = competition.argmax(1)
        weight = teacher.c2y_model[0].weight.detach().cpu().numpy().astype(np.float64).reshape(200,112,32)
        v = weight[labels]-weight[rival]
        sy,sr = attribute["states"][labels],attribute["states"][rival]
        mask = attribute["reliable"][labels]&attribute["reliable"][rival]&(sy!=sr)
        mask &= np.isfinite(truth)&np.isin(truth,[0,1])&(truth==sy)&(R>0)&(np.linalg.norm(v,axis=-1)>0)
        coordinate = dict(v=v,t=(sy-sr).astype(np.float64),mask=mask,rival=rival,labels=labels)
    predictions,identities,audits = {},{},{}
    replay = []
    for seed in p["finetune_seeds"]:
        for name in p["evaluation"]["four_groups"]:
            key = "seed"+str(seed)+"_"+name
            model,packed,identities[key] = load_model(seed,name,output,c,source,repeat,p,gate,device)
            predictions[key],audits[key] = infer(model,name,rows,c,features,R,device,coordinate)
            if stage=="val" and name.endswith("_free"):
                path = ROOT/p["original_VAL_reference"]["run"]/p["original_VAL_reference"]["report"]/"VAL_predictions.npz"
                with np.load(path,allow_pickle=False) as old:
                    np.testing.assert_array_equal(old["image_ids"],ids)
                    np.testing.assert_array_equal(old["labels"],labels)
                    for field in ("p","logits"):
                        expected = old["seed"+str(seed)+"_"+name[0]+"_"+field]
                        actual = predictions[key][field]
                        np.testing.assert_allclose(actual,expected,
                            atol=c["replay_p_atol"] if field=="p" else c["replay_logits_atol"],
                            rtol=0 if field=="p" else c["replay_logits_rtol"])
                        np.testing.assert_array_equal(actual>=.5,expected>=.5) if field=="p" else np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
                replay.append(dict(seed=seed,model=name,status="PASS_ORIGINAL_FROZEN_VAL_REPLAY"))
            del model,packed
            torch.cuda.empty_cache()
            print("FIXED_COLLECTION_COMPLETE",stage,seed,name,flush=True)
    if stage=="train":
        npz_new(directory/"C0_fixed_coordinate.npz",image_ids=ids,rival=coordinate["rival"],mask=coordinate["mask"],t=coordinate["t"])
    csv_new(directory/"image_manifest.csv",(dict(index=i,image_id=r["image_id"],class_id=int(labels[i]),
        physical_key=r["physical_key"],image_sha256=r["image_sha256"]) for i,r in enumerate(rows)))
    npz_new(directory/"predictions_and_geometry.npz",image_ids=ids,labels=labels,concept_truth=truth,C0_radius=R,
        **{key+"_"+field:value for key,arrays in predictions.items() for field,value in arrays.items()})
    json_new(directory/"checkpoint_identities.json",identities)
    json_new(directory/"inference_audit.json",audits)
    json_new(directory/"split_and_permission_audit.json",overlap)
    json_new(directory/"historical_replay.json",dict(replays=replay,original_B_D_retrained=False))
    require(training_sources(sources(p))==read_json(output/"RUN.json")["training_source_sha256"],"core source changed")
    guard.clean()
    json_new(directory/"audit.json",dict(status="COMPLETE",protocol=PROTOCOL,stage=stage,models=16,
        source_sha256=sources(p),checkpoints=identities,TEST_opened=False,all_eight_epoch20_before_collection=True,
        student_parameters_frozen=True,new_optimizer_updates=0,new_DINO_forwards=0,C0_reference_image_forwards=len(rows),
        no_performance_based_selection=True,access_violations=guard.events))
    artifacts = {path.name:sha(path) for path in directory.iterdir() if path.is_file()}
    json_new(marker,dict(status="COMPLETE",protocol=PROTOCOL,stage=stage,directory=directory.name,
        artifact_sha256=artifacts,TEST_opened=False))
    print("RESULT_COLLECTION_DIRECTORY",directory,"TEST unopened",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("train","val"),required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,repeat,p = config()
        init_run(output,c,p)
        execute(output,c,source,repeat,p,args.stage,args.device)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_collect_"+str(time.time_ns())+".json"),dict(status="STOPPED",
            error=repr(error),traceback=traceback.format_exc(),no_epsilon_or_model_repair=True,TEST_opened=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

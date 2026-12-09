"""Owner-only final frozen TRAIN diagnostics and VAL collection; never TEST or model selection."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback
from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,fixed_json,csv_new,npz_new,
    setup,config,init_run,sources,training_sources,Guard,data_bundle,runtime,environment,
    verify_technical,finish_all,seed_dir,make_student,assert_frozen,evidence,diagnostics)


def ready(output,c,repeat,p):
    verify_technical(output,p)
    require(finish_all(output,c,repeat,p),"all eight epoch20 endpoints required before any final collection")
    return read_json(output/"ALL_TRAINING_COMPLETE.json")


def allow_original_D(guard,repeat,p):
    for record in p["original_D"].values():
        path = ROOT/record["path"]
        guard.allowed.add(path.resolve())
        guard.allowed.add((path.parent/"training_audit.json").resolve())
    for name in (repeat["historical_C3T_run"],repeat["output"]):
        guard.allowed.add((ROOT/name/"RUN.json").resolve())


def load_model(seed,arm,output,c,source,repeat,p,gate,device):
    import torch
    from concept_consistent_reweight.audit import state_sha,verify_state
    if arm=="D":
        from c3t_finetune_seeds.evaluate import load_final as old_load
        old_gate = read_json(ROOT/repeat["output"]/"ALL_TRAINING_COMPLETE.json")
        model,packed,info = old_load(seed,"D",ROOT/repeat["output"],c,source,repeat,old_gate,device)
        old = p["original_D"][str(seed)]
        path = ROOT/old["path"]
        require(info["checkpoint_sha256"]==old["sha256"]==sha(path)
            and sha(path.parent/"training_audit.json")==old["training_audit_sha256"],"original D endpoint changed")
    else:
        require(arm in p["arms"],"unexpected arm")
        directory = seed_dir(output,seed)/arm
        endpoint = gate["endpoints"][str(seed)][arm]
        path = directory/"model_epoch20.pt"
        require(sha(path)==endpoint["checkpoint_sha256"]
            and sha(directory/"training_audit.json")==endpoint["training_audit_sha256"],"new endpoint changed")
        audit = read_json(directory/"training_audit.json")
        model,initial = make_student(c,source,"B",device)
        packed = torch.load(path,map_location="cpu",weights_only=True)
        require(packed["protocol"]==PROTOCOL and packed["stagea_seed"]==0 and packed["finetune_seed"]==seed
            and packed["arm"]==arm and packed["epoch"]==20 and packed["global_step"]==1500
            and packed["top_k"]==3 and packed["extra_weight"]==.1 and packed["auxiliary_loss"]==p[arm]
            and packed["attributes_sha256"]==gate["attributes_sha256"]
            and packed["adapter_config"]==c["adapter"] and packed["fusion_interface"]==c["fusion_interface"]
            and packed["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
            and packed["cache_sha256"]==audit["cache_sha256"] and packed["schedule_sha256"]==audit["schedule_sha256"]
            and packed["technical_gate_sha256"]==sha(output/"TECHNICAL_CHECK_COMPLETE.json")
            and packed["training_source_sha256"]==read_json(output/"RUN.json")["training_source_sha256"]
            and len(packed["state_dict"])==450 and len(packed["adapter_state_dict"])==4,
            "wrong architecture/seed/budget/evidence/source")
        model.core.load_state_dict(packed["state_dict"],strict=True)
        model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
        verify_state(model.core,packed["state_dict"])
        verify_state(model.adapter,packed["adapter_state_dict"])
        verify_state(model.core,initial,frozen_only=True)
        model.eval().requires_grad_(False)
        assert_frozen(model,inference=True)
        info = dict(path=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),
            training_audit_sha256=sha(directory/"training_audit.json"),strict_loaded=True,
            full_state_sha256=state_sha(model.state_dict()),epoch=20,optimizer_updates=1500)
    return model,packed,{**info,"stagea_seed":0,"finetune_seed":seed,"arm":arm,
        "retrained_here":False,"original_D_read_only":arm=="D","all_parameters_frozen_for_collection":True}


def common_coordinate(teacher,rows,labels,truth,attribute,c,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.native import native_forward
    from concept_consistent_reweight.audit import state_sha
    before = state_sha(teacher.state_dict())
    logits = []
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            np.testing.assert_array_equal(indices.numpy(),np.arange(step*64,step*64+len(indices)))
            logits.append(native_forward(teacher,images.to(device))[2].cpu().numpy())
    require(state_sha(teacher.state_dict())==before,"frozen C0 coordinate model changed")
    logits = np.concatenate(logits)
    scores = logits.copy()
    scores[np.arange(len(rows)),labels] = -np.inf
    rival = scores.argmax(1)
    weight = teacher.c2y_model[0].weight.detach().cpu().numpy().astype(np.float64).reshape(200,112,32)
    v = weight[labels]-weight[rival]
    sy,sr = attribute["states"][labels],attribute["states"][rival]
    mask = attribute["reliable"][labels]&attribute["reliable"][rival]&(sy!=sr)
    mask &= np.isfinite(truth)&np.isin(truth,[0,1])&(truth==sy)&(np.linalg.norm(v,axis=-1)>0)
    return dict(v=v,t=(sy-sr).astype(np.float64),mask=mask,rival=rival,labels=labels)


def infer(model,rows,c,features,device,labels,truth=None,attribute=None,coordinate=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.audit import state_sha
    before = state_sha(model.state_dict())
    arrays = {key:[] for key in ("p","logits","half_difference_norm","midpoint_norm","positive_norm","negative_norm",
        "fixed_C0_signed_cosine","fixed_C0_cosine_defined","current_head_difference_norm","native_margin_vs_C0_rival")}
    if attribute is not None:
        arrays.update({key:[] for key in ("Top3_rivals","Top3_mask","Top3_h","Top3_first_legal_rank")})
        attr_gpu = {key:torch.from_numpy(value).to(device) for key,value in attribute.items()}
    batches = []
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            require(all(sha(rows[int(i)]["path"])==rows[int(i)]["image_sha256"] for i in ix),"final image bytes changed")
            images,cls = images.to(device),torch.from_numpy(features[ix]).to(device)
            values = model(images,cls)
            require(values["p"].shape==(len(ix),112) and values["z"].shape==(len(ix),112,32)
                and values["logits"].shape==(len(ix),200),"native shape changed")
            torch.testing.assert_close(model.core.c2y_model(values["z"].flatten(1)),values["logits"],atol=0,rtol=0)
            ep,en = values["positive"].double(),values["negative"].double()
            d,midpoint = (ep-en)/2,(ep+en)/2
            for key,value in (("p",values["p"]),("logits",values["logits"]),("half_difference_norm",d.norm(dim=-1)),
                ("midpoint_norm",midpoint.norm(dim=-1)),("positive_norm",ep.norm(dim=-1)),("negative_norm",en.norm(dim=-1))):
                require(not value.requires_grad and torch.isfinite(value).all(),"invalid frozen native output")
                arrays[key].append(value.cpu().numpy())
            if coordinate is not None:
                v = torch.from_numpy(coordinate["v"][ix]).to(device)
                t = torch.from_numpy(coordinate["t"][ix]).to(device)
                mask = torch.from_numpy(coordinate["mask"][ix]).to(device)
                denom = v.norm(dim=-1)*d.norm(dim=-1)
                defined = mask&(denom>0)
                cosine = torch.zeros_like(denom)
                cosine[defined] = (t*(v*d).sum(-1))[defined]/denom[defined]
                arrays["fixed_C0_signed_cosine"].append(cosine.cpu().numpy())
                arrays["fixed_C0_cosine_defined"].append(defined.cpu().numpy())
                weight = model.core.c2y_model[0].weight.double().reshape(200,112,32)
                y = torch.from_numpy(labels[ix]).to(device)
                r = torch.from_numpy(coordinate["rival"][ix]).to(device)
                arrays["current_head_difference_norm"].append((weight[y]-weight[r]).norm(dim=-1).cpu().numpy())
                index = torch.arange(len(ix),device=device)
                arrays["native_margin_vs_C0_rival"].append((values["logits"][index,y]-values["logits"][index,r]).cpu().numpy())
            else:
                for key in ("fixed_C0_signed_cosine","current_head_difference_norm"):
                    arrays[key].append(np.zeros((len(ix),112),np.float64))
                arrays["fixed_C0_cosine_defined"].append(np.zeros((len(ix),112),bool))
                arrays["native_margin_vs_C0_rival"].append(np.zeros(len(ix),np.float64))
            if attribute is not None:
                y = torch.from_numpy(labels[ix]).to(device)
                target = torch.from_numpy(truth[ix]).to(device)
                legal = torch.ones(len(ix),device=device,dtype=torch.bool)
                bundle = evidence(model,values,y,target,legal,attr_gpu)
                batches.append(dict(batch=step+1,images=len(ix),**diagnostics(values,bundle,len(ix))))
                for key,value in (("Top3_rivals",bundle["rivals"]),("Top3_mask",bundle["mask"]),
                    ("Top3_h",bundle["h"]),("Top3_first_legal_rank",bundle["first"])):
                    arrays[key].append(value.cpu().numpy())
    require(state_sha(model.state_dict())==before and all(not p.requires_grad and p.grad is None for p in model.parameters()),
        "frozen parameters/BN changed")
    return {key:np.concatenate(value) for key,value in arrays.items()},dict(
        student_unchanged=True,GT_in_model_inputs=False,native3584_only=True,
        final_TRAIN_batches=batches,head_weight_norm=float(model.core.c2y_model[0].weight.double().norm()))


def execute(output,c,source,repeat,p,stage,device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    gate = ready(output,c,repeat,p)
    guard = Guard(c,source,output,repeat,p)
    rows_train,y_train,L,targets,names,attribute,meta,cache,cache_audit,inputs = data_bundle(output,c,source,repeat,p,guard)
    marker = output/("TRAIN_DIAGNOSTIC_COMPLETE.json" if stage=="train" else "VAL_COMPLETE.json")
    if marker.exists():
        record = read_json(marker)
        directory = output/record["directory"]
        require(all(sha(directory/name)==digest for name,digest in record["artifact_sha256"].items()),"completed collection changed")
        print("REUSE_COMPLETE_COLLECTION",stage,"additional_model_forwards=0",directory,flush=True)
        return
    if stage=="val":
        previous = read_json(output/"TRAIN_DIAGNOSTIC_COMPLETE.json")
        require(previous["status"]=="COMPLETE" and previous["protocol"]==PROTOCOL
            and all(sha(output/previous["directory"]/name)==digest for name,digest in previous["artifact_sha256"].items()),
            "complete the frozen TRAIN diagnostic first")
    directory = output/("train_diagnostic" if stage=="train" else "evaluation")
    require(not directory.exists(),"partial collection preserved; inspect failure, no implicit retry/model selection")
    directory.mkdir()
    allow_original_D(guard,repeat,p)
    device = runtime(device_name)
    require(environment(device)==read_json(output/"student_environment.json")==cache_audit["environment"],"backend changed")
    coordinate = None
    if stage=="train":
        selected = np.flatnonzero(L)
        require(len(selected)==600,"only certified TRAIN-L600 for final mechanism diagnostics")
        rows = [rows_train[i] for i in selected]
        labels,truth,features = y_train[selected],targets[selected],cache["primary"][selected]
        overlap = dict(scope="TRAIN_L600_FINAL_FROZEN_DIAGNOSTICS_NOT_GENERALIZATION",
            VAL_opened=False,TEST_opened=False,TRAIN_U_concept_GT_used=0)
        teacher,_ = restore_clean(c,source,0,device)
        coordinate = common_coordinate(teacher,rows,labels,truth,attribute,c,device)
        del teacher
    else:
        guard.phase = "EVALUATION_ONLY"
        rows,truth,overlap = load_val_for_evaluation(c,source,rows_train,names,guard)
        labels = np.asarray([row["label"] for row in rows],np.int64)
        path = ROOT/repeat["original_B_run"]/"evaluation/VAL_DINO_features.npz"
        require(sha(path)==repeat["seed0_reference_B"]["VAL_cache_sha256"],"original VAL CLS cache changed")
        with np.load(path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
            np.testing.assert_array_equal(data["labels"],labels)
            np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in rows])
            features = data["features"]
        require(features.shape==(1198,768) and features.dtype==np.float32 and np.isfinite(features).all(),"invalid VAL CLS")
        origin = ROOT/p["original_VAL_reference"]["run"]/p["original_VAL_reference"]["report"]
        for name,digest in p["original_VAL_reference"]["artifact_sha256"].items():
            require(sha(origin/name)==digest,"frozen original VAL reference changed")
    ids = np.asarray([r["image_id"] for r in rows])
    predictions,identities,audits,replay = {},{},{},[]
    for seed in p["finetune_seeds"]:
        for arm in p["evaluation"]["groups"]:
            key = "seed"+str(seed)+"_"+arm
            model,packed,identities[key] = load_model(seed,arm,output,c,source,repeat,p,gate,device)
            predictions[key],audits[key] = infer(model,rows,c,features,device,labels,
                truth if stage=="train" else None,attribute if stage=="train" else None,coordinate)
            if stage=="val" and arm=="D":
                path = ROOT/p["original_VAL_reference"]["run"]/p["original_VAL_reference"]["report"]/"VAL_predictions.npz"
                with np.load(path,allow_pickle=False) as old:
                    np.testing.assert_array_equal(old["image_ids"],ids)
                    np.testing.assert_array_equal(old["labels"],labels)
                    for field in ("p","logits"):
                        expected = old["seed"+str(seed)+"_D_"+field]
                        actual = predictions[key][field]
                        np.testing.assert_allclose(actual,expected,atol=c["replay_p_atol"] if field=="p" else c["replay_logits_atol"],
                            rtol=0 if field=="p" else c["replay_logits_rtol"])
                        if field=="p":
                            np.testing.assert_array_equal(actual>=.5,expected>=.5)
                        else:
                            np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
                replay.append(dict(seed=seed,arm="D",status="PASS_FROZEN_ORIGINAL_VAL_REPLAY"))
            del model,packed
            torch.cuda.empty_cache()
            print("FINAL_COLLECTION_COMPLETE",stage,seed,arm,flush=True)
    if coordinate is not None:
        npz_new(directory/"C0_fixed_coordinate.npz",image_ids=ids,labels=labels,
            rival=coordinate["rival"],mask=coordinate["mask"],t=coordinate["t"])
    csv_new(directory/"image_manifest.csv",(dict(index=i,image_id=row["image_id"],class_id=int(labels[i]),
        physical_key=row["physical_key"],image_sha256=row["image_sha256"]) for i,row in enumerate(rows)))
    npz_new(directory/"predictions_and_geometry.npz",image_ids=ids,labels=labels,concept_truth=truth,
        **{key+"_"+field:value for key,arrays in predictions.items() for field,value in arrays.items()})
    json_new(directory/"checkpoint_identities.json",identities)
    json_new(directory/"inference_and_geometry_audit.json",audits)
    json_new(directory/"split_and_permission_audit.json",overlap)
    json_new(directory/"historical_D_replay.json",dict(replays=replay,original_D_retrained=False))
    require(training_sources(sources(p))==read_json(output/"RUN.json")["training_source_sha256"],"critical source changed")
    guard.clean()
    json_new(directory/"audit.json",dict(status="COMPLETE",protocol=PROTOCOL,stage=stage,models=12,
        checkpoints=identities,source_sha256=sources(p),TEST_opened=False,all_eight_epoch20_before_collection=True,
        optimizer_updates=0,new_DINO_forwards=0,C0_coordinate_image_forwards=600 if stage=="train" else 0,
        GT_used_only_for_TRAIN_diagnostics_or_final_VAL_metrics=True,access_violations=guard.events))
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
            error=repr(error),traceback=traceback.format_exc(),TEST_opened=False,
            may_have_opened_VAL=args.stage=="val",no_model_or_epoch_selection=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

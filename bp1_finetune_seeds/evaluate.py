"""Owner-only fixed epoch20 VAL1198 evaluation after all six new B/P1 endpoints. TEST forbidden."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .method import (ROOT,B_RUN,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,
    setup,config,init_run,Guard,load_train,load_caches,runtime,environment,sources,
    make_student,assert_frozen,seed_dir,finish_all)


def load_endpoint(output,seed,arm,c,source,gate,device):
    import torch
    from concept_consistent_reweight.audit import state_sha,verify_state
    model,original = make_student(c,source,arm,device)
    directory = seed_dir(output,seed)/arm
    path = directory/"model_epoch20.pt"
    expected = gate["endpoints"][str(seed)][arm]
    require(sha(path)==expected["checkpoint_sha256"]
        and sha(directory/"training_audit.json")==expected["training_audit_sha256"],"endpoint identity changed")
    packed = torch.load(path,map_location="cpu",weights_only=True)
    audit = read_json(directory/"training_audit.json")
    require(packed["protocol"]==PROTOCOL and packed["stagea_seed"]==0 and packed["finetune_seed"]==seed
        and packed["arm"]==arm and packed["epoch"]==20 and packed["global_step"]==1500
        and packed["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
        and packed["cache_audit"]==audit["cache_audit"] and packed["schedule_sha256"]==audit["schedule_sha256"]
        and packed["training_source_sha256"]==read_json(output/"RUN.json")["training_source_sha256"]
        and packed["original_adapter_config"]==c["adapter"]
        and packed["original_patch_config"]==(c["patch"] if arm=="P1" else None)
        and packed["architecture_protocol"]==("dino-sscbe-cub-seed0-fixed-v1" if arm=="B" else "pce-sscbm-cub-seed0-fixed-v1"),
        "wrong fine-tune seed/StageA/epoch/architecture/config")
    require(len(packed["state_dict"])==450 and len(packed["adapter_state_dict"])==4
        and len(packed["local_state_dict"])==(2 if arm=="P1" else 0) and not packed["query_state_dict"],
        "unexpected original adapter state layout")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    if arm=="P1":
        model.local.load_state_dict(packed["local_state_dict"],strict=True)
        model.queries.load_state_dict(packed["query_state_dict"],strict=True)
        verify_state(model.local,packed["local_state_dict"])
    verify_state(model.core,original,frozen_only=True)
    require(state_sha(model.state_dict())==packed["final_model_state_sha256"]==audit["final_model_state_sha256"],
        "final full model not exactly restored")
    model.eval().requires_grad_(False)
    assert_frozen(model,arm,inference=True)
    return model,dict(stagea_seed=0,finetune_seed=seed,arm=arm,epoch=20,optimizer_updates=1500,
        checkpoint_sha256=sha(path),full_state_sha256=packed["final_model_state_sha256"],strict_loaded=True)


def infer_all(models,rows,c,features,device,output):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import make_views
    from concept_consistent_reweight.audit import state_sha
    from dino_sscbe.method import load_dino
    encoder,meta = load_dino(c,output,device)  # Authenticated original frozen official weights.
    before_dino = state_sha(encoder.state_dict())
    before = {key:state_sha(model.state_dict()) for key,model in models.items()}
    class Images(Dataset):
        def __init__(self):
            self.crop,self.primary,_ = make_views(c)
            self.post = transforms.Compose([
                transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
                transforms.ToTensor(),transforms.Normalize(c["teacher"]["mean"],c["teacher"]["std"])])
        def __len__(self):
            return len(rows)
        def __getitem__(self,i):
            with Image.open(rows[i]["path"]) as source:
                rgb = self.crop(source.convert("RGB"))
            return i,self.primary(rgb.copy()),self.post(rgb)
    loader = DataLoader(Images(),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))
    collected = {key:dict(p=[],logits=[]) for key in models}
    cls_error = 0.
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images,dino_images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            actual = encoder.forward_features(dino_images.to(device))
            require("x_norm_clstoken" in actual and "x_norm_patchtokens" in actual,"real official Patch Tokens absent")
            cls,tokens = actual["x_norm_clstoken"],actual["x_norm_patchtokens"]
            require(cls.shape==(len(ix),768) and tokens.shape==(len(ix),256,768)
                and tokens.dtype==torch.float32 and not tokens.requires_grad
                and torch.isfinite(tokens).all() and torch.isfinite(cls).all(),"invalid frozen official patch outputs")
            require(not torch.any((tokens==cls[:,None,:]).all(-1).all(-1)),"broadcast CLS is not Patch evidence")
            reference = torch.from_numpy(features[ix]).to(device)
            torch.testing.assert_close(cls,reference,atol=3e-5,rtol=1e-5)
            cls_error = max(cls_error,float((cls-reference).abs().max()))
            images = images.to(device)
            for (seed,arm),model in models.items():
                values = model(images,reference,tokens) if arm=="P1" else model(images,reference)
                require(values["p"].shape==(len(ix),112) and values["z"].shape==(len(ix),112,32)
                    and values["logits"].shape==(len(ix),200),"native architecture changed")
                torch.testing.assert_close(model.core.c2y_model(values["z"].flatten(1)),values["logits"],atol=0,rtol=0)
                if arm=="P1":
                    require(values["slots_recomputed"]==112 and values["residual"].shape[1:]==(1,512),
                        "P1 is not the unchanged shared mean-patch early512 path")
                for key in ("p","logits"):
                    require(torch.isfinite(values[key]).all(),"nonfinite VAL outputs")
                    collected[(seed,arm)][key].append(values[key].cpu().numpy())
            print("FIXED_ALL_SIX_VAL",min((step+1)*64,len(rows)),"/",len(rows),flush=True)
    for key,model in models.items():
        require(state_sha(model.state_dict())==before[key] and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "final inference changed weights/BN")
    require(state_sha(encoder.state_dict())==before_dino==c["dino"]["encoder_state_sha256"]
        and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),"DINO changed during final VAL")
    torch.cuda.synchronize(device)
    return {key:{k:np.concatenate(v) for k,v in arrays.items()} for key,arrays in collected.items()},dict(
        status="PASS",images=1198,students=6,extra_DINO_VAL_image_forwards=1198,
        same_actual_PATCH_tensor_shared_across_all_three_P1_models=True,VAL_patch_tokens_persisted=False,
        actual_CLS_replay_max_error=cls_error,all_logits_rebuilt_from_native3584=True,original_StageA_seed=0,
        finetune_seeds=[1,2,3],weights_BN_and_DINO_unchanged=True,TEST_opened=False,
        seconds=time.perf_counter()-started,peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))


def execute(output,plan,c,source,device_name,report_tag):
    import numpy as np
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    from pce_sscbm.evaluate import val_features
    guard = Guard(c,source,output,plan)
    rows_train,labels_train,_,_,names = load_train(c,source,guard,output)
    _,cache_audit = load_caches(output,plan,c,rows_train,labels_train)
    require(finish_all(output,plan,c,cache_audit),"complete ALL six fixed epoch20 endpoints before VAL")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    marker = output/"FINAL_VAL_COMPLETE.json"
    if marker.exists():
        saved = read_json(marker)
        report = output/saved["report_directory"]
        require(sha(report/"metrics.csv")==saved["metrics_sha256"] and sha(report/"paired_deltas.csv")==saved["paired_deltas_sha256"],
            "completed VAL report changed")
        print("REUSE_COMPLETE_VAL additional_VAL_forwards=0 TEST unopened",report,flush=True)
        return
    require(report_tag and len(report_tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in report_tag),
        "simple output-only report tag")
    report = output/report_tag
    require(not report.exists(),"partial report preserved; use another output-only report-tag")
    report.mkdir()
    with (report/"evaluate_source_snapshot.py").open("xb") as stream:
        stream.write((ROOT/"bp1_finetune_seeds/evaluate.py").read_bytes())
    device = runtime(device_name)
    require(environment(device)==read_json(output/"environment.json"),"training/evaluation numerical environment changed")
    guard.phase = "EVALUATION_ONLY"
    rows,truth,overlap = load_val_for_evaluation(c,source,rows_train,names,guard)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    features,feature_audit = val_features(c,rows,labels,output)
    feature_audit.pop("current_run_first_read_after_both_P1_P2_epoch20",None)
    feature_audit["current_run_first_read_after_all_six_B_P1_epoch20"] = True
    models,identities = {},{}
    for seed in (1,2,3):
        for arm in ("B","P1"):
            models[(seed,arm)],identities[str(seed)+"_"+arm] = load_endpoint(output,seed,arm,c,source,gate,device)
    predictions,inference_audit = infer_all(models,rows,c,features,device,output)
    metrics,paired,changes,classes,concepts,sensitivity = [],[],[],[],[],[]
    for seed in (1,2,3):
        values = {arm:predictions[(seed,arm)] for arm in ("B","P1")}
        scores,concept_scores = {},{}
        for arm in ("B","P1"):
            scores[arm],perclass,_ = task_metrics(labels,values[arm]["logits"])
            concept_scores[arm],details = concept_metrics(values[arm]["p"],truth)
            metrics.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,epoch=20,optimizer_updates=1500,
                **{k:v for k,v in scores[arm].items() if k!="worst_class_ids"},
                ClassLevel_native_concept_accuracy=concept_scores[arm]["accuracy"],
                ClassLevel_native_concept_macro_F1=concept_scores[arm]["macro_F1"],
                checkpoint_sha256=identities[str(seed)+"_"+arm]["checkpoint_sha256"]))
            classes.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,class_name=names[r["class_id"]],**r) for r in perclass)
            concepts.extend(dict(stagea_seed=0,finetune_seed=seed,arm=arm,**r) for r in details)
            keep = ids!="3310"
            sub,_,_ = task_metrics(labels[keep],values[arm]["logits"][keep])
            cm,_ = concept_metrics(values[arm]["p"][keep],truth[keep])
            sensitivity.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,excluded_VAL_id="3310",
                **{k:v for k,v in sub.items() if k!="worst_class_ids"},ClassLevel_native_concept_accuracy=cm["accuracy"]))
        delta,details = compare("P1","B",values,labels,rows,scores,concept_scores)
        delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        delta["ClassLevel_native_concept_macro_F1_delta_pp"] = 100*(concept_scores["P1"]["macro_F1"]-concept_scores["B"]["macro_F1"])
        paired.append(dict(stagea_seed=0,finetune_seed=seed,**delta))
        changes.extend(dict(stagea_seed=0,finetune_seed=seed,**r) for r in details)
    csv_new(report/"metrics.csv",metrics)
    csv_new(report/"paired_deltas.csv",paired)
    csv_new(report/"paired_image_changes.csv",changes)
    csv_new(report/"all_200_class_metrics.csv",classes)
    csv_new(report/"all_112_class_level_concept_metrics.csv",concepts)
    csv_new(report/"VAL1197_duplicate_sensitivity.csv",sensitivity)
    npz_new(report/"VAL_predictions.npz",image_ids=ids,labels=labels,
        **{"seed"+str(seed)+"_"+arm+"_"+key:array for (seed,arm),values in predictions.items() for key,array in values.items()})
    json_new(report/"original_overlap_audit.json",overlap)
    json_new(report/"VAL_CLS_cache_identity.json",feature_audit)
    json_new(report/"checkpoint_identities.json",identities)
    json_new(report/"native_inference_audit.json",inference_audit)
    guard.clean()
    json_new(report/"evaluation_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,
        stagea_seed=0,finetune_seeds=[1,2,3],not_independent_StageA_seeds=True,
        all_six_epoch20_before_VAL=True,VAL_images=1198,TEST_opened=False,
        no_best_epoch_or_seed_selection=True,checkpoints=identities,source_sha256=sources(plan),access_violations=guard.events))
    json_new(marker,dict(status="COMPLETE",report_directory=report_tag,
        metrics_sha256=sha(report/"metrics.csv"),paired_deltas_sha256=sha(report/"paired_deltas.csv"),
        predictions_sha256=sha(report/"VAL_predictions.npz"),paired_image_changes_sha256=sha(report/"paired_image_changes.csv"),
        evaluation_audit_sha256=sha(report/"evaluation_audit.json"),inference_audit_sha256=sha(report/"native_inference_audit.json")))
    print("NEW_THREE_FT_SEEDS_VAL_COMPLETE",report,"TEST unopened",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--report-tag",default="evaluation",help="export-output name only; no training/search changes")
    args = parser.parse_args()
    output = setup()
    try:
        plan,b,c,source = config()
        init_run(output,plan,b,c)
        execute(output,plan,c,source,args.device,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_eval_"+str(time.time_ns())+".json"),
            dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),TEST_not_reopened=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

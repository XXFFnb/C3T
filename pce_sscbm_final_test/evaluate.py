"""Owner-run once: fixed F0/B/P1 epoch20 TEST predictions. No optimizer or model selection."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .common import (ROOT,PACKAGE,PROTOCOL,require,sha,read_json,json_new,pretest_json,csv_new,setup,protocol,
    TestGuard,verify_inputs,known_split_identities,snapshot_before_TEST,load_test_once)


def prepare_models(c,b,source,device):
    import torch
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.audit import state_sha,verify_state
    from clean_baseline.sscbm import CleanSSCBM
    from dino_sscbe.evaluate import load_final as load_B
    from pce_sscbm.evaluate import load_final as load_P1
    _,original = restore_clean(b,source,0,device)
    # Only architecture construction starts from C0; ALL final states are strictly restored before any forward.
    f0,_ = restore_clean(b,source,0,device)
    packed = torch.load(ROOT/c["checkpoints"]["F0"]["path"],map_location="cpu",weights_only=True)
    require(packed["protocol"] == c["model_protocols"]["F0"] and packed["arm"] == "F0" and packed["seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == c["C0"]["sha256"] and len(packed["state_dict"]) == 450,
        "not authenticated ordinary F0 final epoch20")
    f0.load_state_dict(packed["state_dict"],strict=True)
    verify_state(f0,packed["state_dict"])
    verify_state(f0,original,frozen_only=True)
    f0.eval().requires_grad_(False)
    assert_frozen_modes(f0,teacher=True)
    models = dict(F0=f0)
    b_config = read_json(ROOT/"dino_sscbe/protocol.json")
    b_gate = read_json(ROOT/c["B_run"]/"ALL_TRAINING_COMPLETE.json")
    p_gate = read_json(ROOT/c["PCE_run"]/"ALL_TRAINING_COMPLETE.json")
    require(b_gate["checkpoint_sha256"]["B"] == c["checkpoints"]["B"]["sha256"]
        and p_gate["checkpoint_sha256"]["P1"] == c["checkpoints"]["P1"]["sha256"],"final gate SHA identity mismatch")
    models["B"],_ = load_B("B",ROOT/c["B_run"],b_config,source,b_gate,original,device)
    models["P1"],_ = load_P1("P1",ROOT/c["PCE_run"],b,source,p_gate,original,device)
    require(state_sha(models["P1"].state_dict()) == c["P1_state_sha256"],"P1 endpoint state changed")
    require(len(models["P1"].queries) == 0 and bool((models["P1"].local.weight != 0).any()),
        "P1 local mean adapter missing/reset; do not substitute P2/CLS")
    reports = {}
    for name,model in models.items():
        core = model if name == "F0" else model.core
        head = core.c2y_model
        require(isinstance(core,CleanSSCBM) and len(head) == 1 and isinstance(head[0],torch.nn.Linear) and head[0].weight.shape == (200,3584)
            and core.pre_concept_model.fc.weight.shape == (1000,512)
            and len(core.concept_context_generators) == 112 and core.emb_size == 32,"wrong native model/head/interface")
        model.eval().requires_grad_(False)
        require(not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
            and all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),
            "model/BN not frozen for final TEST")
        reports[name] = dict(checkpoint=c["checkpoints"][name],strict_loaded=True,
            final_state_sha256=state_sha(model.state_dict()),native_head_shape=[200,3584],
            student_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=0,
            original_FC_shape=[1000,512],BN_eval=True,core_type=type(core).__module__+"."+type(core).__name__)
    return models,reports


def images_loader(rows,b):
    from PIL import Image
    import torch
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import make_views
    class Images(Dataset):
        def __init__(self):
            self.crop,self.primary,_ = make_views(b)
            self.dino = transforms.Compose([
                transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
                transforms.ToTensor(),transforms.Normalize(b["teacher"]["mean"],b["teacher"]["std"])])
        def __len__(self):
            return len(rows)
        def __getitem__(self,i):
            with Image.open(rows[i]["path"]) as stream:
                rgb = self.crop(stream.convert("RGB"))
            return i,self.primary(rgb.copy()),self.dino(rgb)
    return DataLoader(Images(),batch_size=64,shuffle=False,num_workers=0,
        generator=torch.Generator().manual_seed(990003))


def forward_three(models,images,cls,tokens):
    import torch
    from concept_consistent_reweight.native import native_forward
    outputs = {}
    p,z,logits = native_forward(models["F0"],images)
    outputs["F0"] = dict(p=p,z=z,logits=logits)
    outputs["B"] = models["B"](images,cls)
    outputs["P1"] = models["P1"](images,cls,tokens)
    for name,values in outputs.items():
        core = models[name] if name=="F0" else models[name].core
        require(values["p"].shape == (len(images),112) and values["z"].shape == (len(images),112,32)
            and values["logits"].shape == (len(images),200) and not values["logits"].requires_grad,
            "bad native inference outputs")
        require(all(torch.isfinite(values[k]).all() for k in ("p","z","logits")),"nonfinite model output")
        rebuilt = core.c2y_model(values["z"].flatten(1))
        torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)
    require(outputs["P1"]["slots_recomputed"] == 112 and outputs["P1"]["residual"].shape[1:] == (1,512),
        "P1 did not use shared mean-patch512 residual before original FC")
    return outputs


def TRAIN_preflight(models,encoder,train,c,b,device,output):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import check_original_path
    from concept_consistent_reweight.audit import state_sha
    path = ROOT/c["B_run"]/"TRAIN_DINO_views.npz"
    require(sha(path) == b["reference_B"]["TRAIN_cache_sha256"],"certified TRAIN CLS cache changed")
    with np.load(path,allow_pickle=False) as values:
        np.testing.assert_array_equal(values["image_ids"],np.asarray([r["image_id"] for r in train]))
        np.testing.assert_array_equal(values["image_sha256"],np.asarray([r["image_sha256"] for r in train]))
        expected = values["primary"][:64]
    subset = train[:64]
    for row in subset:
        require(sha(row["path"]) == row["image_sha256"],"preflight TRAIN image bytes changed")
    before = {name:state_sha(model.state_dict()) for name,model in models.items()}
    with torch.no_grad():
        indices,images,dino_images = next(iter(images_loader(subset,b)))
        np.testing.assert_array_equal(indices.numpy(),np.arange(64))
        official = encoder.forward_features(dino_images.to(device))
        cls,tokens = official["x_norm_clstoken"],official["x_norm_patchtokens"]
        require(tokens.shape == (64,256,768) and torch.isfinite(tokens).all() and not tokens.requires_grad,
            "official real Patch Tokens not exposed")
        np.testing.assert_allclose(cls.cpu().numpy(),expected,atol=3e-5,rtol=1e-5)
        outputs = forward_three(models,images.to(device),cls,tokens)
        f0 = outputs["F0"]
        original_error = check_original_path(models["F0"],images.to(device),(f0["p"],f0["z"],f0["logits"]),b)
        for name,model in models.items():
            require(state_sha(model.state_dict()) == before[name],"TRAIN-only preflight changed a model")
    record = dict(status="PASS_TRAIN_ONLY_PRE_TEST",images=64,optimizer_updates=0,TEST_opened=False,
        actual_final_patch_shape=[64,256,768],all_three_native_paths_checked=True,F0_original_path_error=original_error,
        CLS_replay_max_error=float(np.abs(cls.cpu().numpy()-expected).max()),CLS_replay_atol=3e-5,CLS_replay_rtol=1e-5)
    pretest_json(output/"TRAIN_only_preflight.json",record)
    return record


def infer_once(models,encoder,rows,b,device,output):
    import numpy as np
    import torch
    from concept_consistent_reweight.audit import state_sha
    before = {name:state_sha(model.state_dict()) for name,model in models.items()}
    encoder_before = state_sha(encoder.state_dict())
    collected = {name:{key:[] for key in ("p","logits")} for name in models}
    identity_sha,patch_diagnostics = [],[]
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images,dino_images) in enumerate(images_loader(rows,b)):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            # Detect byte changes between split hashing and this deterministic image forward.
            require(all(sha(rows[i]["path"]) == rows[i]["image_sha256"] for i in ix),"TEST image changed after identity audit")
            official = encoder.forward_features(dino_images.to(device))
            require("x_norm_patchtokens" in official and "x_norm_clstoken" in official,"true Patch Token interface absent")
            tokens,cls = official["x_norm_patchtokens"],official["x_norm_clstoken"]
            require(tokens.shape == (len(ix),256,768) and cls.shape == (len(ix),768)
                and tokens.dtype == torch.float32 and torch.isfinite(tokens).all() and torch.isfinite(cls).all()
                and not tokens.requires_grad and not cls.requires_grad,"invalid frozen DINO output")
            require(not torch.any((tokens == cls[:,None,:]).all(-1).all(-1)),"CLS broadcast cannot replace real Patch Tokens")
            values = forward_three(models,images.to(device),cls,tokens)
            for name in models:
                for key in ("p","logits"):
                    collected[name][key].append(values[name][key].cpu().numpy())
            mean = tokens.double().mean(1)
            cosine = torch.nn.functional.cosine_similarity(mean,cls.double(),dim=-1)
            variance = tokens.double().var(1,unbiased=False).mean(-1)
            for j,index in enumerate(ix):
                patch_diagnostics.append(dict(image_id=rows[index]["image_id"],
                    mean_patch_to_CLS_cosine=float(cosine[j]),
                    mean_patch_to_CLS_L2=float((mean[j]-cls[j].double()).norm()),
                    spatial_token_variance=float(variance[j])))
            if (step+1)%10 == 0 or (step+1)*64 >= len(rows):
                # No interim TEST metric is printed or used to stop/select a model.
                print("FIXED_THREE_MODEL_TEST_PROGRESS",min((step+1)*64,len(rows)),"/",len(rows),flush=True)
    for name,model in models.items():
        require(state_sha(model.state_dict()) == before[name]
            and all(not p.requires_grad and p.grad is None for p in model.parameters()),"TEST inference changed student weights/BN")
    require(state_sha(encoder.state_dict()) == encoder_before
        and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),"frozen DINO changed in TEST")
    csv_new(output/"TEST_patch_vs_CLS.csv",patch_diagnostics)
    torch.cuda.synchronize(device)
    return {name:{key:np.concatenate(v) for key,v in values.items()} for name,values in collected.items()},dict(
        status="PASS_FROZEN_NATIVE_TEST_PATHS",images=len(rows),models=list(models),one_common_image_stream=True,
        DINO_TEST_image_forwards=len(rows),extra_TRAIN_DINO_image_forwards=64,
        P1_real_final_patch_tokens=True,P1_mean_patch_scale=.1,P1_local_fusion_before_original_FC=True,
        all112_P1_concepts_recomputed=True,all_model_logits_rebuilt_from_native3584=True,
        no_GT_or_intervention_in_model_inputs=True,no_P2_loaded=True,no_TEST_feature_cache=True,
        student_state_before_and_after_equal=True,DINO_state_before_and_after_equal=True,
        student_state_sha256=before,encoder_state_sha256=encoder_before,optimizer_updates=0,
        seconds=time.perf_counter()-started,peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))


def execute(c,output,device_name):
    import numpy as np
    from pce_sscbm.method import config as pce_config,runtime,environment
    from dino_sscbe.method import load_dino
    from concept_consistent_reweight.audit import state_sha
    guard = TestGuard(c,output)
    verify_inputs(c)
    b,source = pce_config()
    train,val,names = known_split_identities(c,guard)
    # The official loader verifies its certified TRAIN-manifest SHA in this independent output directory.
    if (output/"TRAIN_manifest.csv").exists():
        require(sha(output/"TRAIN_manifest.csv") == c["train_manifest_sha256"],"preflight TRAIN manifest changed")
    else:
        with (output/"TRAIN_manifest.csv").open("xb") as stream:
            stream.write((ROOT/c["train_manifest"]).read_bytes())
    require(all((ROOT/path).is_file() for path in [c["TEST_pickle"]]+c["official_registry_paths"]),
        "required TEST/registry files missing; TEST contents have not been opened")
    device = runtime(device_name)
    expected_environment = read_json(ROOT/c["PCE_run"]/"student_environment.json")
    require(environment(device) == expected_environment,"same certified inference/backend environment required")
    models,model_audit = prepare_models(c,b,source,device)
    encoder,encoder_meta = load_dino(b,output,device)
    require(state_sha(encoder.state_dict()) == b["dino"]["encoder_state_sha256"],"not the authenticated official DINO")
    preflight = TRAIN_preflight(models,encoder,train,c,b,device,output)
    guard.clean()
    pretest_json(output/"checkpoint_and_model_audit.json",model_audit)
    pretest_json(output/"environment.json",environment(device))
    frozen = snapshot_before_TEST(c,output,preflight)
    # Written with exclusive-create semantics BEFORE any TEST pickle, image or split-registry read.
    json_new(output/"TEST_ACCESS_STARTED.json",dict(protocol=PROTOCOL,models=["F0","B","P1"],candidate="P1",
        checkpoint_sha256={k:v["sha256"] for k,v in c["checkpoints"].items()},
        frozen_protocol_sha256=sha(output/"FROZEN_BEFORE_TEST.json"),automatic_retry=False))
    guard.phase = "TEST_FINAL"
    rows,labels,truth,masks,split_audit = load_test_once(c,b,train,val,names,guard,output)
    predictions,path_audit = infer_once(models,encoder,rows,b,device,output)
    verify_inputs(c)
    require(all(sha(ROOT/name) == digest for name,digest in frozen["source_sha256"].items()),
        "source/protocol/evidence changed during the one-shot evaluation")
    guard.clean()
    json_new(output/"native_and_freeze_audit.json",path_audit)
    json_new(output/"access_audit.json",dict(status="COMPLETE",violations=guard.events,
        TEST_opened_only_after_frozen_plan_and_access_marker=True,TRAIN_U_concept_GT_extracted=0,
        TEST_labels_only_for_final_reporting=True,VAL_identity_only_no_new_VAL_model_evaluation=True))
    path = output/"TEST_predictions.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,image_ids=np.asarray([r["image_id"] for r in rows]),labels=labels,concept_truth=truth,
            **masks,**{name+"_"+key:array for name,values in predictions.items() for key,array in values.items()})
    json_new(output/"PREDICTIONS_COMPLETE.json",dict(status="COMPLETE",protocol=PROTOCOL,
        predictions_sha256=sha(path),TEST_manifest_sha256=sha(output/"TEST_manifest.csv"),
        models=["F0","B","P1"],checkpoints=c["checkpoints"],TEST_images=len(rows),
        class_names=names,split_audit=split_audit,
        no_model_or_data_access_needed_for_export=True,pristine_independent_TEST_claim_allowed=False))
    print("ALL_FIXED_TEST_PREDICTIONS_SAVED",path,flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--execute-once",action="store_true",help="owner explicitly authorizes the one fixed TEST read/evaluation")
    parser.add_argument("--export-only",action="store_true",help="read saved predictions only; never reopen TEST or load models")
    parser.add_argument("--report-tag",default="report",help="output-only export repair, not a new evaluation")
    args = parser.parse_args()
    output = setup()
    try:
        c = protocol()
        from .report import export
        if (output/"COMPLETE.json").exists():
            done = read_json(output/"COMPLETE.json")
            require(sha(output/done["report_directory"]/"report_audit.json") == done["report_audit_sha256"],"completed report changed")
            print("REUSE_COMPLETE_TEST additional_TEST_reads=0 additional_model_forwards=0",output,flush=True)
            return 0
        if args.export_only:
            require(not args.execute_once,"choose export-only or execute-once")
            export(output,args.report_tag)
            return 0
        require(args.execute_once,"TEST not opened; owner must supply --execute-once")
        require(not (output/"TEST_ACCESS_STARTED.json").exists(),
            "one-shot TEST access already started; no repeat inference. Use export-only if predictions are complete.")
        execute(c,output,args.device)
        export(output,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_"+str(time.time_ns())+".json"),dict(status="STOPPED",error=repr(error),
            traceback=traceback.format_exc(),TEST_access_started=(output/"TEST_ACCESS_STARTED.json").exists(),
            no_automatic_repeat=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

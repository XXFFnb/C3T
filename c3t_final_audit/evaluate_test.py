"""Owner-only frozen C3T Seed0 TEST review. Existing TEST exposure is disclosed; no training."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .common import (ROOT,PROTOCOL,require,sha,read_json,read_csv,json_new,fixed_json,csv_new,npz_new,
    setup,plan,Guard,config,freeze,check_sources,load_students,native_gate,unchanged,
    metric_record,assert_metrics,completed,artifact_hashes)


def historical_metadata(p):
    old = ROOT/p["test"]["historical_run"]
    done = read_json(old/"PREDICTIONS_COMPLETE.json")
    fingerprint = read_json(old/"TEST_first_read_fingerprint.json")
    native = read_json(old/"native_and_freeze_audit.json")
    frozen = read_json(old/"FROZEN_BEFORE_TEST.json")
    require(done["status"]=="COMPLETE" and done["protocol"]=="pce-p1-final-test-seed0-fixed-v1"
        and done["TEST_images"]==5794 and done["checkpoints"]["B"]["sha256"]==p["models"]["B"]["sha256"]
        and done["TEST_manifest_sha256"]==p["test"]["after_access_pins"][str((old/"TEST_manifest.csv").relative_to(ROOT))]
        and native["student_state_sha256"]["B"]==p["models"]["B"]["state_sha256"]
        and fingerprint["sha256"]==p["test"]["loader_config"]["TEST_pickle_expected_sha256"],
        "historical B prediction/manifest/checkpoint metadata cannot be strictly paired")
    require(frozen["plan"]["inference"]==read_json(ROOT/"pce_sscbm_final_test/protocol.json")["inference"]
        and fingerprint["official_registry_sha256"]==p["test"]["official_registry_sha256"],
        "historical TEST preprocessing/registries changed")
    metrics = next(row for row in read_csv(old/"report/TEST_metrics.csv") if row["model"]=="B")
    measured = {key:float(metrics[key]) for key in ("Overall","Macro_F1","Balanced","Worst","correct")}
    measured.update(ClassLevel_concept_accuracy=float(metrics["ClassLevel_native_concept_accuracy"]),
        ClassLevel_concept_macro_F1=float(metrics["ClassLevel_native_concept_macro_F1"]))
    assert_metrics(measured,p["test"]["expected_B_metrics"])
    for name in p["test"]["after_access_pins"]:
        require((ROOT/name).is_file(),"historical pairing artifact missing; stop before TEST: "+name)
    return dict(status="HISTORICAL_METADATA_MATCH_ACTUAL_ARRAY_PAIRING_PENDING",
        images=5794,historical_B_checkpoint_sha256=p["models"]["B"]["sha256"],
        historical_B_Overall=p["test"]["expected_B_metrics"]["Overall"],
        frozen_model_TEST_review=True,pristine_blind_TEST_claim_allowed=False)


def train_only_gate(models,encoder,train,b,device,output):
    import numpy as np
    import torch
    from pce_sscbm_final_test.evaluate import images_loader
    from concept_consistent_reweight.audit import state_sha
    path = ROOT/"dino_sscbe/runs/seed0/TRAIN_DINO_views.npz"
    require(sha(path)=="93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd",
        "original TRAIN two-view CLS cache changed")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in train])
        np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in train])
        expected = data["primary"][:64]
    subset = train[:64]
    require(all(sha(r["path"])==r["image_sha256"] for r in subset),"TRAIN-only preflight image bytes changed")
    before = {name:state_sha(model.state_dict()) for name,model in models.items()}
    with torch.no_grad():
        indices,images,dino_images = next(iter(images_loader(subset,b)))
        np.testing.assert_array_equal(indices.numpy(),np.arange(64))
        cls = encoder.forward_features(dino_images.to(device))["x_norm_clstoken"]
        require(cls.shape==(64,768) and cls.dtype==torch.float32 and not cls.requires_grad,"invalid frozen official CLS")
        np.testing.assert_allclose(cls.cpu().numpy(),expected,atol=3e-5,rtol=1e-5)
        for model in models.values():
            native_gate(model,model(images.to(device),cls))
    unchanged(models,before)
    record = dict(status="PASS_TRAIN_ONLY_PRE_TEST",images=64,TEST_opened=False,
        actual_official_CLS_replay_max_abs=float(np.abs(cls.cpu().numpy()-expected).max()),
        original_TEST_images_loader_reused=True,all_B_D_native_paths_checked=True,optimizer_updates=0)
    fixed_json(output/"TRAIN_only_preflight.json",record)
    return record


def pair_saved_B(p,output,rows,labels,truth,masks):
    import numpy as np
    old = ROOT/p["test"]["historical_run"]
    for name,digest in p["test"]["after_access_pins"].items():
        require(sha(ROOT/name)==digest,"historical TEST pairing artifact changed: "+name)
    require(sha(output/"TEST_manifest.csv")==p["test"]["after_access_pins"][
        str((old/"TEST_manifest.csv").relative_to(ROOT))],"TEST ID/order/labels/image SHA/duplicate manifest differs; no reordering")
    old_rows = read_csv(old/"TEST_manifest.csv")
    actual_rows = read_csv(output/"TEST_manifest.csv")
    require(actual_rows==old_rows and len(rows)==5794,"TEST manifest cannot be paired exactly")
    with np.load(old/"TEST_predictions.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["concept_truth"],truth)
        for key,value in masks.items():
            np.testing.assert_array_equal(data[key],value)
        baseline = {key:data["B_"+key] for key in ("p","logits")}
    require(baseline["p"].shape==(5794,112) and baseline["logits"].shape==(5794,200)
        and all(np.isfinite(v).all() for v in baseline.values()),"invalid historical B arrays")
    assert_metrics(metric_record(labels,baseline,truth),p["test"]["expected_B_metrics"])
    json_new(output/"PAIRING_ARRAYS_AUDIT.json",dict(status="PASS_EXACT_ID_ORDER_LABEL_BYTES_AND_TRUTH",
        images=5794,unique_image_ids=len({r["image_id"] for r in rows}),
        historical_predictions_sha256=sha(old/"TEST_predictions.npz"),
        historical_manifest_sha256=sha(old/"TEST_manifest.csv"),
        current_manifest_sha256=sha(output/"TEST_manifest.csv"),
        no_reorder_or_intersection=True,B_baseline_is_saved_original=True,
        actual_B_native_replay="PENDING_ALL_BATCHES",pristine_blind_TEST_claim_allowed=False))
    return baseline


def infer(models,encoder,rows,b,device,baseline):
    import numpy as np
    import torch
    from pce_sscbm_final_test.evaluate import images_loader
    from concept_consistent_reweight.audit import state_sha
    before = {name:state_sha(model.state_dict()) for name,model in models.items()}
    before_encoder = state_sha(encoder.state_dict())
    result = {k:[] for k in ("p","logits")}
    replay = dict(maximum_B_logit_error=0.,maximum_B_probability_error=0.,replayed_images=0)
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images,dino_images) in enumerate(images_loader(rows,b)):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            require(all(sha(rows[i]["path"])==rows[i]["image_sha256"] for i in ix),"TEST image changed during evaluation")
            actual = encoder.forward_features(dino_images.to(device))
            cls = actual["x_norm_clstoken"]
            require(cls.shape==(len(ix),768) and cls.dtype==torch.float32 and torch.isfinite(cls).all()
                and not cls.requires_grad,"invalid frozen official DINO CLS")
            images = images.to(device)
            old = models["B"](images,cls)
            native_gate(models["B"],old)
            logits,probability = old["logits"].cpu().numpy(),old["p"].cpu().numpy()
            np.testing.assert_allclose(logits,baseline["logits"][ix],atol=b["replay_logits_atol"],rtol=b["replay_logits_rtol"])
            np.testing.assert_allclose(probability,baseline["p"][ix],atol=b["replay_p_atol"],rtol=0)
            np.testing.assert_array_equal(logits.argmax(1),baseline["logits"][ix].argmax(1))
            np.testing.assert_array_equal(probability>=.5,baseline["p"][ix]>=.5)
            replay["maximum_B_logit_error"] = max(replay["maximum_B_logit_error"],float(np.abs(logits-baseline["logits"][ix]).max()))
            replay["maximum_B_probability_error"] = max(replay["maximum_B_probability_error"],float(np.abs(probability-baseline["p"][ix]).max()))
            replay["replayed_images"] += len(ix)
            # Every batch must pass frozen B replay before its D output is accepted.
            values = models["D"](images,cls)
            native_gate(models["D"],values)
            for key in result:
                result[key].append(values[key].cpu().numpy())
            if (step+1)%10==0 or (step+1)*64>=len(rows):
                print("FIXED_C3T_TEST_REVIEW_PROGRESS",min((step+1)*64,len(rows)),"/5794 no interim metrics",flush=True)
    unchanged(models,before)
    require(state_sha(encoder.state_dict())==before_encoder
        and all(not v.requires_grad and v.grad is None for v in encoder.parameters()),"official DINO changed")
    torch.cuda.synchronize(device)
    return {k:np.concatenate(v) for k,v in result.items()},dict(status="PASS_ALL_5794_FROZEN_B_REPLAY",
        **replay,all_B_task_top1_and_concept_bits_equal=True,B_comparison_uses_original_saved_arrays=True,
        student_state_before_after_equal=True,encoder_state_before_after_equal=True,
        native3584_classification_only=True,no_GT_or_interventions_in_TEST_inference=True,
        no_TEST_CLS_or_patch_feature_cache=True,DINO_TEST_forwards=5794,extra_TRAIN_DINO_forwards=64,
        optimizer_updates=0,seconds=time.perf_counter()-started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)))


def execute(output,p,b,source,c3t_plan,guard,device_name):
    import numpy as np
    from pce_sscbm_final_test.common import known_split_identities,load_test_once
    from dino_sscbe.method import runtime,environment,load_dino
    from concept_consistent_reweight.audit import state_sha
    frozen = freeze(output,p,"test_review")
    metadata = historical_metadata(p)
    fixed_json(output/"PREPARED_METADATA.json",metadata)
    require(not (output/"TEST_ACCESS_STARTED.json").exists(),"TEST access already started; do not repeat inference")
    train,val,names = known_split_identities(p["test"]["loader_config"],guard)
    manifest = output/"TRAIN_manifest.csv"
    if manifest.exists():
        require(sha(manifest)==p["train_manifest_sha256"],"TRAIN-only copied manifest changed")
    else:
        with manifest.open("xb") as stream:
            stream.write((ROOT/p["train_manifest"]).read_bytes())
    device = runtime(device_name)
    require(environment(device)==read_json(ROOT/p["test"]["historical_run"]/"environment.json"),
        "not the original certified TEST inference environment")
    models,identities = load_students(b,source,c3t_plan,p,device)
    encoder,_ = load_dino(b,output,device)
    require(state_sha(encoder.state_dict())==b["dino"]["encoder_state_sha256"],"wrong official frozen DINO state")
    train_only_gate(models,encoder,train,b,device,output)
    fixed_json(output/"checkpoint_and_model_audit.json",identities)
    fixed_json(output/"environment.json",environment(device))
    guard.clean()
    # Exclusive owner-only start marker precedes ALL current TEST data/prediction-container reads.
    json_new(output/"TEST_ACCESS_STARTED.json",dict(protocol=PROTOCOL,
        models=["B_FROZEN_REPLAY","D_C3T_FIXED"],frozen_protocol_sha256=sha(output/"FROZEN_PROTOCOL.json"),
        historical_project_TEST_exposure=True,pristine_blind_TEST_claim_allowed=False,automatic_retry=False))
    guard.phase = "TEST_FINAL"
    try:
        for name,digest in p["test"]["official_registry_sha256"].items():
            require(sha(ROOT/name)==digest,"official registry differs from historical TEST")
        rows,labels,truth,masks,split = load_test_once(p["test"]["loader_config"],b,train,val,names,guard,output)
        require(len(rows)==5794,"fixed complete TEST5794 required")
        baseline = pair_saved_B(p,output,rows,labels,truth,masks)
    except BaseException as error:
        json_new(output/"PAIRING_REJECTED.json",dict(status="STOP_NO_PAIRING",error=repr(error),
            no_D_TEST_outputs_saved=True,no_ID_reordering_or_splicing=True,automatic_retry=False))
        raise
    values,inference = infer(models,encoder,rows,b,device,baseline)
    check_sources(frozen)
    require(all(sha(ROOT/v["path"])==v["sha256"] for v in p["models"].values()),"checkpoint changed during review")
    guard.clean()
    npz_new(output/"TEST_predictions.npz",image_ids=np.asarray([r["image_id"] for r in rows]),
        labels=labels,concept_truth=truth,**masks,
        **{"B_"+k:v for k,v in baseline.items()},**{"D_"+k:v for k,v in values.items()})
    json_new(output/"B_native_replay_audit.json",inference)
    pairing = read_json(output/"PAIRING_ARRAYS_AUDIT.json")
    json_new(output/"PAIRING_AUDIT.json",dict(**{k:v for k,v in pairing.items()
        if k not in {"status","actual_B_native_replay"}},status="PASS_EXACT_PAIRING_AND_ALL_B_REPLAY",
        actual_B_native_replay="PASS_ALL_5794",B_replayed_images=inference["replayed_images"],
        B_replay_audit_sha256=sha(output/"B_native_replay_audit.json")))
    json_new(output/"access_audit.json",dict(status="COMPLETE",violations=guard.events,
        TEST_read_after_explicit_owner_marker=True,GT_only_final_metrics=True,
        VAL_identity_metadata_only_no_VAL_inference=True,no_training=True,
        historical_project_TEST_exposure=True,pristine_blind_TEST_claim_allowed=False))
    json_new(output/"PREDICTIONS_COMPLETE.json",dict(status="COMPLETE",protocol=PROTOCOL,task="test_review",
        images=5794,models=["B","D"],checkpoints=identities,class_names=names,split_audit=split,
        historical_project_TEST_exposure=True,pristine_blind_TEST_claim_allowed=False,
        artifact_sha256=artifact_hashes(output)))
    print("FIXED_C3T_TEST_PREDICTIONS_COMPLETE",output,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight",action="store_true",help="metadata/checkpoint SHA only; no models, GPU or TEST data")
    mode.add_argument("--execute-once",action="store_true",help="owner starts the frozen TEST review")
    mode.add_argument("--export-only",action="store_true",help="saved outputs only; no dataset or model access")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--report-tag",default="report")
    args = parser.parse_args()
    output = setup("test_review")
    try:
        p = plan()
        if args.export_only or completed(output):
            from .report import export
            export("test_review",args.report_tag)
            return 0
        guard = Guard(p,output,"test_review")
        b,source,c3t_plan = config(p,"test_review")
        metadata = historical_metadata(p)
        freeze(output,p,"test_review")
        fixed_json(output/"PREPARED_METADATA.json",metadata)
        if not args.execute_once:
            guard.clean()
            print("METADATA_READY_TEST_NOT_OPENED",output,"actual saved-array pairing and B replay still pending",flush=True)
            return 0
        execute(output,p,b,source,c3t_plan,guard,args.device)
        from .report import export
        export("test_review",args.report_tag,active_guard=guard)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_"+str(time.time_ns())+".json"),dict(status="STOPPED",
            error=repr(error),traceback=traceback.format_exc(),
            TEST_access_started=(output/"TEST_ACCESS_STARTED.json").exists(),automatic_retry=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

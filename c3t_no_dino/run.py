"""Owner-run fixed A/B/C no-DINO ablation; reuse the certified F0 training function."""
import sys
sys.dont_write_bytecode = True
import argparse

from .common import (ROOT, PROTOCOL, settings, Guard, register, inputs, numeric, require,
                     sha, read_json, json_new, csv_new, stable, failure)


def check(p, c, source, out, guard, data, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import (restore_clean, configure_student, native_forward,
        base_objective, check_original_path, assert_frozen_modes, group_gradient_norms)
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state
    from nacr_concept_faithful.native import base_objective as early_F0_objective
    from c3t.method import derivative_and_route_gate, magnitude_probe
    from .method import ContextCapture, facade, original_extra
    require(not (out / "TECHNICAL_PASS.json").exists(), "technical PASS already exists; no overwrite")
    device, env = numeric(device_name, p)
    rows, labels, legal, targets, _, _, attribute, _, _ = data
    teacher, original = restore_clean(c, source, 0, device)
    model, _ = restore_clean(c, source, 0, device)
    named = configure_student(model)
    require(sum(value.numel() for _,value in named) == 7892233
            and not any("adapter" in name for name,_ in model.named_parameters()), "new parameters or wrong scope")
    initial = state_sha(model.state_dict())
    dataset = TrainViews(rows, labels, legal, targets, c, 0)
    indices = np.concatenate((np.flatnonzero(legal)[:32], np.flatnonzero(~legal)[:32]))
    batch = next(iter(training_loader(dataset, indices, 1, c)))
    y, target, permission = batch["y"].to(device), batch["c"].to(device), batch["L"].to(device)
    require(int(permission.sum()) == 32 and int((~permission).sum()) == 32, "check must use 32L/32U")
    images = torch.cat((batch["primary"], batch["secondary"])).to(device)
    with torch.no_grad():
        _, _, teacher_logits = native_forward(teacher, images)
    capture = ContextCapture(model)
    try:
        outputs = capture.forward(images, native_forward)
        with torch.no_grad():
            replay = check_original_path(model, images, (outputs["p"], outputs["z"], outputs["logits"]), c)
            expected_z = model.compute_concept_embedding(outputs["positive"], outputs["negative"], outputs["p"])
            torch.testing.assert_close(expected_z, outputs["z"], atol=0, rtol=0)
        ones = torch.ones(len(y), device=device)
        base, _, _ = base_objective(outputs["p"], outputs["logits"], teacher_logits, y, target, permission, ones, c)
        early, _ = early_F0_objective(outputs["p"], outputs["logits"], teacher_logits, y, target, permission, c)
        torch.testing.assert_close(base, early, atol=1e-6, rtol=1e-5)
        base_grad = torch.autograd.grad(base, [v for _,v in named], retain_graph=True)
        early_grad = torch.autograd.grad(early, [v for _,v in named], retain_graph=True)
        max_early_error = 0.
        for a,b in zip(base_grad, early_grad):
            torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-5)
            max_early_error = max(max_early_error,float((a-b).abs().max()))
        route_named = [("core."+name,value) for name,value in named]
        attr = {key:torch.from_numpy(value).to(device) for key,value in attribute.items()}
        bce, b_bundle = original_extra("B", model, outputs, y, target, permission, attr)
        polarity, bundle = original_extra("C", model, outputs, y, target, permission, attr)
        require(bundle["mask"].any(), "fixed TRAIN check has no active legal C3T slot; stop, no mask tuning")
        torch.testing.assert_close(bce, b_bundle["bce"], atol=0, rtol=0)
        route = derivative_and_route_gate(facade(model), outputs, y, bundle, route_named)
        require(route["effective_nonzero_groups"]["context"], "ineffective C3T Context gradient")
        probes = [magnitude_probe(old_arm, base, extra, outputs, permission, route_named, .1)
                  for old_arm,extra in (("C",bce),("D",polarity))]
        # Both extra branches share the F0 graph. No parameter gradients have been accumulated.
        totals = {}
        for arm,total in (("A",base),("B",base+.1*bce),("C",base+.1*polarity)):
            grads = torch.autograd.grad(total,[v for _,v in named],retain_graph=True)
            norms = group_gradient_norms(named,grads)
            require(all(v>0 for v in norms.values()), "missing/nonfinite base/native/head gradient")
            totals[arm] = norms
        empty = torch.zeros_like(permission)
        zero, zero_bundle = original_extra("C", model, outputs, y, torch.full_like(target,float("nan")), empty, attr)
        require(float(zero.detach()) == 0 and not zero_bundle["mask"].any(), "empty C3T mask not safely skipped")
        contaminated = target.clone()
        contaminated[~permission] = 0
        base_poison, _, _ = base_objective(outputs["p"], outputs["logits"], teacher_logits,
            y, contaminated, permission, ones, c)
        torch.testing.assert_close(base_poison.detach(), base.detach(), atol=0, rtol=0)
        poison_grad = torch.autograd.grad(base_poison, [v for _,v in named], retain_graph=True)
        for a,b in zip(base_grad, poison_grad):
            torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-5)
        try:
            original_extra("C", model, outputs, y, contaminated, permission, attr)
        except RuntimeError as error:
            require("TRAIN-U concept target escaped sanitization" in str(error), "unexpected U-target failure")
        else:
            require(False, "finite U concept targets were silently accepted")
        assert_frozen_modes(model)
        assert_frozen_modes(teacher,teacher=True)
        verify_state(model,original)
        verify_state(teacher,original)
        require(state_sha(model.state_dict()) == initial and all(v.grad is None for _,v in named),
                "technical VJP changed weights or optimizer buffers")
    finally:
        capture.close()
    guard.clean()
    register(p,c,source,out,guard)
    json_new(out/"TECHNICAL_PASS.json",dict(status="PASS_TRAIN_ONLY_ZERO_UPDATES",protocol=PROTOCOL,
        RUN_sha256=sha(out/"RUN.json"),environment=env,initial_state_sha256=initial,optimizer_updates=0,
        trainable_count=7892233,new_parameters=0,DINO_loaded=False,adapter_present=False,
        check_batch_L=32,check_batch_U=32,original_native_replay_error=replay,
        early_F0_vs_certified_F0_max_gradient_error=max_early_error,
        canonical_F0_implementation="unchanged certified concept_consistent_reweight.run.train_arm/base_objective",
        C3T_route=route,auxiliary_magnitude_probes=probes,total_gradient_groups=totals,
        empty_C3T_mask_safe=True,finite_U_targets_rejected=True,all_weights_and_BN_unchanged=True,
        F0_U_target_value_loss_and_gradient_invariant=True,
        VAL_opened=False,TEST_opened=False))
    print("NO_DINO_TECHNICAL_PASS optimizer_updates=0 no VAL/TEST",out,flush=True)


def completed(p, out, arm):
    path = out/arm/"NO_DINO_COMPLETE.json"
    if not path.exists():
        return None
    v = read_json(path)
    require(v["status"]=="COMPLETE" and v["protocol"]==PROTOCOL and v["arm"]==arm
            and v["RUN_sha256"]==sha(out/"RUN.json") and v["optimizer_updates"]==1500,
            "completion record changed: "+arm)
    for name,digest in v["artifacts_sha256"].items():
        require(sha(out/arm/name)==digest,"completed artifact changed: "+arm+"/"+name)
    return v


def reconcile_A(p, source, out):
    import torch
    from concept_consistent_reweight.audit import state_sha
    historical = ROOT/p["historical_F0"]["run"]/"F0/model_epoch20.pt"
    require(sha(historical)==p["historical_F0"]["files"]["F0/model_epoch20.pt"],"historical F0 checkpoint changed")
    old = torch.load(historical,map_location="cpu",weights_only=True)
    new = torch.load(out/"A/model_epoch20.pt",map_location="cpu",weights_only=True)
    require(old["protocol"]==p["historical_F0"]["protocol"] and old["arm"]=="F0" and old["seed"]==0
            and old["epoch"]==20 and old["global_step"]==1500
            and old["initial_checkpoint_sha256"]==source["checkpoint_sha256"]
            and new["protocol"]==PROTOCOL and new["arm"]=="A"
            and new["initial_checkpoint_sha256"]==source["checkpoint_sha256"],"wrong F0/A endpoint identity")
    left,right=old["state_dict"],new["state_dict"]
    require(set(left)==set(right) and len(left)==450,"wrong complete state layout")
    different=[]
    for name,a in left.items():
        b=right[name]
        if a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(a,b):
            different.append(name)
    audit=dict(status="PASS_EXACT_STATE_REPLAY" if not different else "FAIL_STATE_REPLAY",
        old_checkpoint_sha256=sha(historical),new_checkpoint_sha256=sha(out/"A/model_epoch20.pt"),
        old_state_sha256=state_sha(left),new_state_sha256=state_sha(right),
        different_state_names=different,comparison="all450 state tensors; file metadata intentionally has new experiment/arm labels",
        historical_F0_not_used_as_initialization=True,VAL_opened=False,TEST_opened=False)
    json_new(out/"A/HISTORICAL_F0_REPLAY.json",audit)
    require(not different,"fresh A did not exactly replay historical F0; preserve all records and stop before B/C/VAL")


def train_one(arm,p,c,source,out,guard,data,device):
    import torch
    from concept_consistent_reweight.run import train_arm
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import state_sha,verify_state
    from .method import ArmExtension
    saved=completed(p,out,arm)
    if saved:
        print("REUSE_THIS_RUN_COMPLETE",arm,"additional_updates=0",flush=True)
        return saved
    if arm!="A":
        require(completed(p,out,"A") is not None,"fresh A/replay must complete first")
        require(read_json(out/"A/HISTORICAL_F0_REPLAY.json")["status"]=="PASS_EXACT_STATE_REPLAY","A replay required")
    rows,labels,legal,targets,_,plan,attribute,meta,old=data
    teacher,original=restore_clean(c,source,0,device)
    initial_hash=state_sha(original)
    attr={key:torch.from_numpy(value).to(device) for key,value in attribute.items()}
    with ArmExtension(arm,p,out,attr) as extension:
        budget=train_arm(arm,c,source,0,teacher,original,rows,labels,legal,targets,plan,out,device,
            sha(out/"frozen_train_weights.npz"),sha(out/"teacher_train_native.npz"),initial_hash,
            expected_receipts=old["data_receipts"])
        extension.finish()
    verify_state(teacher,original)
    require(budget["scope_sha256"]==old["scope_sha256"] and budget["trainable_count"]==7892233
            and budget["data_receipts"]==old["data_receipts"],"base protocol differs from certified F0")
    if arm!="A":
        import csv
        with (out/"A/PAIRED_INPUT_RECEIPTS.csv").open(newline="",encoding="utf-8") as stream:
            a_rows=list(csv.DictReader(stream))
        expected=[{k:str(v) for k,v in row.items()} for row in extension.input_rows]
        require(a_rows==expected,"A/B/C actual input tensors, IDs or view randomness differ")
    directory=out/arm
    csv_new(directory/"PAIRED_INPUT_RECEIPTS.csv",extension.input_rows)
    if extension.extra_rows:
        csv_new(directory/"AUXILIARY_LOSSES_AND_COVERAGE.csv",extension.extra_rows)
    json_new(directory/"AUXILIARY_GRADIENT_AUDIT.json",dict(arm=arm,extra_weight=0 if arm=="A" else .1,
        original_top1_helper_unchanged=True,new_parameters=0,probes=extension.probes,
        no_adapter_groups_exist=True,old_helper_adapter_group_zeros_are_placeholders=True,
        parameter_grads_not_accumulated_by_probes=True))
    if arm=="A":
        reconcile_A(p,source,out)
    guard.clean()
    register(p,c,source,out,guard)
    names=["model_epoch20.pt","training_audit.json","initialization_and_scope.json","batch_receipts.csv",
           "PAIRED_INPUT_RECEIPTS.csv","AUXILIARY_GRADIENT_AUDIT.json"]
    if arm=="A": names.append("HISTORICAL_F0_REPLAY.json")
    else: names.append("AUXILIARY_LOSSES_AND_COVERAGE.csv")
    record=dict(status="COMPLETE",protocol=PROTOCOL,arm=arm,stagea_seed=0,finetune_seed=0,
        optimizer_updates=1500,RUN_sha256=sha(out/"RUN.json"),initial_checkpoint_sha256=source["checkpoint_sha256"],
        attributes_sha256=meta["attributes_sha256"],historical_A_reused=False,new_parameters=0,
        DINO_features_or_weights_used=False,VAL_opened=False,TEST_opened=False,
        artifacts_sha256={name:sha(directory/name) for name in names})
    json_new(directory/"NO_DINO_COMPLETE.json",record)
    return record


def finish(p,out):
    records=[completed(p,out,arm) for arm in p["arms"]]
    if any(v is None for v in records):
        return False
    stable(out/"ALL_TRAINING_COMPLETE.json",dict(status="ALL_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,
        RUN_sha256=sha(out/"RUN.json"),completion_sha256={arm:sha(out/arm/"NO_DINO_COMPLETE.json") for arm in p["arms"]},
        checkpoint_sha256={arm:sha(out/arm/"model_epoch20.pt") for arm in p["arms"]},
        new_parameters=0,DINO_features_or_weights_used=False,VAL_opened_by_training=False,TEST_opened=False))
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("preflight","check","train"),default="preflight")
    parser.add_argument("--arm",choices=("all","A","B","C"),default="all")
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    p,c,source,out=settings()
    guard=Guard(p,c,source,out)
    try:
        register(p,c,source,out,guard)
        data=inputs(p,c,source,out,guard)
        if args.stage=="preflight":
            print("NO_DINO_METADATA_READY no model/VAL/TEST; historical A reuse not assumed",out,flush=True)
        elif args.stage=="check":
            check(p,c,source,out,guard,data,args.device)
        else:
            gate=read_json(out/"TECHNICAL_PASS.json")
            require(gate["status"]=="PASS_TRAIN_ONLY_ZERO_UPDATES" and gate["RUN_sha256"]==sha(out/"RUN.json"),
                    "valid technical PASS required")
            device,env=numeric(args.device,p)
            require(env==gate["environment"],"numeric environment changed")
            for arm in (p["arms"] if args.arm=="all" else [args.arm]):
                train_one(arm,p,c,source,out,guard,data,device)
            print("NO_DINO_ALL_TRAINING_COMPLETE" if finish(p,out) else "NO_DINO_SELECTED_ARM_COMPLETE",out,flush=True)
        guard.clean()
    except BaseException as error:
        failure(out,args.stage,error)
        raise


if __name__=="__main__":
    main()

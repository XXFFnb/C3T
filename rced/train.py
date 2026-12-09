"""Owner-run fixed R-CED A/B/C training, preserving the authenticated F0 loop."""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import hashlib
import json
import time
import traceback

from .method import (ROOT, PROTOCOL, PREFIXES, require, sha, read_json, json_new, csv_new, npz_new,
                     setup, config, init_run, Guard, load_train, runtime, environment, rng_sha, native_outputs,
                     kd_loss, evidence_loss, loss_gradient_probe, teacher_plan, source_hashes, training_hashes)


def completed_arm(output, arm, c, plan_meta):
    directory = output / arm
    path = directory / "training_audit.json"
    if not directory.exists():
        return None
    require(path.is_file(), "partial arm " + arm + " cannot resume/overwrite; use a new --run-tag")
    audit = read_json(path)
    require(audit["status"] == "COMPLETE" and audit["arm"] == arm and audit["protocol"] == PROTOCOL
            and audit["epochs"] == 20 and audit["optimizer_steps"] == 1500
            and audit["initial_checkpoint_sha256"] == c["seed_sources"]["0"]["checkpoint_sha256"]
            and audit["plan_sha256"] == plan_meta["plan_sha256"]
            and audit["probe_sha256"] == plan_meta["probe_sha256"]
            and sha(directory / "model_epoch20.pt") == audit["checkpoint_sha256"]
            and sha(directory / "batch_receipts.csv") == audit["batch_receipts_sha256"],
            "completed arm identity/budget changed: " + arm)
    return audit


def train_arm(arm, c, source, rows, labels, permission, concepts, plan, meta,
              teacher, original, output, device, reference=None):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.audit import tensor_sha, array_sha, state_sha, verify_state, torch_new
    from concept_consistent_reweight.data import TrainViews, training_loader, view_seed
    from concept_consistent_reweight.native import (restore_clean, configure_student, assert_frozen_modes,
        native_forward, base_objective, group_gradient_norms, check_original_path)
    from concept_consistent_reweight.run import configure_numeric

    historical = read_json(ROOT / c["historical_F0"]["training_audit"])
    directory = output / arm
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    configure_numeric(0)
    model, restored = restore_clean(c, source, 0, device)
    initial_hash = state_sha(restored)
    require(initial_hash == historical["initial_state_sha256"] == state_sha(original), "not original F0 initialization")
    del restored
    named = configure_student(model)
    scope = [dict(name=name, shape=list(p.shape), numel=p.numel(),
                  lr=c["head_lr"] if name.startswith("c2y_model.") else c["native_lr"]) for name,p in named]
    scope_hash = hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()
    require(scope_hash == historical["scope_sha256"] and sum(p.numel() for _,p in named) == historical["trainable_count"],
            "not the authenticated F0 trainable scope")
    optimizer = torch.optim.Adam([
        dict(params=[p for name,p in named if not name.startswith("c2y_model.")],
             lr=c["native_lr"],name="native_context_probability"),
        dict(params=[p for name,p in named if name.startswith("c2y_model.")],
             lr=c["head_lr"],name="original_c2y")],
        betas=tuple(c["betas"]),eps=c["eps"],weight_decay=c["weight_decay"])
    dataset = TrainViews(rows,labels,permission,concepts,c,0)
    t_all = torch.from_numpy(plan["teacher_logits"]).to(device).requires_grad_(False)
    r_all = torch.from_numpy(plan["rivals"]).to(device)
    reliable_all = torch.from_numpy(plan["reliable"]).to(device)
    weight_table = None if arm == "A" else torch.from_numpy(plan["randomized" if arm == "B" else "semantic"]).to(device)
    if weight_table is not None:
        require(not weight_table.requires_grad, "class semantic weights must be frozen")
    json_new(directory / "initialization_and_scope.json",dict(arm=arm,name=c["arm_names"][arm],seed=0,
        initial_checkpoint=source["checkpoint"],initial_checkpoint_sha256=source["checkpoint_sha256"],
        initial_state_sha256=initial_hash,scope_sha256=scope_hash,trainable_scope=scope,
        starting_from_historical_F0=False,backbone_BN_unused_spatial_frozen=True,
        original_F0_losses="unit-weight two-view CE + .05 C0 two-view KL(T=1) + .1 primary legal-L BCE",
        new_distillation_view="primary_only",new_teacher="frozen_DINOv2_plus_fixed_final_TRAIN_probe",
        student_plan_sha256=meta["plan_sha256"]))
    exposure = np.zeros(4796,np.int64)
    reliable_exposure = np.zeros(4796,np.int64)
    curves, receipts, gradient_rows, class_rows = [], [], [], []
    reference_stream = (output / "A/batch_receipts.csv").open(newline="",encoding="utf-8") if reference else None
    reference_reader = csv.DictReader(reference_stream) if reference_stream else None
    matched_fields = ("epoch","step","global_step","images","L_images","evidence_eligible_images",
        "eligible_pairs","indices_sha256","view_seeds_sha256","primary_pixels_sha256","secondary_pixels_sha256",
        "teacher_logits_sha256","rivals_sha256","reliable_mask_sha256","rng_before_sha256","rng_after_sha256")
    total_steps = total_eligible_pairs = total_L = 0
    min_total = {prefix[:-1]:float("inf") for prefix in PREFIXES}
    total_probe_counts = dict(KD=0,EVIDENCE=0,BCE_PERMISSION=0)
    path_error = 0.
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        with (directory / "batch_receipts.csv").open("x",newline="",encoding="utf-8") as stream:
            writer = None
            for epoch in range(1,21):
                epoch_start = time.perf_counter()
                require(sha(output / "student_plan.npz") == meta["plan_sha256"]
                        and sha(output / "teacher/probe_epoch100.pt") == meta["probe_sha256"],
                        "frozen plan/probe changed during training")
                assert_frozen_modes(model)
                assert_frozen_modes(teacher,teacher=True)
                loader = training_loader(dataset,plan["schedule"][epoch-1],epoch,c)
                seen = np.zeros(4796,np.int64)
                losses = Counter()
                digest = hashlib.sha256()
                l_seen = batches = eligible_epoch = 0
                first_views = None
                for step,batch in enumerate(loader,1):
                    indices = batch["index"].numpy()
                    n = len(indices)
                    np.testing.assert_array_equal(indices,plan["schedule"][epoch-1][(step-1)*64:(step-1)*64+n])
                    seeds = batch["view_seeds"].numpy()
                    np.testing.assert_array_equal(seeds,np.asarray(
                        [[view_seed(0,epoch,int(i),v,c) for v in (0,1)] for i in indices],np.int64))
                    np.testing.assert_array_equal(batch["y"].numpy(),labels[indices])
                    np.testing.assert_array_equal(batch["L"].numpy(),permission[indices])
                    digest.update(indices.tobytes())
                    digest.update(seeds.tobytes())
                    pixel_hashes = dict(primary=tensor_sha(batch["primary"]),secondary=tensor_sha(batch["secondary"]))
                    if step == 1:
                        first_views = pixel_hashes
                        require(first_views == historical["data_receipts"][epoch-1]["first_batch_tensor_sha256"],
                                "original F0 pixel stream differs")
                        same = (batch["primary"] == batch["secondary"]).flatten(1).all(1)
                        flip = (batch["primary"].flip(-1) == batch["secondary"]).flatten(1).all(1)
                        require((same | flip).all(),"secondary differs from original F0 flip-only view")
                    rng_before = rng_sha(device)
                    images = torch.cat((batch["primary"],batch["secondary"]),0).to(device)
                    y,legal,targets = batch["y"].to(device),batch["L"].to(device),batch["c"].to(device)
                    require(torch.isnan(targets[~legal]).all(),"TRAIN-U concept GT reached a training target")
                    index_tensor = torch.from_numpy(indices).to(device)
                    t,r,reliable = t_all[index_tensor],r_all[index_tensor],reliable_all[index_tensor]
                    require(not t.requires_grad and torch.equal(reliable,t.argmax(1)==y), "teacher reliability mismatch")
                    require((r != y[:,None]).all(),"true label entered rival list")
                    optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        _,_,c0_logits = native_forward(teacher,images)
                    outputs = native_outputs(model,images)
                    p,z,logits = outputs["p"],outputs["z"],outputs["logits"]
                    require(all(v.requires_grad and torch.isfinite(v).all() for v in outputs.values()),
                            "detached/nonfinite native student graph")
                    require(torch.isfinite(c0_logits).all(),"nonfinite frozen C0 teacher")
                    if epoch == 1 and step == 1:
                        with torch.no_grad():
                            path_error = check_original_path(model,images,(p,z,logits),c)
                    f0,terms,normalized = base_objective(p,logits,c0_logits,y,targets,legal,
                                                       torch.ones(n,device=device),c)
                    require(torch.equal(normalized,torch.ones_like(normalized)),"F0 task CE was reweighted")
                    kd = kd_loss(logits[:n],t,c["kd_temperature"])
                    evidence = logits.sum()*0
                    info = dict(active=False,reliable_images=int(reliable.sum()),pairs=int(reliable.sum())*3)
                    if arm != "A":
                        evidence,info = evidence_loss(model,z[:n],logits[:n],t,y,r,reliable,weight_table,
                                                      check=(step == 1))
                    loss = f0+c["kd_weight"]*kd+(c["evidence_weight"]*evidence if arm != "A" else 0)
                    require(torch.isfinite(loss) and torch.isfinite(kd),"nonfinite R-CED objective")

                    # Read-only VJPs on the actual loss graph; never an optimizer step.
                    # Run before retain_grad to keep total-backward receipts unpolluted.
                    if step == 1:
                        g = loss_gradient_probe(kd,outputs,named,n,c["kd_weight"])
                        gradient_rows.append(dict(epoch=epoch,step=step,term="KD",**g))
                        total_probe_counts["KD"] += 1
                    if arm != "A" and info["active"] and (step == 1 or total_probe_counts["EVIDENCE"] == 0):
                        g = loss_gradient_probe(evidence,outputs,named,n,c["evidence_weight"])
                        gradient_rows.append(dict(epoch=epoch,step=step,
                                                  term="Random" if arm == "B" else "RCED",**g))
                        total_probe_counts["EVIDENCE"] += 1
                    if bool(legal.any()) and (step == 1 or total_probe_counts["BCE_PERMISSION"] == 0):
                        bce_only = F.binary_cross_entropy(p[:n][legal],targets[legal])
                        gp, = torch.autograd.grad(bce_only,p,retain_graph=True)
                        require((gp[n:] == 0).all() and (gp[:n][~legal] == 0).all()
                                and torch.isfinite(gp).all(),"concept BCE escaped primary legal TRAIN-L")
                        gradient_rows.append(dict(epoch=epoch,step=step,term="BCE_PERMISSION",
                            training_coefficient=c["concept_weight"],primary_L_gradient_norm=float(gp[:n][legal].norm()),
                            U_gradient_norm=0,secondary_gradient_norm=0))
                        total_probe_counts["BCE_PERMISSION"] += 1
                    # autograd.grad above must not alter .grad used by Adam.
                    require(all(param.grad is None for _,param in named),"gradient audit contaminated Adam")
                    p.retain_grad()
                    z.retain_grad()
                    loss.backward()
                    require(all(param.grad is not None for _,param in named),"native trainable parameter has no gradient")
                    norms = group_gradient_norms(named,[param.grad for _,param in named])
                    require(p.grad is not None and z.grad is not None and torch.isfinite(p.grad).all()
                            and torch.isfinite(z.grad).all(),"missing/nonfinite total native gradients")
                    secondary_z = float(z.grad[n:].norm())
                    require(secondary_z > 0 and all(v > 0 for v in norms.values()),"native total gradient is zero")
                    require(all(param.grad is None for name,param in model.named_parameters()
                                if not name.startswith(PREFIXES)),"frozen/spatial parameter received gradient")
                    assert_frozen_modes(model)
                    assert_frozen_modes(teacher,teacher=True)
                    optimizer.step()
                    require(all(torch.isfinite(param).all() for _,param in named),"nonfinite parameters after Adam")
                    for key,value in norms.items():
                        min_total[key] = min(min_total[key],value)
                    total_steps += 1
                    batches += 1
                    seen[indices] += 1
                    exposure[indices] += 1
                    reliable_exposure[indices] += reliable.cpu().numpy().astype(np.int64)
                    eligible = int(reliable.sum())
                    eligible_epoch += eligible
                    total_eligible_pairs += eligible*3
                    l_seen += int(legal.sum())
                    total_L += int(legal.sum())
                    scalars = dict(**terms,F0_loss=float(f0.detach()),KD=float(kd.detach()),
                        RCED=float(evidence.detach()) if arm == "C" else 0.,
                        Random=float(evidence.detach()) if arm == "B" else 0.,total_loss=float(loss.detach()),
                        context_gradient=norms["concept_context_generators"],
                        probability_gradient=norms["concept_prob_generators"],head_gradient=norms["c2y_model"],
                        primary_p_gradient=float(p.grad[:n].norm()),primary_z_gradient=float(z.grad[:n].norm()),
                        secondary_z_gradient=secondary_z)
                    for key,value in scalars.items():
                        losses[key] += value*n
                    # Pair-weighted evidence summary respects the loss's eligible-pair normalization.
                    losses["eligible_pair_evidence_sum"] += float(evidence.detach())*eligible*3 if arm != "A" else 0.
                    record = dict(arm=arm,epoch=epoch,step=step,global_step=total_steps,images=n,L_images=int(legal.sum()),
                        evidence_eligible_images=eligible,eligible_pairs=eligible*3,
                        evidence_applied_pairs=eligible*3 if arm != "A" else 0,
                        primary_BCE_images=int(legal.sum()),secondary_BCE_images=0,
                        indices_sha256=array_sha(indices),view_seeds_sha256=array_sha(seeds),
                        primary_pixels_sha256=pixel_hashes["primary"],secondary_pixels_sha256=pixel_hashes["secondary"],
                        teacher_logits_sha256=tensor_sha(t),rivals_sha256=tensor_sha(r),
                        reliable_mask_sha256=tensor_sha(reliable),rng_before_sha256=rng_before,
                        rng_after_sha256=rng_sha(device),native_lr=optimizer.param_groups[0]["lr"],
                        head_lr=optimizer.param_groups[1]["lr"],**scalars)
                    if reference_reader is not None:
                        expected = next(reference_reader,None)
                        require(expected is not None and all(str(record[k]) == expected[k] for k in matched_fields),
                                "three-arm samples/views/teacher/rivals/random stream differ")
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    if step%10 == 0 or step == len(loader):
                        stream.flush()
                        print(arm,"epoch",epoch,"/20 step",step,"/75 loss",round(scalars["total_loss"],6),
                              "reliable",eligible,"/",n,"VAL unopened",flush=True)
                    del images,c0_logits,outputs,p,z,logits,f0,kd,evidence,loss,normalized
                require(batches == 75 and total_steps == epoch*75 and np.all(seen == 1)
                        and np.all(exposure == epoch) and l_seen == 600
                        and eligible_epoch == int(plan["reliable"].sum()),"TRAIN exposure/budget mismatch")
                receipt = dict(epoch=epoch,sample_and_seed_sha256=digest.hexdigest(),first_batch_tensor_sha256=first_views,
                    physical_images=4796,view_images=9592,concept_L_images=600,primary_BCE_images=600,
                    secondary_BCE_images=0,optimizer_steps=75,classes_seen=200)
                require(receipt == historical["data_receipts"][epoch-1],"not the original F0 data/augmentation budget")
                if reference:
                    require(receipt == reference["data_receipts"][epoch-1],"arm epoch receipts differ")
                receipts.append(receipt)
                verify_state(model,original,frozen_only=True)
                verify_state(teacher,original)
                for y_value in range(200):
                    selected = labels == y_value
                    class_rows.append(dict(arm=arm,epoch=epoch,class_id=y_value,images=int(selected.sum()),
                        concept_L_images=int((selected & permission).sum()),
                        teacher_reliable_images=int((selected & plan["reliable"]).sum()),
                        skipped_evidence_images=int((selected & ~plan["reliable"]).sum()),
                        eligible_rival_pairs=int((selected & plan["reliable"]).sum())*3,
                        evidence_applied=arm != "A"))
                torch.cuda.synchronize(device)
                curve = dict(arm=arm,epoch=epoch,optimizer_steps=total_steps,images=4796,views=9592,
                    concept_L_images=600,teacher_reliable_images=eligible_epoch,
                    teacher_reliable_fraction=eligible_epoch/4796,
                    evidence_eligible_pair_mean=losses["eligible_pair_evidence_sum"]/max(eligible_epoch*3,1),
                    seconds=time.perf_counter()-epoch_start,
                    **{k:v/4796 for k,v in losses.items() if k != "eligible_pair_evidence_sum"})
                curves.append(curve)
                json_new(directory / ("epoch%02d_receipt.json"%epoch),dict(data=receipt,metrics=curve,
                    frozen_backbone_BN_unused_spatial_bitwise_unchanged=True,C0_teacher_bitwise_unchanged=True,
                    VAL_opened=False,TEST_opened=False))
                print(arm,"EPOCH_COMPLETE",epoch,"/20 updates",total_steps,flush=True)
        if reference_reader is not None:
            require(next(reference_reader,None) is None,"reference has extra batches")
    finally:
        if reference_stream:
            reference_stream.close()

    require(total_steps == 1500 and total_L == 12000 and np.all(exposure == 20),"final F0 budget mismatch")
    np.testing.assert_array_equal(reliable_exposure,plan["reliable"].astype(np.int64)*20)
    adam_steps = [int(optimizer.state[p]["step"].item()) for _,p in named]
    require(len(optimizer.state) == len(named) and set(adam_steps) == {1500},"Adam per-parameter budget mismatch")
    verify_state(model,original,frozen_only=True)
    verify_state(teacher,original)
    changed = {prefix:sum(not torch.equal(v.detach().cpu(),original[name])
               for name,v in model.state_dict().items() if name.startswith(prefix)) for prefix in PREFIXES}
    require(all(v > 0 for v in changed.values()),"native trainable group did not update")
    if arm != "A" and bool(plan["reliable"].any()):
        require(total_probe_counts["EVIDENCE"] > 0,"no evidence gradient audit")
    csv_new(directory / "epoch_curves.csv",curves)
    csv_new(directory / "TRAIN_200_class_teacher_coverage.csv",class_rows)
    json_new(directory / "loss_gradient_audit.json",dict(probes=gradient_rows,probe_counts=total_probe_counts,
        method="read-only autograd.grad on actual losses before retain_grad; one total backward and Adam step/batch",
        zero_or_tiny_individual_loss_gradients_are_reported_not_claimed_as_effective=True,
        frozen_parameters_receive_no_gradient=True,BN_all_eval=True))
    npz_new(directory / "image_exposure_counts.npz",counts=exposure,reliable_counts=reliable_exposure,
            labels=labels,concept_L=permission)
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint,dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        protocol=PROTOCOL,seed=0,arm=arm,epoch=20,global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"],student_plan_sha256=meta["plan_sha256"],
        teacher_probe_sha256=meta["probe_sha256"],trainable_scope=scope,
        training_code_sha256=read_json(output / "RUN.json")["training_code_sha256"]))
    torch.cuda.synchronize(device)
    audit = dict(status="COMPLETE",protocol=PROTOCOL,arm=arm,arm_name=c["arm_names"][arm],
        initial_checkpoint_sha256=source["checkpoint_sha256"],initial_state_sha256=initial_hash,
        trainable_count=sum(p.numel() for _,p in named),scope_sha256=scope_hash,
        epochs=20,optimizer_steps=1500,Adam_min_steps=min(adam_steps),Adam_max_steps=max(adam_steps),
        physical_image_exposures=int(exposure.sum()),augmented_view_exposures=int(exposure.sum())*2,
        legal_L_BCE_exposures=total_L,legal_L_BCE_elements=total_L*112,TRAIN_U_concept_GT_used=0,
        reliable_teacher_image_exposures=int(reliable_exposure.sum()),eligible_pairs=total_eligible_pairs,
        evidence_applied_pairs=total_eligible_pairs if arm != "A" else 0,
        plan_sha256=meta["plan_sha256"],probe_sha256=meta["probe_sha256"],
        checkpoint_sha256=sha(checkpoint),batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        min_total_native_gradient=min_total,changed_native_state_tensors=changed,
        original_native_path_max_logit_error=path_error,data_receipts=receipts,
        all_BN_eval=True,backbone_BN_unused_modules_bitwise_unchanged=True,C0_teacher_bitwise_unchanged=True,
        nonfinite_steps=0,VAL_opened=False,TEST_opened=False,seconds=time.perf_counter()-started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
    json_new(directory / "training_audit.json",audit)
    del optimizer,model,named,t_all,r_all,reliable_all,weight_table
    torch.cuda.empty_cache()
    return audit


def finish_gate(output,c,meta):
    audits = [completed_arm(output,arm,c,meta) for arm in c["arms"]]
    if any(a is None for a in audits):
        return False
    for key in ("initial_checkpoint_sha256","initial_state_sha256","trainable_count","scope_sha256",
                "epochs","optimizer_steps","physical_image_exposures","augmented_view_exposures",
                "legal_L_BCE_exposures","legal_L_BCE_elements","reliable_teacher_image_exposures",
                "eligible_pairs","plan_sha256","probe_sha256","data_receipts"):
        require(all(a[key] == audits[0][key] for a in audits),"matched three-arm budget failed: " + key)
    require(audits[1]["evidence_applied_pairs"] == audits[2]["evidence_applied_pairs"],"B/C evidence budgets differ")
    payload = dict(status="ALL_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,arms=c["arms"],
        plan_sha256=meta["plan_sha256"],probe_sha256=meta["probe_sha256"],
        checkpoint_sha256={a["arm"]:a["checkpoint_sha256"] for a in audits},
        training_audit_sha256={a["arm"]:sha(output/a["arm"]/"training_audit.json") for a in audits},
        all_1500_updates=True,all_images_views_seeds_rivals_and_teacher_matched=True,
        VAL_opened_by_training=False,TEST_opened=False)
    path = output / "ALL_STUDENTS_COMPLETE.json"
    if path.exists():
        require(read_json(path) == payload,"all-students gate changed")
    else:
        json_new(path,payload)
    return True


def execute(output,c,source,device_name,arm_option):
    import numpy as np
    import torch
    import torchvision
    from concept_consistent_reweight.native import restore_clean,assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    guard = Guard(c,source,output)
    rows,labels,permission,concepts,_ = load_train(c,source,guard,output)
    plan,meta = teacher_plan(output,c,rows,labels,permission,concepts)
    device = runtime(device_name)
    current_environment = environment(device)
    require(current_environment == read_json(output/"teacher/probe_audit.json")["environment"],
            "teacher/student environment changed")
    envpath = output / "student_environment.json"
    if envpath.exists():
        require(read_json(envpath) == current_environment,"student environment changed across arms")
    else:
        json_new(envpath,current_environment)
    teacher,original = restore_clean(c,source,0,device)
    assert_frozen_modes(teacher,teacher=True)
    positives = concepts[permission].astype(np.float64).sum(0)
    require((positives > 0).all(),"no positive legal-L support for a native concept")
    np.testing.assert_allclose(original["loss_concept_labeled.weight"].numpy(),600/positives-1,atol=1e-6,rtol=1e-6)
    wanted = c["arms"] if arm_option == "all" else [arm_option]
    for arm in wanted:
        saved = completed_arm(output,arm,c,meta)
        if saved is not None:
            print("REUSE_COMPLETE",arm,"additional_optimizer_updates=0",flush=True)
            continue
        reference = None if arm == "A" else completed_arm(output,"A",c,meta)
        require(arm == "A" or reference is not None,"run A before B/C so every batch has a matched reference")
        train_arm(arm,c,source,rows,labels,permission,concepts,plan,meta,
                  teacher,original,output,device,reference)
    verify_state(teacher,original)
    require(training_hashes(source_hashes()) == read_json(output/"RUN.json")["training_code_sha256"],
            "training code/config changed while running")
    guard.clean()
    done = finish_gate(output,c,meta)
    print("ALL_STUDENTS_COMPLETE" if done else "SELECTED_ARM_COMPLETE","VAL unopened",str(output),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--arm",choices=("all","A","B","C"),default="all")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source = config()
        init_run(output,c)
        execute(output,c,source,args.device,args.arm)
    except BaseException as error:
        traceback.print_exc()
        json_new(output / ("failure_student_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),
                      resume_partial_optimizer=False,no_VAL_tuning=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

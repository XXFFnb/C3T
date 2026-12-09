"""Owner-only fixed full-rank C/D CCFR training; unchanged successful B protocol."""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import hashlib
import json
import time
import traceback

from .method import (ROOT,PROTOCOL,NATIVE_PREFIXES,require,sha,read_json,json_new,csv_new,npz_new,
    setup,config,init_run,Guard,load_train,runtime,environment,rng_sha,sources,training_sources,
    load_feature_cache,flip_mask,make_student,assert_frozen,gradient_norms,schedule_plan,reference_B_audit,
    parameter_report,analyse_fixed_TRAIN_gates)


def completed_arm(output,c,arm,cache_sha,schedule_sha):
    directory = output/arm
    if not directory.exists():
        return None
    require((directory/"training_audit.json").exists(),"partial arm cannot resume/overwrite: "+arm)
    audit = read_json(directory/"training_audit.json")
    require(audit["status"] == "COMPLETE" and audit["protocol"] == PROTOCOL and audit["arm"] == arm
            and audit["epoch"] == 20 and audit["optimizer_updates"] == 1500
            and audit["cache_sha256"] == cache_sha and audit["schedule_sha256"] == schedule_sha
            and audit["initial_checkpoint_sha256"] == c["seed_sources"]["0"]["checkpoint_sha256"]
            and sha(directory/"model_epoch20.pt") == audit["checkpoint_sha256"]
            and sha(directory/"batch_receipts.csv") == audit["batch_receipts_sha256"]
            and sha(directory/"fixed_TRAIN_gate_audit.json") == audit["fixed_TRAIN_gate_audit_sha256"]
            and sha(directory/"final_TRAIN_gate_by_concept.csv") == audit["final_TRAIN_gate_by_concept_sha256"],
            "completed arm identity/budget changed")
    return audit


def train_arm(arm,c,source,output,rows,labels,permission,concepts,cache,cache_audit,
              schedule,schedule_audit,teacher,original,device,reference):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.audit import state_sha,verify_state,tensor_sha,array_sha,torch_new
    from concept_consistent_reweight.data import TrainViews,training_loader,view_seed
    from concept_consistent_reweight.native import native_forward,base_objective,assert_frozen_modes,check_original_path
    from concept_consistent_reweight.run import configure_numeric
    directory = output/arm
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    configure_numeric(0)
    model,initial = make_student(c,source,arm,device)
    historical = read_json(ROOT/c["historical_F0"]["training_audit"])
    require(state_sha(initial) == state_sha(original) == historical["initial_state_sha256"],"not common clean C0 initialization")
    verify_state(model.core,original)
    named = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
    native_scope = [dict(name=name,shape=list(p.shape),numel=p.numel(),
                        lr=c["head_lr"] if name.startswith("c2y_model.") else c["native_lr"])
                    for name,p in model.core.named_parameters() if p.requires_grad]
    native_scope_sha = hashlib.sha256(json.dumps(native_scope,sort_keys=True).encode()).hexdigest()
    require(native_scope_sha == historical["scope_sha256"]
            and sum(p.numel() for _,p in model.core.named_parameters() if p.requires_grad) == historical["trainable_count"],
            "original F0 scope changed")
    scope = [dict(name=name,shape=list(p.shape),numel=p.numel(),
                  lr=c["adapter_lr"] if not name.startswith("core.") else c["head_lr"] if name.startswith("core.c2y_model.")
                  else c["native_lr"]) for name,p in named]
    scope_sha = hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()
    adapter_initial_sha = state_sha(model.adapter.state_dict())
    optimizer = torch.optim.Adam([
        dict(params=[p for name,p in named if name.startswith("core.") and not name.startswith("core.c2y_model.")],
             lr=c["native_lr"],name="original_native_context_probability"),
        dict(params=[p for name,p in named if name.startswith("core.c2y_model.")],lr=c["head_lr"],name="original_c2y"),
        dict(params=[p for name,p in named if not name.startswith("core.")],lr=c["adapter_lr"],name="early_adapter_full_Q_and_gates")],
        betas=tuple(c["betas"]),eps=c["eps"],weight_decay=c["weight_decay"])
    json_new(directory/"initialization_and_scope.json",dict(arm=arm,name=c["arm_names"][arm],seed=0,
        original_checkpoint_sha256=source["checkpoint_sha256"],original_state_sha256=state_sha(initial),
        adapter_initial_state_sha256=adapter_initial_sha,native_scope_sha256=native_scope_sha,
        trainable_scope=scope,scope_sha256=scope_sha,adapter_trainable_parameters=c["parameter_counts"][arm+"_total_new"],
        fusion_interface="preserved_B_early_fusion_then_full768x1000_Q_before_all_contexts",all_original_weights_preserved_at_initialization=True,
        DINO_logits_or_probe_used=False,no_loss_added_to_F0=True))
    json_new(directory/"parameter_audit.json",parameter_report(model))
    dataset = TrainViews(rows,labels,permission,concepts,c,0)
    dino_primary = torch.from_numpy(cache["primary"]).to(device)
    dino_flipped = torch.from_numpy(cache["flipped"]).to(device)
    exposure = np.zeros(4796,np.int64)
    flip_exposure = np.zeros(4796,np.int64)
    curves,receipts,gradient_audit,class_rows = [],[],[],[]
    total_steps = total_L = 0
    min_gradient = {k:float("inf") for k in ("context","probability","head","adapter_linear","residual")}
    zero_replay = None
    q_updated = False
    first_Q_gradient_step = first_Q_weight_gradient_step = first_gate_gradient_step = first_b_gradient_step = None
    gate_after_Q_nonzero_steps = 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    matched_fields = ("epoch","step","global_step","images","L_images","flipped_secondary_images","indices_sha256",
        "view_seeds_sha256","primary_pixels_sha256","secondary_pixels_sha256","flip_mask_sha256",
        "DINO_actual_two_view_features_sha256","rng_before_sha256","rng_after_sha256")
    reference_stream = (ROOT/c["reference_B"]["run"]/"B/batch_receipts.csv").open(newline="",encoding="utf-8") if reference else None
    reader = csv.DictReader(reference_stream) if reference_stream else None
    try:
        with (directory/"batch_receipts.csv").open("x",newline="",encoding="utf-8") as stream:
            writer = None
            for epoch in range(1,21):
                start_epoch = time.perf_counter()
                require(sha(ROOT/c["reference_B"]["run"]/"TRAIN_DINO_views.npz") == cache_audit["cache_sha256"]
                        and sha(ROOT/c["reference_B"]["run"]/"TRAIN_schedule.npz") == schedule_audit["sha256"],"frozen cache/schedule changed")
                loader = training_loader(dataset,schedule[epoch-1],epoch,c)
                digest = hashlib.sha256()
                seen = np.zeros(4796,np.int64)
                losses = Counter()
                l_seen = batches = flipped_count = 0
                first_views = None
                for step,batch in enumerate(loader,1):
                    indices = batch["index"].numpy()
                    n = len(indices)
                    np.testing.assert_array_equal(indices,schedule[epoch-1][(step-1)*64:(step-1)*64+n])
                    seeds = batch["view_seeds"].numpy()
                    np.testing.assert_array_equal(seeds,np.asarray(
                        [[view_seed(0,epoch,int(i),v,c) for v in (0,1)] for i in indices],dtype=np.int64))
                    np.testing.assert_array_equal(batch["y"].numpy(),labels[indices])
                    np.testing.assert_array_equal(batch["L"].numpy(),permission[indices])
                    digest.update(indices.tobytes())
                    digest.update(seeds.tobytes())
                    pixels = dict(primary=tensor_sha(batch["primary"]),secondary=tensor_sha(batch["secondary"]))
                    if step == 1:
                        first_views = pixels
                        require(first_views == historical["data_receipts"][epoch-1]["first_batch_tensor_sha256"],
                                "pixel stream differs from authentic F0")
                    flips = flip_mask(batch,c)
                    before_rng = rng_sha(device)
                    idx = torch.from_numpy(indices).to(device)
                    flags = flips.to(device)
                    hD = torch.cat((dino_primary[idx],
                        torch.where(flags[:,None],dino_flipped[idx],dino_primary[idx])),0)
                    require(not hD.requires_grad,"frozen cached DINO features must not be trainable")
                    images = torch.cat((batch["primary"],batch["secondary"]),0).to(device)
                    y,legal,targets = batch["y"].to(device),batch["L"].to(device),batch["c"].to(device)
                    require(torch.isnan(targets[~legal]).all(),"TRAIN-U concept GT supplied")
                    assert_frozen(model)
                    assert_frozen_modes(teacher,teacher=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        teacher_p,teacher_z,teacher_logits = native_forward(teacher,images)
                    outputs = model(images,hD)
                    p,z,logits = outputs["p"],outputs["z"],outputs["logits"]
                    require(all(outputs[k].requires_grad and torch.isfinite(outputs[k]).all()
                                for k in ("p","z","logits","positive","negative","residual","fused")),
                            "invalid/detached native adapter path")
                    require(outputs["slots_recomputed"] == 112 and not outputs["u"].requires_grad
                            and not outputs["base_p"].requires_grad,"invalid final concepts/conditioning")
                    if epoch == 1 and step == 1:
                        if arm == "D":
                            condition_gradient, = torch.autograd.grad(outputs["g"].sum(),outputs["fused"],
                                retain_graph=True,allow_unused=True)
                            require(condition_gradient is None,"gate condition leaked a gradient into hB")
                        with torch.no_grad():
                            reference_B_outputs = model.forward_B_architecture(images,hD)
                            for key in ("p","z","logits"):
                                torch.testing.assert_close(outputs[key],reference_B_outputs[key],atol=0,rtol=0)
                            require((outputs["g"] == 1).all(),"initial gates are not1")
                            torch.testing.assert_close(p,teacher_p,atol=0,rtol=0)
                            torch.testing.assert_close(z,teacher_z,atol=0,rtol=0)
                            torch.testing.assert_close(logits,teacher_logits,atol=0,rtol=0)
                            require((outputs["residual"] == 0).all(),"initial residual must be exactly zero")
                            require(torch.equal(logits.argmax(1),teacher_logits.argmax(1)),"zero adapter changes C0 predictions")
                            original_error = check_original_path(teacher,images,(teacher_p,teacher_z,teacher_logits),c)
                            zero_replay = dict(status="PASS",TRAIN_views=len(images),
                                max_abs_logit_error=float((logits-teacher_logits).abs().max()),
                                C0_original_forward_error=original_error,all_top1_equal=True,p_z_logits_exact_elementwise_equal=True,
                                all_original_weights_identical=True,residual_exactly_zero=True,
                                initial_B_architecture_p_z_logits_exact=True,gate_condition_detached=True,VAL_opened=False)
                    loss,terms,normalized = base_objective(p,logits,teacher_logits,y,targets,legal,torch.ones(n,device=device),c)
                    require(torch.equal(normalized,torch.ones_like(normalized)) and torch.isfinite(loss),
                            "not unweighted fixed F0 objective")
                    if step == 1 and bool(legal.any()):
                        bce = F.binary_cross_entropy(p[:n][legal],targets[legal])
                        gp, = torch.autograd.grad(bce,p,retain_graph=True)
                        require((gp[n:] == 0).all() and (gp[:n][~legal] == 0).all(),"concept BCE permission leaked")
                        require(all(param.grad is None for _,param in named),"permission audit contaminated Adam")
                    for key in ("p","z","positive","negative","residual","fused"):
                        outputs[key].retain_grad()
                    loss.backward()
                    norms = gradient_norms(named)
                    for key in ("p","z","positive","negative","residual","fused"):
                        require(outputs[key].grad is not None and torch.isfinite(outputs[key].grad).all(),
                                "native/adapter intermediate missing gradient: "+key)
                    residual_gradient = float(outputs["residual"].grad.norm())
                    require(residual_gradient > 0 and all(norms[k] > 0 for k in ("context","probability","head","adapter_linear")),
                            "adapter/native loss path has zero effective gradient")
                    require(all(param.grad is None for name,param in model.core.named_parameters()
                                if not name.startswith(NATIVE_PREFIXES)),"frozen backbone/fc/spatial got gradient")
                    assert_frozen(model)
                    assert_frozen_modes(teacher,teacher=True)
                    q_was_updated = q_updated
                    if norms["Q"] > 0 and first_Q_gradient_step is None:
                        first_Q_gradient_step = total_steps+1
                    if norms["Q_weight"] > 0 and first_Q_weight_gradient_step is None:
                        first_Q_weight_gradient_step = total_steps+1
                    if arm == "D":
                        if total_steps == 0:
                            require(norms["gate_a"] == 0 and norms["gate_b"] == 0,"gate gradient must be0 while Q=0")
                        if q_was_updated and (norms["gate_a"] > 0 or norms["gate_b"] > 0):
                            gate_after_Q_nonzero_steps += 1
                            if first_gate_gradient_step is None:
                                first_gate_gradient_step = total_steps+1
                        if q_was_updated and norms["gate_b"] > 0 and first_b_gradient_step is None:
                            first_b_gradient_step = total_steps+1
                    optimizer.step()
                    if not q_updated:
                        q_updated = bool((model.Q.weight != 0).any() or (model.Q.bias != 0).any())
                    require(all(torch.isfinite(param).all() for _,param in named),"nonfinite Adam parameters")
                    for key in ("context","probability","head","adapter_linear"):
                        min_gradient[key] = min(min_gradient[key],norms[key])
                    min_gradient["residual"] = min(min_gradient["residual"],residual_gradient)
                    total_steps += 1
                    batches += 1
                    l_seen += int(legal.sum())
                    total_L += int(legal.sum())
                    flipped_count += int(flips.sum())
                    seen[indices] += 1
                    exposure[indices] += 1
                    flip_exposure[indices] += flips.numpy().astype(np.int64)
                    scalars = dict(**terms,loss=float(loss.detach()),**{k+"_gradient":v for k,v in norms.items()},
                        residual_gradient=residual_gradient,p_gradient=float(p.grad.norm()),z_gradient=float(z.grad.norm()),
                        positive_context_gradient=float(outputs["positive"].grad.norm()),
                        negative_context_gradient=float(outputs["negative"].grad.norm()),
                        gate_mean=float(outputs["g"].detach().mean()),gate_std_within_batch=float(outputs["g"].detach().std(unbiased=False)),
                        gate_min=float(outputs["g"].detach().min()),gate_max=float(outputs["g"].detach().max()))
                    for key,value in scalars.items():
                        losses[key] += value*n
                    record = dict(arm=arm,epoch=epoch,step=step,global_step=total_steps,images=n,L_images=int(legal.sum()),
                        primary_BCE_images=int(legal.sum()),secondary_BCE_images=0,flipped_secondary_images=int(flips.sum()),
                        indices_sha256=array_sha(indices),view_seeds_sha256=array_sha(seeds),
                        primary_pixels_sha256=pixels["primary"],secondary_pixels_sha256=pixels["secondary"],
                        flip_mask_sha256=tensor_sha(flips),DINO_actual_two_view_features_sha256=tensor_sha(hD),
                        rng_before_sha256=before_rng,rng_after_sha256=rng_sha(device),
                        native_lr=optimizer.param_groups[0]["lr"],head_lr=optimizer.param_groups[1]["lr"],
                        adapter_lr=optimizer.param_groups[2]["lr"],**scalars)
                    if reader is not None:
                        expected = next(reader,None)
                        require(expected is not None and all(str(record[k]) == expected[k] for k in matched_fields),
                                "C/D data, actual views, cached features or RNG differ from successful B")
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    if step == 1:
                        gradient_audit.append(dict(epoch=epoch,step=step,groups=norms,residual_gradient=residual_gradient,
                            p_gradient=scalars["p_gradient"],z_gradient=scalars["z_gradient"],
                            first_step_zero_LayerNorm_gradient_expected=epoch == 1,
                            backbone_fc_spatial_gradients_absent=True,gate_zero_gradient_expected_while_Q_zero=(epoch == 1),
                            Q_already_updated_before_batch=q_was_updated))
                    if step%10 == 0 or step == len(loader):
                        stream.flush()
                        print(arm,"epoch",epoch,"/20 step",step,"/75 F0loss",round(scalars["loss"],6),"VAL unopened",flush=True)
                    del outputs,images,hD,p,z,logits,loss,teacher_p,teacher_z,teacher_logits,normalized
                require(batches == 75 and total_steps == epoch*75 and l_seen == 600 and np.all(seen == 1)
                        and np.all(exposure == epoch),"F0 TRAIN budget mismatch")
                receipt = dict(epoch=epoch,sample_and_seed_sha256=digest.hexdigest(),first_batch_tensor_sha256=first_views,
                    physical_images=4796,view_images=9592,concept_L_images=600,primary_BCE_images=600,
                    secondary_BCE_images=0,optimizer_steps=75,classes_seen=200)
                require(receipt == historical["data_receipts"][epoch-1],"not original F0 samples/views/budget")
                if reference:
                    require(receipt == reference["data_receipts"][epoch-1],"new arm epoch receipts differ from successful B")
                receipts.append(receipt)
                verify_state(model.core,original,frozen_only=True)
                verify_state(teacher,original)
                for cls in range(200):
                    selected = labels == cls
                    class_rows.append(dict(arm=arm,epoch=epoch,class_id=cls,images=int(selected.sum()),
                        concept_L_images=int((selected & permission).sum()),
                        cumulative_secondary_flips=int(flip_exposure[selected].sum())))
                torch.cuda.synchronize(device)
                curve = dict(arm=arm,epoch=epoch,optimizer_updates=total_steps,images=4796,views=9592,
                    concept_L_images=600,flipped_secondary_images=flipped_count,seconds=time.perf_counter()-start_epoch,
                    **{k:v/4796 for k,v in losses.items()})
                curves.append(curve)
                curve["mean_batch_gate_min"] = curve.pop("gate_min")
                curve["mean_batch_gate_max"] = curve.pop("gate_max")
                curve["mean_batch_gate_std"] = curve.pop("gate_std_within_batch")
                json_new(directory/("epoch%02d_receipt.json"%epoch),dict(data=receipt,metrics=curve,
                    frozen_backbone_fc_BN_and_unused_modules_bitwise_unchanged=True,
                    C0_teacher_bitwise_unchanged=True,VAL_opened=False,TEST_opened=False))
                print(arm,"EPOCH_COMPLETE",epoch,"updates",total_steps,flush=True)
        if reader is not None:
            require(next(reader,None) is None,"reference has extra batches")
    finally:
        if reference_stream:
            reference_stream.close()
    require(total_steps == 1500 and total_L == 12000 and np.all(exposure == 20),"final budget mismatch")
    adam_steps = [int(optimizer.state[p]["step"].item()) for _,p in named]
    require(set(adam_steps) == {1500} and len(optimizer.state) == len(named),"Adam per-parameter updates differ")
    verify_state(model.core,original,frozen_only=True)
    verify_state(teacher,original)
    require(state_sha(model.adapter.state_dict()) != adapter_initial_sha,"preserved early B adapter never updated")
    require(q_updated and first_Q_weight_gradient_step is not None and (model.Q.weight != 0).any(),
            "Q matrix did not receive an effective gradient/update")
    fixed_gate_audit = analyse_fixed_TRAIN_gates(model,rows,cache,c,directory,device)
    csv_new(directory/"epoch_curves.csv",curves)
    csv_new(directory/"TRAIN_200_class_exposures.csv",class_rows)
    json_new(directory/"gradient_and_freeze_audit.json",dict(probes=gradient_audit,min_gradient=min_gradient,
        gate_zero_gradient_at_step1_expected_because_Q_zero=True,
        Q_has_updated=q_updated,first_nonzero_Q_gradient_step=first_Q_gradient_step,
        first_nonzero_Q_weight_gradient_step=first_Q_weight_gradient_step,
        first_nonzero_gate_gradient_after_Q_step=first_gate_gradient_step,first_nonzero_b_gradient_after_Q_step=first_b_gradient_step,
        gate_after_Q_nonzero_steps=gate_after_Q_nonzero_steps,
        frozen_backbone_fc_BN_and_unused_modules_bitwise_unchanged=True,C0_teacher_bitwise_unchanged=True,
        no_DINO_encoder_or_probe_in_optimizer=True,TRAIN_U_concept_GT_used=0))
    npz_new(directory/"image_exposure_counts.npz",image_ids=np.asarray([r["image_id"] for r in rows]),
        counts=exposure,secondary_flip_counts=flip_exposure,concept_L=permission)
    json_new(directory/"zero_adapter_C0_replay.json",zero_replay)
    checkpoint = directory/"model_epoch20.pt"
    torch_new(checkpoint,dict(state_dict={k:v.detach().cpu().clone() for k,v in model.core.state_dict().items()},
        adapter_state_dict={k:v.detach().cpu().clone() for k,v in model.adapter.state_dict().items()},
        Q_state_dict={k:v.detach().cpu().clone() for k,v in model.Q.state_dict().items()},
        gate_state_dict={k:v.detach().cpu().clone() for k,v in model.gates.state_dict().items()},
        protocol=PROTOCOL,seed=0,arm=arm,epoch=20,global_step=1500,adapter_config=c["adapter"],Q_config=c["late_residual"],gate_config=c["gating"],
        fusion_interface="preserved_B_early_fusion_then_full768x1000_Q_before_all_contexts",initial_checkpoint_sha256=source["checkpoint_sha256"],
        cache_sha256=cache_audit["cache_sha256"],schedule_sha256=schedule_audit["sha256"],
        training_source_sha256=read_json(output/"RUN.json")["training_source_sha256"]))
    torch.cuda.synchronize(device)
    audit = dict(status="COMPLETE",protocol=PROTOCOL,arm=arm,epoch=20,optimizer_updates=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"],initial_state_sha256=state_sha(original),
        adapter_initial_sha256=adapter_initial_sha,native_scope_sha256=native_scope_sha,scope_sha256=scope_sha,
        trainable_count=sum(p.numel() for _,p in named),adapter_trainable_count=c["parameter_counts"][arm+"_total_new"],
        physical_image_exposures=int(exposure.sum()),view_exposures=int(exposure.sum())*2,
        legal_L_BCE_exposures=total_L,legal_L_BCE_elements=total_L*112,TRAIN_U_concept_GT_used=0,
        cache_sha256=cache_audit["cache_sha256"],schedule_sha256=schedule_audit["sha256"],
        checkpoint_sha256=sha(checkpoint),batch_receipts_sha256=sha(directory/"batch_receipts.csv"),
        data_receipts=receipts,all_BN_eval=True,backbone_fc_BN_bitwise_unchanged=True,
        frozen_C0_teacher_bitwise_unchanged=True,DINO_logits_used=False,additional_losses=[],
        all_batches_matched_to_successful_B=True,parameter_counts=parameter_report(model),
        Q_has_updated=q_updated,first_nonzero_Q_gradient_step=first_Q_gradient_step,
        first_nonzero_Q_weight_gradient_step=first_Q_weight_gradient_step,
        gate_after_Q_nonzero_steps=gate_after_Q_nonzero_steps,
        first_nonzero_gate_gradient_after_Q_step=first_gate_gradient_step,
        first_nonzero_b_gradient_after_Q_step=first_b_gradient_step,
        fixed_final_TRAIN_gate_audit=fixed_gate_audit,additional_read_only_TRAIN_image_forwards=4796,
        fixed_TRAIN_gate_audit_sha256=sha(directory/"fixed_TRAIN_gate_audit.json"),
        final_TRAIN_gate_by_concept_sha256=sha(directory/"final_TRAIN_gate_by_concept.csv"),
        read_only_base_context_passes_per_image=1,final_fused_context_passes_per_image=1,
        Q_final_weight_norm=float(model.Q.weight.detach().double().norm()),
        Q_final_bias_norm=float(model.Q.bias.detach().double().norm()),
        Q_final_nonzero_weights=int((model.Q.weight.detach() != 0).sum()),Q_rank_upper_bound=768,
        VAL_opened=False,TEST_opened=False,seconds=time.perf_counter()-started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
    json_new(directory/"training_audit.json",audit)
    del model,optimizer,named,dino_primary,dino_flipped
    torch.cuda.empty_cache()
    return audit


def finish_gate(output,c,cache_sha,schedule_sha):
    audits = [completed_arm(output,c,arm,cache_sha,schedule_sha) for arm in c["arms"]]
    if any(a is None for a in audits):
        return False
    for key in ("initial_state_sha256","native_scope_sha256","epoch","optimizer_updates","physical_image_exposures",
                "view_exposures","legal_L_BCE_exposures","legal_L_BCE_elements","cache_sha256","schedule_sha256","data_receipts"):
        require(audits[0][key] == audits[1][key],"C/D matched budget failed: "+key)
    for a in audits:
        require(a["adapter_trainable_count"] == c["parameter_counts"][a["arm"]+"_total_new"]
                and a["all_batches_matched_to_successful_B"],"parameter/input audit failed")
    gate = dict(status="ALL_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,
        checkpoint_sha256={a["arm"]:a["checkpoint_sha256"] for a in audits},
        training_audit_sha256={a["arm"]:sha(output/a["arm"]/"training_audit.json") for a in audits},
        cache_sha256=cache_sha,schedule_sha256=schedule_sha,all_views_features_rng_and_update_budgets_match_B=True,
        new_module_parameters={arm:c["parameter_counts"][arm+"_total_new"] for arm in c["arms"]},
        D_minus_C_gate_parameters=224,
        exact_adapter_parameter_equality=False,B_checkpoint_sha256=c["reference_B"]["checkpoint_sha256"],
        VAL_opened_by_training=False,TEST_opened=False)
    path = output/"ALL_TRAINING_COMPLETE.json"
    if path.exists():
        require(read_json(path) == gate,"completion gate changed")
    else:
        json_new(path,gate)
    return True


def execute(output,c,source,device_name,selected):
    import torch
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import verify_state
    guard = Guard(c,source,output)
    rows,labels,permission,concepts,_ = load_train(c,source,guard,output)
    cache,cache_audit = load_feature_cache(output,c,rows,labels)
    schedule,schedule_audit = schedule_plan(output,c)
    device = runtime(device_name)
    env = environment(device)
    require(env == cache_audit["environment"] == read_json(ROOT/c["reference_B"]["run"]/"student_environment.json"),
            "cache/current/B environment changed")
    path = output/"student_environment.json"
    if path.exists():
        require(read_json(path) == env,"C/D environment mismatch")
    else:
        json_new(path,env)
    teacher,original = restore_clean(c,source,0,device)
    for arm in (c["arms"] if selected == "all" else [selected]):
        saved = completed_arm(output,c,arm,cache_audit["cache_sha256"],schedule_audit["sha256"])
        if saved:
            print("REUSE_COMPLETE",arm,"additional_optimizer_updates=0",flush=True)
            continue
        reference = reference_B_audit(c)
        train_arm(arm,c,source,output,rows,labels,permission,concepts,cache,cache_audit,schedule,schedule_audit,
                  teacher,original,device,reference)
    verify_state(teacher,original)
    require(training_sources(sources()) == read_json(output/"RUN.json")["training_source_sha256"],
            "source/config changed during training")
    guard.clean()
    done = finish_gate(output,c,cache_audit["cache_sha256"],schedule_audit["sha256"])
    print("ALL_TRAINING_COMPLETE" if done else "SELECTED_ARM_COMPLETE",output,"VAL unopened",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--arm",choices=("all","C","D"),default="all")
    parser.add_argument("--run-tag")
    parser.add_argument("--prepare-only",action="store_true",help="owner-run TRAIN identity/cache preparation only; no model loading")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source = config()
        init_run(output,c)
        if args.prepare_only:
            guard = Guard(c,source,output)
            rows,labels,_,_,_ = load_train(c,source,guard,output)
            _,cache_audit = load_feature_cache(output,c,rows,labels)
            _,schedule_audit = schedule_plan(output,c)
            reference_B_audit(c)
            guard.clean()
            print("PREPARED_TRAIN_ONLY",output,"new_DINO_forwards=0 optimizer_steps=0 VAL unopened",flush=True)
        else:
            execute(output,c,source,args.device,args.arm)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_training_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),no_partial_resume=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

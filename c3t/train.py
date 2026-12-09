"""Owner-executed C/D fixed training. No assistant execution. No model or base-loss changes."""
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
    existing_inputs,attributes,flip_mask,make_student,assert_frozen,gradient_norms,
    extra_loss,diagnostics,derivative_and_route_gate,magnitude_probe)


def completed_arm(output,c,plan,arm,cache_sha,schedule_sha,attribute_sha):
    directory = output/arm
    if not directory.exists():
        return None
    require((directory/"training_audit.json").is_file(),"partial arm cannot resume/overwrite: "+arm)
    record = read_json(directory/"training_audit.json")
    require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL and record["arm"]==arm
        and record["epoch"]==20 and record["optimizer_updates"]==1500
        and record["cache_sha256"]==cache_sha and record["schedule_sha256"]==schedule_sha
        and record["attributes_sha256"]==attribute_sha and record["additional_losses"]==[plan[arm]]
        and record["initial_checkpoint_sha256"]==c["seed_sources"]["0"]["checkpoint_sha256"]
        and sha(directory/"model_epoch20.pt")==record["checkpoint_sha256"]
        and sha(directory/"batch_receipts.csv")==record["batch_receipts_sha256"],"completed arm identity/budget changed")
    return record


def train_arm(arm,c,source,output,rows,labels,permission,concepts,cache,cache_audit,
              schedule,schedule_audit,teacher,original,device,reference,plan,attribute,attribute_meta):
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
    model,initial = make_student(c,source,"B",device)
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
                  lr=c["adapter_lr"] if name.startswith("adapter.") else c["head_lr"] if name.startswith("core.c2y_model.")
                  else c["native_lr"]) for name,p in named]
    scope_sha = hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()
    adapter_initial_sha = state_sha(model.adapter.state_dict())
    optimizer = torch.optim.Adam([
        dict(params=[p for name,p in named if name.startswith("core.") and not name.startswith("core.c2y_model.")],
             lr=c["native_lr"],name="original_native_context_probability"),
        dict(params=[p for name,p in named if name.startswith("core.c2y_model.")],lr=c["head_lr"],name="original_c2y"),
        dict(params=list(model.adapter.parameters()),lr=c["adapter_lr"],name="residual_adapter_and_LayerNorm")],
        betas=tuple(c["betas"]),eps=c["eps"],weight_decay=c["weight_decay"])
    json_new(directory/"initialization_and_scope.json",dict(arm=arm,name={"C":"EXTRA_ORDINARY_CONCEPT_BCE","D":"C3T"}[arm],seed=0,
        original_checkpoint_sha256=source["checkpoint_sha256"],original_state_sha256=state_sha(initial),
        adapter_initial_state_sha256=adapter_initial_sha,native_scope_sha256=native_scope_sha,
        trainable_scope=scope,scope_sha256=scope_sha,adapter_trainable_parameters=395264,
        fusion_interface=c["fusion_interface"],all_original_weights_preserved_at_initialization=True,
        DINO_logits_or_probe_used=False,base_F0_objective_unchanged=True,
        additional_loss=plan[arm],extra_weight=plan["extra_weight"],attributes_sha256=attribute_meta["attributes_sha256"]))
    dataset = TrainViews(rows,labels,permission,concepts,c,0)
    dino_primary = torch.from_numpy(cache["primary"]).to(device)
    dino_flipped = torch.from_numpy(cache["flipped"]).to(device)
    exposure = np.zeros(4796,np.int64)
    flip_exposure = np.zeros(4796,np.int64)
    curves,receipts,gradient_audit,class_rows = [],[],[],[]
    magnitude_rows,route_rows,coverage_rows = [],[],[]
    eligible_counts = np.zeros((4796,112),np.int32)
    pair_images,pair_slots = np.zeros((200,200),np.int64),np.zeros((200,200),np.int64)
    positive_counts,negative_counts = np.zeros(112,np.int64),np.zeros(112,np.int64)
    route_active_checked = False
    active_batches = 0
    auxiliary_slot_total = 0
    origin = ROOT/plan["reference_B"]["run"]
    require(native_scope_sha == reference["native_scope_sha256"] and scope_sha == reference["scope_sha256"]
            and adapter_initial_sha == reference["adapter_initial_sha256"],"not original B initialization/scope")
    attr_gpu = {k:torch.from_numpy(v).to(device) for k,v in attribute.items()}
    total_steps = total_L = 0
    min_gradient = {k:float("inf") for k in ("context","probability","head","adapter_linear","residual")}
    zero_replay = None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    matched_fields = ("epoch","step","global_step","images","L_images","flipped_secondary_images","indices_sha256",
        "view_seeds_sha256","primary_pixels_sha256","secondary_pixels_sha256","flip_mask_sha256",
        "DINO_actual_two_view_features_sha256","rng_before_sha256","rng_after_sha256")
    reference_stream = (origin/"B/batch_receipts.csv").open(newline="",encoding="utf-8")
    reader = csv.DictReader(reference_stream)
    try:
        with (directory/"batch_receipts.csv").open("x",newline="",encoding="utf-8") as stream:
            writer = None
            for epoch in range(1,21):
                start_epoch = time.perf_counter()
                require(sha(origin/"TRAIN_DINO_views.npz") == cache_audit["cache_sha256"]
                        and sha(origin/"TRAIN_schedule.npz") == schedule_audit["sha256"],"frozen cache/schedule changed")
                loader = training_loader(dataset,schedule[epoch-1],epoch,c)
                digest = hashlib.sha256()
                seen = np.zeros(4796,np.int64)
                losses = Counter()
                extra_aggregate = Counter()
                for field in ("q_mean","q_abs_mean","signed_q_mean","aligned_fraction","selected_difference_norm_mean",
                              "selected_weight_difference_norm_mean"):
                    extra_aggregate[field+"_slot_sum"] = 0.
                eligible_at_start = eligible_counts.copy()
                positive_at_start,negative_at_start = positive_counts.copy(),negative_counts.copy()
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
                    if epoch == 1 and step == 1:
                        with torch.no_grad():
                            torch.testing.assert_close(p,teacher_p,atol=c["replay_p_atol"],rtol=0)
                            torch.testing.assert_close(z,teacher_z,atol=1e-5,rtol=1e-5)
                            torch.testing.assert_close(logits,teacher_logits,atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
                            require(torch.equal(logits.argmax(1),teacher_logits.argmax(1)),"zero adapter changes C0 predictions")
                            original_error = check_original_path(teacher,images,(teacher_p,teacher_z,teacher_logits),c)
                            zero_replay = dict(status="PASS",TRAIN_views=len(images),
                                max_abs_logit_error=float((logits-teacher_logits).abs().max()),
                                C0_original_forward_error=original_error,all_top1_equal=True,VAL_opened=False)
                    loss,terms,normalized = base_objective(p,logits,teacher_logits,y,targets,legal,torch.ones(n,device=device),c)
                    require(torch.equal(normalized,torch.ones_like(normalized)) and torch.isfinite(loss),
                            "not unweighted fixed F0 objective")
                    if step == 1 and bool(legal.any()):
                        bce = F.binary_cross_entropy(p[:n][legal],targets[legal])
                        gp, = torch.autograd.grad(bce,p,retain_graph=True)
                        require((gp[n:] == 0).all() and (gp[:n][~legal] == 0).all(),"concept BCE permission leaked")
                        require(all(param.grad is None for _,param in named),"permission audit contaminated Adam")
                    extra,bundle = extra_loss(arm,model,outputs,y,targets,legal,attr_gpu)
                    diagnostic = diagnostics(outputs,bundle,n)
                    mask = bundle["mask"].detach().cpu().numpy()
                    signs = bundle["t"].detach().cpu().numpy()
                    rival = bundle["rival"].detach().cpu().numpy()
                    if epoch==1 and step==1 or bool(mask.any()) and not route_active_checked:
                        route = derivative_and_route_gate(model,outputs,y,bundle,named)
                        route_rows.append(dict(epoch=epoch,step=step,**route))
                        route_active_checked = route_active_checked or bool(mask.any())
                    if step==1:
                        magnitude_rows.append(dict(epoch=epoch,step=step,eligible_C3T_slots=int(mask.sum()),
                            extra_BCE_slots=int(legal.sum())*112,
                            **magnitude_probe(arm,loss,extra,outputs,legal,named,plan["extra_weight"])))
                    # One optimizer update, original base loss unchanged; exact requested mean reductions.
                    loss = loss+plan["extra_weight"]*extra
                    chosen_slots = int(legal.sum())*112 if arm=="C" else int(mask.sum())
                    auxiliary_slot_total += chosen_slots
                    active_batches += int(bool(mask.any()))
                    eligible_counts[indices] += mask.astype(np.int32)
                    positive_counts += (mask&(signs==1)).sum(0)
                    negative_counts += (mask&(signs==-1)).sum(0)
                    localL = legal.detach().cpu().numpy()
                    np.add.at(pair_images,(labels[indices][localL],rival[localL]),1)
                    np.add.at(pair_slots,(labels[indices][localL],rival[localL]),mask.sum(1)[localL])
                    extra_aggregate["chosen_slots"] += chosen_slots
                    extra_aggregate["loss_slot_sum"] += float(extra.detach())*chosen_slots
                    extra_aggregate["eligible_slots"] += int(mask.sum())
                    extra_aggregate["cosine_defined_slots"] += diagnostic["cosine_defined_slots"]
                    if diagnostic["signed_cosine_mean"] is not None:
                        extra_aggregate["signed_cosine_cos_sum"] += diagnostic["signed_cosine_mean"]*diagnostic["cosine_defined_slots"]
                    for name,value in diagnostic.items():
                        if value is None:
                            continue
                        if name.endswith("_norm_max"):
                            extra_aggregate[name] = max(extra_aggregate[name],value)
                        elif name.endswith("_norm_mean") and not name.startswith("selected_"):
                            extra_aggregate[name+"_image_sum"] += value*n
                        elif name in ("q_mean","q_abs_mean","signed_q_mean","aligned_fraction",
                                      "selected_difference_norm_mean","selected_weight_difference_norm_mean"):
                            extra_aggregate[name+"_slot_sum"] += value*int(mask.sum())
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
                    optimizer.step()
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
                        negative_context_gradient=float(outputs["negative"].grad.norm()))
                    for key,value in scalars.items():
                        losses[key] += value*n
                    record = dict(arm=arm,epoch=epoch,step=step,global_step=total_steps,images=n,L_images=int(legal.sum()),
                        primary_BCE_images=int(legal.sum()),secondary_BCE_images=0,flipped_secondary_images=int(flips.sum()),
                        indices_sha256=array_sha(indices),view_seeds_sha256=array_sha(seeds),
                        primary_pixels_sha256=pixels["primary"],secondary_pixels_sha256=pixels["secondary"],
                        flip_mask_sha256=tensor_sha(flips),DINO_actual_two_view_features_sha256=tensor_sha(hD),
                        rng_before_sha256=before_rng,rng_after_sha256=rng_sha(device),
                        native_lr=optimizer.param_groups[0]["lr"],head_lr=optimizer.param_groups[1]["lr"],
                        adapter_lr=optimizer.param_groups[2]["lr"],**scalars,
                        chosen_auxiliary_slots=chosen_slots,chosen_auxiliary_loss=float(extra.detach()),
                        C3T_potential_loss=float(bundle["c3t"].detach()),extra_BCE_loss=float(bundle["bce"].detach()),
                        **diagnostic)
                    if reader is not None:
                        expected = next(reader,None)
                        require(expected is not None and all(str(record[k]) == expected[k] for k in matched_fields),
                                "C/D data/views/features/RNG differ from existing B")
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    if step == 1:
                        gradient_audit.append(dict(epoch=epoch,step=step,groups=norms,residual_gradient=residual_gradient,
                            p_gradient=scalars["p_gradient"],z_gradient=scalars["z_gradient"],
                            first_step_zero_LayerNorm_gradient_expected=epoch == 1,
                            backbone_fc_spatial_gradients_absent=True))
                    if step%10 == 0 or step == len(loader):
                        stream.flush()
                        print(arm,"epoch",epoch,"/20 step",step,"/75 F0loss",round(scalars["loss"],6),"VAL unopened",flush=True)
                    del outputs,images,hD,p,z,logits,loss,teacher_p,teacher_z,teacher_logits,normalized,extra,bundle
                require(batches == 75 and total_steps == epoch*75 and l_seen == 600 and np.all(seen == 1)
                        and np.all(exposure == epoch),"F0 TRAIN budget mismatch")
                receipt = dict(epoch=epoch,sample_and_seed_sha256=digest.hexdigest(),first_batch_tensor_sha256=first_views,
                    physical_images=4796,view_images=9592,concept_L_images=600,primary_BCE_images=600,
                    secondary_BCE_images=0,optimizer_steps=75,classes_seen=200)
                require(receipt == historical["data_receipts"][epoch-1],"not original F0 samples/views/budget")
                if reference:
                    require(receipt == reference["data_receipts"][epoch-1],"C/D epoch receipt differs from existing B")
                receipts.append(receipt)
                verify_state(model.core,original,frozen_only=True)
                verify_state(teacher,original)
                epoch_eligible_delta = eligible_counts-eligible_at_start
                for cls in range(200):
                    selected = labels == cls
                    class_rows.append(dict(arm=arm,epoch=epoch,class_id=cls,images=int(selected.sum()),
                        concept_L_images=int((selected & permission).sum()),
                        cumulative_secondary_flips=int(flip_exposure[selected].sum())))
                    selected_eligible = epoch_eligible_delta[selected]
                    coverage_rows.append(dict(arm=arm,epoch=epoch,class_id=cls,legal_L_images=3,
                        eligible_L_images=int((selected_eligible.sum(1)>0).sum()),
                        eligible_C3T_slots=int(selected_eligible.sum()),
                        chosen_auxiliary_slots=3*112 if arm=="C" else int(selected_eligible.sum())))
                torch.cuda.synchronize(device)
                curve = dict(arm=arm,epoch=epoch,optimizer_updates=total_steps,images=4796,views=9592,
                    concept_L_images=600,flipped_secondary_images=flipped_count,seconds=time.perf_counter()-start_epoch,
                    **{k:v/4796 for k,v in losses.items()},
                    auxiliary_slots=int(extra_aggregate["chosen_slots"]),
                    eligible_C3T_slots=int(extra_aggregate["eligible_slots"]),
                    cosine_defined_slots=int(extra_aggregate["cosine_defined_slots"]),
                    signed_cosine_mean=extra_aggregate["signed_cosine_cos_sum"]/extra_aggregate["cosine_defined_slots"]
                        if extra_aggregate["cosine_defined_slots"] else None,
                    extra_element_weighted_mean=extra_aggregate["loss_slot_sum"]/extra_aggregate["chosen_slots"]
                        if extra_aggregate["chosen_slots"] else None,
                    **{k.removesuffix("_image_sum"):v/4796 for k,v in extra_aggregate.items() if k.endswith("_image_sum")},
                    **{k.removesuffix("_slot_sum"):v/extra_aggregate["eligible_slots"] if extra_aggregate["eligible_slots"]
                       else None for k,v in extra_aggregate.items() if k.endswith("_slot_sum") and k!="loss_slot_sum"},
                    **{k:v for k,v in extra_aggregate.items() if k.endswith("_norm_max")})
                curves.append(curve)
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
    require(state_sha(model.adapter.state_dict()) != adapter_initial_sha,"adapter never updated")
    csv_new(directory/"epoch_curves.csv",curves)
    json_new(directory/"auxiliary_gradient_magnitudes.json",dict(probes=magnitude_rows,
        extra_weight=plan["extra_weight"],C_D_eligible_slot_counts_are_not_forced_equal=True))
    json_new(directory/"q_derivative_and_gradient_routes.json",dict(probes=route_rows,
        active_route_checked=route_active_checked,C3T_active_batches=active_batches))
    csv_new(directory/"TRAIN_actual_class_supervision.csv",coverage_rows)
    csv_new(directory/"TRAIN_actual_concept_supervision.csv",(
        dict(concept_index=k,potential_C3T_exposures=int(eligible_counts[:,k].sum()),
             positive_t=int(positive_counts[k]),negative_t=int(negative_counts[k]),
             used_by_C3T_loss=arm=="D") for k in range(112)))
    csv_new(directory/"TRAIN_actual_pair_supervision.csv",(
        dict(y=y,r=r,legal_L_image_exposures=int(pair_images[y,r]),eligible_slot_exposures=int(pair_slots[y,r]),
             used_by_C3T_loss=arm=="D") for y in range(200) for r in range(200) if y!=r))
    npz_new(directory/"TRAIN_actual_image_slot_supervision.npz",
        image_ids=np.asarray([r["image_id"] for r in rows]),labels=labels,legal_L=permission,
        potential_C3T_counts=eligible_counts)
    require(not eligible_counts[~permission].any(),"TRAIN-U got C3T supervision")
    csv_new(directory/"TRAIN_200_class_exposures.csv",class_rows)
    json_new(directory/"gradient_and_freeze_audit.json",dict(probes=gradient_audit,min_gradient=min_gradient,
        LayerNorm_first_step_zero_gradient_is_expected_from_zero_Linear=True,
        frozen_backbone_fc_BN_and_unused_modules_bitwise_unchanged=True,C0_teacher_bitwise_unchanged=True,
        no_DINO_encoder_or_probe_in_optimizer=True,TRAIN_U_concept_GT_used=0))
    npz_new(directory/"image_exposure_counts.npz",image_ids=np.asarray([r["image_id"] for r in rows]),
        counts=exposure,secondary_flip_counts=flip_exposure,concept_L=permission)
    json_new(directory/"zero_adapter_C0_replay.json",zero_replay)
    checkpoint = directory/"model_epoch20.pt"
    torch_new(checkpoint,dict(state_dict={k:v.detach().cpu().clone() for k,v in model.core.state_dict().items()},
        adapter_state_dict={k:v.detach().cpu().clone() for k,v in model.adapter.state_dict().items()},
        protocol=PROTOCOL,seed=0,arm=arm,epoch=20,global_step=1500,stagea_seed=0,finetune_seed=0,
        auxiliary_loss=plan[arm],attributes_sha256=attribute_meta["attributes_sha256"],adapter_config=c["adapter"],
        fusion_interface=c["fusion_interface"],initial_checkpoint_sha256=source["checkpoint_sha256"],
        cache_sha256=cache_audit["cache_sha256"],schedule_sha256=schedule_audit["sha256"],
        training_source_sha256=read_json(output/"RUN.json")["training_source_sha256"]))
    torch.cuda.synchronize(device)
    audit = dict(status="COMPLETE",protocol=PROTOCOL,arm=arm,epoch=20,optimizer_updates=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"],initial_state_sha256=state_sha(original),
        adapter_initial_sha256=adapter_initial_sha,native_scope_sha256=native_scope_sha,scope_sha256=scope_sha,
        trainable_count=sum(p.numel() for _,p in named),adapter_trainable_count=395264,
        physical_image_exposures=int(exposure.sum()),view_exposures=int(exposure.sum())*2,
        legal_L_BCE_exposures=total_L,legal_L_BCE_elements=total_L*112,TRAIN_U_concept_GT_used=0,
        cache_sha256=cache_audit["cache_sha256"],schedule_sha256=schedule_audit["sha256"],
        checkpoint_sha256=sha(checkpoint),batch_receipts_sha256=sha(directory/"batch_receipts.csv"),
        data_receipts=receipts,all_BN_eval=True,backbone_fc_BN_bitwise_unchanged=True,
        frozen_C0_teacher_bitwise_unchanged=True,DINO_logits_used=False,additional_losses=[plan[arm]],
        attributes_sha256=attribute_meta["attributes_sha256"],chosen_auxiliary_slots=auxiliary_slot_total,
        eligible_C3T_slot_exposures=int(eligible_counts.sum()),C3T_active_batches=active_batches,
        C3T_nonzero_context_gradient_observed=arm=="D" and (
            any(r["unscaled_C3T_group_norms"]["context"]>0 for r in route_rows) or
            any(r["extra_unscaled_group_norms"]["context"]>0 for r in magnitude_rows)),
        active_C3T_route_checked=route_active_checked,no_effective_C3T_supervision=not bool(eligible_counts.any()),
        VAL_opened=False,TEST_opened=False,seconds=time.perf_counter()-started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
    json_new(directory/"training_audit.json",audit)
    del model,optimizer,named,dino_primary,dino_flipped
    torch.cuda.empty_cache()
    return audit


def finish_gate(output,c,plan):
    pins = plan["reference_B"]
    attr = read_json(output/"TRAIN_ONLY_PREFLIGHT.json")
    audits = [completed_arm(output,c,plan,arm,pins["TRAIN_cache_sha256"],pins["schedule_sha256"],attr["attributes_sha256"])
              for arm in plan["arms"]]
    if any(a is None for a in audits):
        return False
    baseline = read_json(ROOT/pins["run"]/"B/training_audit.json")
    for key in ("initial_state_sha256","adapter_initial_sha256","native_scope_sha256","scope_sha256","trainable_count",
        "adapter_trainable_count","epoch","optimizer_updates","physical_image_exposures","view_exposures",
        "legal_L_BCE_exposures","legal_L_BCE_elements","cache_sha256","schedule_sha256","data_receipts"):
        require(audits[0][key]==audits[1][key]==baseline[key],"B/C/D base protocol mismatch: "+key)
    gate = dict(status="ALL_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,
        checkpoint_sha256={r["arm"]:r["checkpoint_sha256"] for r in audits},
        training_audit_sha256={r["arm"]:sha(output/r["arm"]/"training_audit.json") for r in audits},
        cache_sha256=pins["TRAIN_cache_sha256"],schedule_sha256=pins["schedule_sha256"],
        attributes_sha256=attr["attributes_sha256"],B_checkpoint_sha256=pins["checkpoint_sha256"],
        B_not_retrained=True,VAL_opened_by_training=False,TEST_opened=False)
    path = output/"ALL_TRAINING_COMPLETE.json"
    if path.exists():
        require(read_json(path)==gate,"completion gate changed")
    else:
        json_new(path,gate)
    return True


def execute(output,c,source,plan,device_name,stage,selected):
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import verify_state
    guard = Guard(c,source,output,plan)
    rows,labels,permission,concepts,_ = load_train(c,source,guard,output)
    attribute,meta = attributes(output,c,source,rows,labels,permission,concepts)
    cache,cache_audit,schedule,schedule_audit,reference = existing_inputs(output,c,plan,rows,labels)
    guard.clean()
    if stage=="preflight":
        print("PASS_TRAIN_ONLY_METADATA",output/"TRAIN_ONLY_PREFLIGHT.json",
              "no model loaded; no CUDA calls; VAL/TEST unopened",flush=True)
        return
    device = runtime(device_name)
    env = environment(device)
    require(env==cache_audit["environment"]==read_json(ROOT/plan["reference_B"]["run"]/"student_environment.json"),
            "not the original B training environment")
    path = output/"student_environment.json"
    if path.exists():
        require(read_json(path)==env,"C/D backend differs")
    else:
        json_new(path,env)
    teacher,original = restore_clean(c,source,0,device)
    for arm in (plan["arms"] if selected=="all" else [selected]):
        saved = completed_arm(output,c,plan,arm,cache_audit["cache_sha256"],schedule_audit["sha256"],meta["attributes_sha256"])
        if saved:
            print("REUSE_COMPLETE",arm,"additional_updates=0",flush=True)
            continue
        train_arm(arm,c,source,output,rows,labels,permission,concepts,cache,cache_audit,schedule,schedule_audit,
                  teacher,original,device,reference,plan,attribute,meta)
    verify_state(teacher,original)
    require(training_sources(sources(plan))==read_json(output/"RUN.json")["training_source_sha256"],
            "training source changed")
    guard.clean()
    print("ALL_TRAINING_COMPLETE" if finish_gate(output,c,plan) else "SELECTED_ARM_COMPLETE",output,"VAL unopened",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("preflight","train"),default="preflight")
    parser.add_argument("--arm",choices=("all","C","D"),default="all")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,plan = config()
        init_run(output,c,plan)
        print("OWNER_EXECUTION_ONLY",output,flush=True)
        execute(output,c,source,plan,args.device,args.stage,args.arm)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_training_"+str(time.time_ns())+".json"),
                 dict(status="FAIL_STOPPED",error=repr(error),traceback=traceback.format_exc(),no_auto_repair=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

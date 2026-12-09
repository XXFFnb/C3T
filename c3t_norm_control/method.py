"""Fixed-radius Context controls. All actual execution is owner-only; no hidden training or TEST access."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import os
from pathlib import Path

from c3t_finetune_seeds.method import (
    config as old_repeat_config, Guard as OldGuard, load_train, attributes as old_attributes,
    existing_inputs as old_inputs, seed_inputs as old_seed_inputs,
    require,sha,read_json,json_new,csv_new,npz_new,runtime,environment,rng_sha,
    make_student as make_original_B,assert_frozen,gradient_norms,NATIVE_PREFIXES,flip_mask,
    extra_loss as original_extra_loss,diagnostics,derivative_and_route_gate,magnitude_probe)
from dino_sscbe.method import frozen_resnet_pool

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-c0-fixed-context-radius-ft0123-v1"
FILES = ("method.py","check.py","train.py","evaluate.py","summarize.py","protocol.json",
         "STATIC_REVIEW.md","README_RUN_BY_OWNER.md")


def setup(run_tag=None):
    require(run_tag is None or 0<len(run_tag)<=64 and all(
        v.isascii() and (v.isalnum() or v in "_-") for v in run_tag),"invalid output-only run tag")
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    output = PACKAGE/"runs"/("stagea0_ft0123"+("_"+run_tag if run_tag else ""))
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                         ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def fixed_json(path,value):
    if path.exists():
        require(read_json(path)==value,"frozen metadata changed: "+str(path))
    else:
        json_new(path,value)


def config():
    p = read_json(PACKAGE/"protocol.json")
    require(p["protocol"]==PROTOCOL and p["stagea_seed"]==0 and p["finetune_seeds"]==[0,1,2,3]
        and p["arms"]==["B_fixed","D_fixed"] and p["extra_weight"]==.1
        and p["epochs"]==20 and p["steps_per_epoch"]==75 and p["total_updates"]==1500
        and p["projection"]["denominator_additive"]==0 and p["projection"]["R_multiplier"]==1
        and p["projection"]["controlled_probability"] and p["projection"]["controlled_all_losses"]
        and not p["evaluation"]["TEST_access"],"fixed approved protocol changed")
    for name,digest in p["source_pins"].items():
        require(sha(ROOT/name)==digest,"frozen successful dependency changed: "+name)
    c,source,repeat = old_repeat_config()
    require(source==p["initialization"],"must use the same clean StageA0 epoch100")
    for key in ("native_lr","head_lr","adapter_lr","betas","weight_decay"):
        require(c[key]==p["training"][key],"original optimizer setting changed: "+key)
    require(c["eps"]==p["training"]["optimizer_eps"] and c["teacher_weight"]==.05
        and c["teacher_temperature"]==1 and c["concept_weight"]==.1,"original F0 objective changed")
    require((ROOT/p["approved_design"]).is_file(),"approved design missing")
    return c,source,repeat,p


def sources(p):
    names = list(p["source_pins"])+[p["approved_design"]]+["c3t_norm_control/"+name for name in FILES]
    return {name:sha(ROOT/name) for name in names}


def training_sources(values):
    return {k:v for k,v in values.items() if k not in {
        "c3t_norm_control/evaluate.py","c3t_norm_control/summarize.py",
        "c3t_norm_control/STATIC_REVIEW.md","c3t_norm_control/README_RUN_BY_OWNER.md"}}


def init_run(output,c,p):
    current = sources(p)
    resolved = dict(original_B=c,norm_control=p)
    if (output/"RUN.json").exists():
        record = read_json(output/"RUN.json")
        require(record["training_source_sha256"]==training_sources(current)
            and read_json(output/"resolved_protocol.json")==resolved,"registered technical/training contract changed")
        return record
    require(all(path.name==".cache" or path.name.startswith("failure_") and path.suffix==".json"
        for path in output.iterdir()),"partial unregistered run preserved; use a fresh output-only tag")
    json_new(output/"resolved_protocol.json",resolved)
    for name,digest in current.items():
        path = output/"source_snapshot"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    record = dict(protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[0,1,2,3],
        source_sha256=current,training_source_sha256=training_sources(current),TEST_opened=False,
        approved_design_sha256=current[p["approved_design"]])
    json_new(output/"RUN.json",record)
    return record


class Guard(OldGuard):
    def __init__(self,c,source,output,repeat,p):
        super().__init__(c,source,output,repeat)
        origin = ROOT/p["original_repeat_run"]
        for name in ("RUN.json","ALL_TRAINING_COMPLETE.json"):
            self.allowed.add((origin/name).resolve())
        for seed in (1,2,3):
            for name in ("D/model_epoch20.pt","D/training_audit.json"):
                self.final.add((origin/("finetune_seed"+str(seed))/name).resolve())
        for name in p["original_VAL_reference"]["artifact_sha256"]:
            self.final.add((origin/p["original_VAL_reference"]["report"]/name).resolve())
        for records in p["original_models"].values():
            for record in records.values():
                self.final.add((ROOT/record["path"]).resolve())

    def audit(self,event,args):
        if event=="open" and args and not isinstance(args[0],int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() in {"test.pkl","test.npy","test.npz"} or any(path.is_relative_to(ROOT/name) for name in
                ("pce_sscbm_final_test","c3t_final_audit/runs/seed0/test_review")):
                self.deny(path)
        return super().audit(event,args)


def seed_dir(output,seed):
    require(seed in (0,1,2,3),"only four declared fine-tuning seeds; StageA always0")
    return output/("finetune_seed"+str(seed))


def baseline_dir(repeat,seed):
    return ROOT/repeat["original_B_run"] if seed==0 else ROOT/repeat["B_seeds"][str(seed)]["directory"]


def seed_inputs(repeat,c,seed):
    import numpy as np
    if seed:
        schedule,receipt,baseline = old_seed_inputs(repeat,c,seed)
        # The historical B Seed1-3 driver stored CLS identity under cache_audit,
        # whereas the original B Seed0 driver used cache_sha256. Normalize metadata only.
        digest = baseline["cache_audit"]["CLS_sha256"]
        require(digest==repeat["seed0_reference_B"]["TRAIN_cache_sha256"],"historical B CLS identity differs")
        return schedule,receipt,{**baseline,"cache_sha256":digest}
    origin = ROOT/repeat["original_B_run"]
    pins = repeat["seed0_reference_B"]
    for name,key in (("B/training_audit.json","training_audit_sha256"),
        ("B/batch_receipts.csv","batch_receipts_sha256"),("TRAIN_schedule.npz","schedule_sha256")):
        require(sha(origin/name)==pins[key],"original seed0 B receipt changed")
    reference = read_json(origin/"B/training_audit.json")
    receipt = read_json(origin/"TRAIN_schedule_audit.json")
    require(receipt["sha256"]==pins["schedule_sha256"]==reference["schedule_sha256"]
        and reference["status"]=="COMPLETE" and reference["arm"]=="B"
        and reference["epoch"]==20 and reference["optimizer_updates"]==1500
        and not reference["VAL_opened"] and not reference["TEST_opened"],"not fixed seed0 B endpoint")
    with np.load(origin/"TRAIN_schedule.npz",allow_pickle=False) as data:
        schedule = data["schedule"]
    require(schedule.shape==(20,4796) and schedule.dtype==np.int64,"invalid saved seed0 schedule")
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order),np.arange(4796))
    return schedule,receipt,reference


def data_bundle(output,c,source,repeat,p,guard):
    rows,y,L,targets,names = load_train(c,source,guard,output)
    attribute,meta = old_attributes(output,c,source,rows,y,L,targets,repeat)
    cache,cache_audit = old_inputs(output,c,repeat,rows,y)
    inputs = {seed:seed_inputs(repeat,c,seed) for seed in p["finetune_seeds"]}
    identity = dict(TRAIN_manifest_sha256=sha(output/"TRAIN_manifest.csv"),
        concept_order_sha256=sha(output/"concept_order.json"),attributes_sha256=meta["attributes_sha256"],
        cache_sha256=cache_audit["cache_sha256"],schedule_sha256={str(s):v[1]["sha256"] for s,v in inputs.items()},
        physical_TRAIN=4796,legal_L=600,concept_GT_U_extracted=0,VAL_opened=False,TEST_opened=False)
    fixed_json(output/"TRAIN_INPUTS.json",identity)
    return rows,y,L,targets,names,attribute,meta,cache,cache_audit,inputs


def projection(positive,negative,radius,p):
    """Exact fixed sphere radius; NO denominator epsilon, clamp, surrogate gradient or fallback direction."""
    import torch
    require(positive.shape==negative.shape and positive.ndim==3 and radius.shape==positive.shape[:-1]
        and positive.dtype==negative.dtype and positive.dtype in (torch.float32,torch.float64)
        and radius.dtype==torch.float64 and not radius.requires_grad,"invalid raw Context/reference layout")
    require(torch.isfinite(positive).all() and torch.isfinite(negative).all()
        and torch.isfinite(radius).all() and (radius>=0).all(),"invalid Context/reference values")
    ep,en = positive.double(),negative.double()
    midpoint,d = (ep+en)/2,(ep-en)/2
    rho = d.norm(dim=-1)
    active = radius>0
    undefined = active&(rho==0)
    if bool(undefined.any()):
        require(False,"R>0 but raw d=0: undefined direction; STOP, no epsilon or replacement; "
            "batch_view/concept positions="+str(undefined.nonzero().detach().cpu().tolist()))
    # Denominator 1 is used ONLY for the mathematically constant R=0 branch.
    denominator = torch.where(active,rho,torch.ones_like(rho))
    factor = torch.where(active,radius/denominator,torch.zeros_like(rho))
    correction = ((factor-1).unsqueeze(-1)*d).to(positive.dtype)
    mean_for_zero = midpoint.to(positive.dtype)
    controlled_positive = torch.where(active.unsqueeze(-1),positive+correction,mean_for_zero)
    controlled_negative = torch.where(active.unsqueeze(-1),negative-correction,mean_for_zero)
    require(torch.isfinite(controlled_positive).all() and torch.isfinite(controlled_negative).all()
        and torch.isfinite(factor).all(),"nonfinite exact projection; no numerical repair")
    used_d = (controlled_positive.double()-controlled_negative.double())/2
    used_m = (controlled_positive.double()+controlled_negative.double())/2
    used_rho = used_d.norm(dim=-1)
    error = (used_rho-radius).abs()
    require((used_rho[~active]==0).all(),"R=0 must have exactly zero actual d")
    violated = active&((used_rho<=0)|(error>p["projection"]["norm_rtol"]*radius))
    if bool(violated.any()):
        require(False,"actual float Context d does not satisfy registered radius tolerance; "
            "batch_view/concept positions="+str(violated.nonzero().detach().cpu().tolist()))
    torch.testing.assert_close(used_m,midpoint,atol=p["projection"]["midpoint_atol"],rtol=p["projection"]["midpoint_rtol"])
    if bool(active.any()):
        cosine = (used_d[active]*d[active]).sum(-1)/(used_rho[active]*rho[active])
        torch.testing.assert_close(cosine,torch.ones_like(cosine),atol=p["projection"]["direction_cosine_atol"],rtol=0)
    return dict(positive=controlled_positive,negative=controlled_negative,
        raw_positive=positive,raw_negative=negative,raw_rho=rho,radius=radius,
        radius_scale=factor,used_rho=used_rho,radius_abs_error=error)


def reference_forward(teacher,images):
    import torch
    from concept_consistent_reweight.native import assert_frozen_modes
    assert_frozen_modes(teacher,teacher=True)
    with torch.no_grad():
        features = teacher.pre_concept_model(images)
        contexts,probabilities = [],[]
        for k,generator in enumerate(teacher.concept_context_generators):
            context = generator(features)
            contexts.append(context.unsqueeze(1))
            probabilities.append(teacher.sigmoid(teacher.concept_prob_generators[
                0 if teacher.shared_prob_gen else k](context)))
        context,probability = torch.cat(contexts,1),torch.cat(probabilities,-1)
        positive,negative = context[:,:,:32],context[:,:,32:]
        z = teacher.compute_concept_embedding(positive,negative,probability)
        _,logits = teacher.predict_task_from_concept_embedding(z)
        radius = ((positive.double()-negative.double())/2).norm(dim=-1)
    require(not radius.requires_grad and radius.dtype==torch.float64 and torch.isfinite(radius).all(),
        "C0 reference must be fixed, finite and detached")
    return dict(p=probability,z=z,logits=logits,radius=radius,positive=positive,negative=negative)


def make_student(c,source,unused_arm,device,p):
    import torch
    original,initial = make_original_B(c,source,"B",device)
    class FixedNormStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core,self.adapter,self.arm = original.core,original.adapter,"B"
        def forward(self,images,dino_features,radius):
            hR = frozen_resnet_pool(self.core,images)
            require(hR.shape==(len(images),512) and dino_features.shape==(len(images),768)
                and radius.shape==(len(images),112),"view/reference shape mismatch")
            residual = self.adapter(dino_features)
            fused = hR+residual
            native_input = self.core.pre_concept_model.fc(fused)
            raw = torch.cat([generator(native_input).unsqueeze(1) for generator in self.core.concept_context_generators],1)
            controlled = projection(raw[:,:,:32],raw[:,:,32:],radius,p)
            pc = torch.cat((controlled["positive"],controlled["negative"]),-1)
            probability = torch.cat([self.core.sigmoid(self.core.concept_prob_generators[
                0 if self.core.shared_prob_gen else k](pc[:,k].contiguous())) for k in range(112)],-1)
            z = self.core.compute_concept_embedding(controlled["positive"],controlled["negative"],probability)
            head_input,logits = self.core.predict_task_from_concept_embedding(z)
            require(z.shape[1:]==(112,32) and head_input.shape[1]==3584 and logits.shape[1]==200
                and torch.equal(head_input,z.flatten(1)),"native bottleneck changed")
            return dict(**controlled,p=probability,z=z,logits=logits,probability_context=pc,
                residual=residual,fused=fused,pooled=hR,head_input=head_input)
    model = FixedNormStudent().eval()
    assert_frozen(model)
    require(sum(v.numel() for v in model.parameters() if v.requires_grad)==p["parameter_counts"]["student_trainable"],
        "new trainable parameter or scope mismatch")
    return model,initial


def extra_loss(arm,model,outputs,y,targets,legal,attribute):
    potential,bundle = original_extra_loss("D",model,outputs,y,targets,legal,attribute)
    require(arm in ("B_fixed","D_fixed"),"only registered fixed controls")
    return (potential if arm=="D_fixed" else potential*0),bundle


def projection_route_gate(model,outputs,bundle):
    import torch
    n = len(bundle["q"])
    gradients = torch.autograd.grad(bundle["c3t"],[outputs["raw_positive"],outputs["raw_negative"]],
        retain_graph=True,allow_unused=False)
    gd,gm = gradients[0]-gradients[1],gradients[0]+gradients[1]
    raw_d = (outputs["raw_positive"].detach().double()-outputs["raw_negative"].detach().double())/2
    radius = outputs["radius"].detach()
    rho = raw_d.norm(dim=-1)
    active = radius>0
    unit = torch.zeros_like(raw_d)
    unit[active] = raw_d[active]/rho[active].unsqueeze(-1)
    factor = torch.zeros_like(bundle["q"])
    mask = bundle["mask"]
    if bool(mask.any()):
        factor[mask] = -2*bundle["t"][mask]*torch.sigmoid(-bundle["t"][mask]*bundle["q"].detach()[mask])/mask.sum()
    final_d_gradient = torch.zeros_like(raw_d)
    final_d_gradient[:n] = factor.double().unsqueeze(-1)*bundle["w"].double()
    tangent = final_d_gradient-(final_d_gradient*unit).sum(-1,keepdim=True)*unit
    expected = outputs["radius_scale"].detach().unsqueeze(-1)*tangent
    torch.testing.assert_close(gd.double(),expected,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(gm,torch.zeros_like(gm),atol=1e-6,rtol=1e-5)
    require(all(torch.isfinite(g).all() for g in gradients),"nonfinite raw Context VJP")
    return dict(status="PASS_ANALYTICAL_SPHERE_VJP",eligible_slots=int(mask.sum()),
        raw_d_gradient_norm=float(gd.double().norm()),expected_tangent_norm=float(expected.norm()),
        raw_d_radial_VJP_max_abs=float((gd.double()*unit).sum(-1).abs().max()),
        midpoint_auxiliary_gradient_max_abs=float(gm.abs().max()),
        zero_R_slots=int((~active).sum()),zero_R_raw_d_gradient_max_abs=float(gd[~active].abs().max()) if bool((~active).any()) else 0.,
        no_gradient_rescaling_or_straight_through=True)


def radius_diagnostics(outputs):
    import torch
    with torch.no_grad():
        r,rho,used = outputs["radius"],outputs["raw_rho"],outputs["used_rho"]
        active = r>0
        return dict(reference_R_mean=float(r.mean()),raw_d_norm_mean=float(rho.mean()),
            actual_d_norm_mean=float(used.mean()),reference_R_zero_slots=int((~active).sum()),
            reference_R_min=float(r.min()),raw_d_norm_min=float(rho.min()),
            actual_d_norm_min=float(used.min()),raw_d_exact_zero_slots=int((rho==0).sum()),
            actual_radius_error_max=float(outputs["radius_abs_error"].max()),
            actual_radius_relative_error_max=float((outputs["radius_abs_error"][active]/r[active]).max()) if bool(active.any()) else 0.,
            R_to_raw_rho_min=float(outputs["radius_scale"][active].min()) if bool(active.any()) else None,
            R_to_raw_rho_max=float(outputs["radius_scale"][active].max()) if bool(active.any()) else None)


def fixed_coordinate(teacher,reference,outputs,y,attribute,legal):
    import torch
    with torch.no_grad():
        n = len(y)
        scores = reference["logits"][:n].clone()
        scores.scatter_(1,y[:,None],float("-inf"))
        rival = scores.argmax(1)
        v0 = teacher.c2y_model[0].weight.detach().reshape(200,112,32)[y]-teacher.c2y_model[0].weight.detach().reshape(200,112,32)[rival]
        delta = (outputs["positive"][:n].double()-outputs["negative"][:n].double())/2
        sy,sr = attribute["states"][y],attribute["states"][rival]
        mask = legal[:,None]&attribute["reliable"][y]&attribute["reliable"][rival]&(sy!=sr)
        denominator = v0.double().norm(dim=-1)*delta.norm(dim=-1)
        valid = mask&(denominator>0)
        cosine = torch.zeros_like(denominator)
        cosine[valid] = ((sy-sr)[valid].double()*(v0.double()*delta).sum(-1)[valid]/denominator[valid])
        return dict(fixed_C0_eligible_slots=int(mask.sum()),fixed_C0_defined_cosine_slots=int(valid.sum()),
            fixed_C0_signed_cosine_mean=float(cosine[valid].mean()) if bool(valid.any()) else None)


def verify_technical(output,p):
    record = read_json(output/"TECHNICAL_CHECK_COMPLETE.json")
    require(record["status"]=="PASS" and record["protocol"]==PROTOCOL and record["optimizer_updates"]==0
        and not record["VAL_opened"] and not record["TEST_opened"],"technical gate not passed")
    require(record["training_source_sha256"]==training_sources(sources(p))
        ==read_json(output/"RUN.json")["training_source_sha256"],"code/config changed after numerical check")
    require(record["TRAIN_inputs"]==read_json(output/"TRAIN_INPUTS.json"),"TRAIN input identity changed")
    for name,digest in record["artifact_sha256"].items():
        require(sha(output/name)==digest,"technical check artifact changed")
    return record


def completed_arm(output,p,seed,arm,meta):
    directory = seed_dir(output,seed)/arm
    if not directory.exists():
        return None
    require((directory/"training_audit.json").is_file(),"partial arm preserved; no auto resume/overwrite")
    record = read_json(directory/"training_audit.json")
    require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL and record["stagea_seed"]==0
        and record["finetune_seed"]==seed and record["arm"]==arm and record["epoch"]==20
        and record["optimizer_updates"]==1500 and record["attributes_sha256"]==meta["attributes_sha256"]
        and record["initial_checkpoint_sha256"]==p["initialization"]["checkpoint_sha256"]
        and record["radius_policy"]==p["projection"]
        and record["technical_gate_sha256"]==sha(output/"TECHNICAL_CHECK_COMPLETE.json")
        and record["extra_weight"]==(.1 if arm=="D_fixed" else 0)
        and not record["VAL_opened"] and not record["TEST_opened"]
        and record["B_matching_batch_rows"]==1500
        and sha(directory/"model_epoch20.pt")==record["checkpoint_sha256"]
        and sha(directory/"batch_receipts.csv")==record["batch_receipts_sha256"],
        "completed fixed control changed")
    return record


def finish_all(output,c,repeat,p):
    meta = read_json(output/"TRAIN_ONLY_PREFLIGHT.json")
    endpoints = {}
    for seed in p["finetune_seeds"]:
        _,schedule,baseline = seed_inputs(repeat,c,seed)
        records = {arm:completed_arm(output,p,seed,arm,meta) for arm in p["arms"]}
        if any(v is None for v in records.values()):
            return False
        for key in ("initial_state_sha256","adapter_initial_sha256","native_scope_sha256","scope_sha256","trainable_count",
            "adapter_trainable_count","epoch","optimizer_updates","physical_image_exposures","view_exposures",
            "legal_L_BCE_exposures","legal_L_BCE_elements","cache_sha256","schedule_sha256","data_receipts"):
            require(records["B_fixed"][key]==records["D_fixed"][key]==baseline[key],"base B protocol not matched: "+key)
        endpoints[str(seed)] = {arm:dict(checkpoint_sha256=r["checkpoint_sha256"],
            training_audit_sha256=sha(seed_dir(output,seed)/arm/"training_audit.json")) for arm,r in records.items()}
    gate = dict(status="ALL_EIGHT_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,stagea_seed=0,
        finetune_seeds=[0,1,2,3],endpoints=endpoints,TEST_opened=False,
        technical_gate_sha256=sha(output/"TECHNICAL_CHECK_COMPLETE.json"),
        attributes_sha256=meta["attributes_sha256"],original_B_D_retrained=False)
    fixed_json(output/"ALL_TRAINING_COMPLETE.json",gate)
    return True

"""C3T fixed experiment utilities. Original B architecture/data/base objective are imported unchanged."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
import os
from pathlib import Path

from dino_sscbe.method import (config as original_B_config,Guard as BGuard,
    make_student,assert_frozen,gradient_norms,NATIVE_PREFIXES,flip_mask,load_feature_cache,
    sha,read_json,json_new,csv_new,npz_new,load_train,runtime,environment,rng_sha)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-cub-stagea0-ft0-fixed-v1"
FILES = ("method.py","train.py","evaluate.py","protocol.json","README_RUN_BY_OWNER.md","PREFLIGHT_REVIEW.md")
GROUPS = ("context","probability","head","adapter_linear","adapter_LayerNorm")


def require(condition,message):
    if not bool(condition):
        raise RuntimeError("C3T FAIL: "+message)


def config():
    plan = read_json(PACKAGE/"protocol.json")
    require(plan["protocol"]==PROTOCOL and plan["arms"]==["C","D"]
            and plan["stagea_seed"]==plan["finetune_seed"]==0 and plan["extra_weight"]==.1
            and plan["epochs"]==20 and plan["total_updates"]==1500
            and plan["static_review"]=="PASS_STATIC_WITH_RUNTIME_GATES","fixed C3T contract changed")
    for name,digest in plan["source_pins"].items():
        require(sha(ROOT/name)==digest,"original B/F0 dependency changed: "+name)
    c,source = original_B_config()
    require(source==plan["initialization"] and c["concept_weight"]==.1
            and c["teacher_weight"]==.05 and c["teacher_temperature"]==1,"original B objective changed")
    return c,source,plan


def setup(run_tag=None,run_dir=None):
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    require(not run_tag or len(run_tag)<=64 and all(
        x.isascii() and (x.isalnum() or x in "_-") for x in run_tag),"invalid output-only tag")
    output = Path(run_dir) if run_dir else PACKAGE/"runs"/("seed0"+("_"+run_tag if run_tag else ""))
    if not output.is_absolute():
        output = ROOT/output
    output = output.resolve()
    require(output.parent==(PACKAGE/"runs").resolve(),"output must stay inside c3t/runs")
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                         ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def sources(plan):
    return {name:sha(ROOT/name) for name in list(plan["source_pins"])+["c3t/"+name for name in FILES]}


def training_sources(mapping):
    return {k:v for k,v in mapping.items() if k not in {
        "c3t/evaluate.py","c3t/README_RUN_BY_OWNER.md","c3t/PREFLIGHT_REVIEW.md"}}


def init_run(output,c,plan):
    current = sources(plan)
    resolved = dict(original_B=c,C3T=plan)
    if (output/"RUN.json").exists():
        old = read_json(output/"RUN.json")
        require(old["training_source_sha256"]==training_sources(current)
                and read_json(output/"resolved_protocol.json")==resolved,"registered source/config changed")
        return old
    require(all(p.name==".cache" or p.is_file() and p.name.startswith("failure_") and p.suffix==".json"
                for p in output.iterdir()),"unregistered partial output; use a fresh output-only tag")
    json_new(output/"resolved_protocol.json",resolved)
    for name in current:
        path = output/"source_snapshot"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    record = dict(protocol=PROTOCOL,source_sha256=current,training_source_sha256=training_sources(current))
    json_new(output/"RUN.json",record)
    return record


class Guard(BGuard):
    def __init__(self,c,source,output,plan):
        super().__init__(c,source,output)
        origin = ROOT/plan["reference_B"]["run"]
        for name in ("RUN.json","TRAIN_manifest.csv","TRAIN_DINO_views.npz","TRAIN_DINO_cache_audit.json",
                     "TRAIN_schedule.npz","TRAIN_schedule_audit.json","student_environment.json",
                     "B/training_audit.json","B/batch_receipts.csv"):
            self.allowed.add((origin/name).resolve())
        for name in ("B/model_epoch20.pt","evaluation/VAL_DINO_features.npz","evaluation/VAL_predictions.npz",
                     "evaluation/evaluation_audit.json","evaluation/metrics.csv"):
            self.final.add((origin/name).resolve())

    def audit(self,event,args):
        if event=="open" and args and not isinstance(args[0],int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() in {"test.pkl","test.npz","test.npy"} or path.is_relative_to(ROOT/"pce_sscbm_final_test"):
                self.deny(path)
        return super().audit(event,args)


def existing_inputs(output,c,plan,rows,labels):
    import numpy as np
    origin = ROOT/plan["reference_B"]["run"]
    pins = plan["reference_B"]
    for path,key in (("B/training_audit.json","training_audit_sha256"),("B/batch_receipts.csv","batch_receipts_sha256"),
                     ("TRAIN_DINO_views.npz","TRAIN_cache_sha256"),("TRAIN_schedule.npz","schedule_sha256")):
        require(sha(origin/path)==pins[key],"original B input changed: "+path)
    reference = read_json(origin/"B/training_audit.json")
    require(reference["status"]=="COMPLETE" and reference["arm"]=="B" and reference["optimizer_updates"]==1500
            and reference["initial_checkpoint_sha256"]==plan["initialization"]["checkpoint_sha256"]
            and reference["VAL_opened"] is False and reference["TEST_opened"] is False,"wrong fixed B reference")
    require(sha(output/"TRAIN_manifest.csv")==sha(origin/"TRAIN_manifest.csv"),"TRAIN identity/order mismatch")
    cache,meta = load_feature_cache(origin,c,rows,labels)
    audit = read_json(origin/"TRAIN_schedule_audit.json")
    require(meta["cache_sha256"]==pins["TRAIN_cache_sha256"] and audit["sha256"]==pins["schedule_sha256"],
            "not the original B cache/schedule")
    with np.load(origin/"TRAIN_schedule.npz",allow_pickle=False) as data:
        schedule = data["schedule"]
    require(schedule.shape==(20,4796) and schedule.dtype==np.int64,"invalid original schedule")
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order),np.arange(4796))
    return cache,meta,schedule,audit,reference


def attributes(output,c,source,rows,labels,legal,targets):
    """All class states come exclusively from the certified three TRAIN-L members. No U GT extraction."""
    import numpy as np
    from concept_consistent_reweight.audit import array_sha
    require(targets.shape==(4796,112) and int(legal.sum())==600
            and np.isnan(targets[~legal]).all(),"TRAIN concept permissions changed")
    states = np.full((200,112),-1,np.int8)
    reliable = np.zeros((200,112),bool)
    records,members,coverage = [],[],[]
    for cls in range(200):
        selected = np.flatnonzero(legal & (labels==cls))
        require(len(selected)==3,"exactly three legal L contributors required per class")
        votes = targets[selected]
        valid = np.isfinite(votes)&np.isin(votes,[0,1])
        unanimous = valid.all(0)&(votes==votes[:1]).all(0)
        reliable[cls] = unanimous
        states[cls,unanimous] = votes[0,unanimous].astype(np.int8)
        members.extend(dict(global_index=int(i),image_id=rows[i]["image_id"],class_id=cls) for i in selected)
        records.extend(dict(class_id=cls,concept_index=k,reliable=bool(unanimous[k]),
            state=int(states[cls,k]) if unanimous[k] else None,
            positive_votes=int((valid[:,k]&(votes[:,k]==1)).sum()),
            negative_votes=int((valid[:,k]&(votes[:,k]==0)).sum()),invalid_votes=int((~valid[:,k]).sum()))
            for k in range(112))
    opposite = reliable[:,None,:]&reliable[None,:,:]&(states[:,None,:]!=states[None,:,:])
    counts = opposite.sum(-1)
    pairs = [dict(y=y,r=r,opposite_slots=int(counts[y,r]),
        positive_direction_slots=int((opposite[y,r]&(states[y]==1)).sum()),
        negative_direction_slots=int((opposite[y,r]&(states[y]==0)).sum()))
        for y in range(200) for r in range(200) if y!=r]
    for y in range(200):
        rivals = np.arange(200)!=y
        coverage.append(dict(class_id=y,legal_L_images=3,reliable_concepts=int(reliable[y].sum()),
            maximum_potential_opposite_slots=int(counts[y,rivals].max()),
            mean_over_199_possible_rivals=float(counts[y,rivals].mean()),
            rivals_with_any_opposite_slots=int((counts[y,rivals]>0).sum()),
            no_opposite_slot_for_any_rival=bool(not counts[y,rivals].any())))
    require(bool(counts.any()),"no reliable opposite class attributes; D has no possible supervision")
    identity = dict(protocol=PROTOCOL,status="PASS_TRAIN_ONLY_METADATA",
        initial_checkpoint_sha256=source["checkpoint_sha256"],TRAIN_manifest_sha256=sha(output/"TRAIN_manifest.csv"),
        concept_order_sha256=sha(output/"concept_order.json"),legal_L_targets_sha256=array_sha(targets[legal]),
        contributor_images=600,classes=200,contributors_per_class=3,reliable_class_concept_slots=int(reliable.sum()),
        possible_ordered_class_pairs=39800,pairs_with_opposite_slots=int((counts>0).sum()),
        classes_with_possible_supervision=int((counts.max(1)>0).sum()),
        annotation_scope="preprocessed_CLASS_level attributes; three unanimous values are NOT independent image evidence",
        TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False,no_model_loaded_by_metadata_preflight=True)
    path = output/"TRAIN_L_attributes.npz"
    record = output/"TRAIN_ONLY_PREFLIGHT.json"
    if record.exists():
        old = read_json(record)
        require({k:v for k,v in old.items() if k!="attributes_sha256"}==identity
                and sha(path)==old["attributes_sha256"],"frozen attribute plan changed")
        with np.load(path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["states"],states)
            np.testing.assert_array_equal(data["reliable"],reliable)
        return dict(states=states,reliable=reliable),old
    require(not path.exists(),"partial attribute plan cannot overwrite")
    npz_new(path,states=states,reliable=reliable)
    csv_new(output/"TRAIN_L_attribute_members.csv",members)
    csv_new(output/"TRAIN_L_class_attributes.csv",records)
    csv_new(output/"TRAIN_only_class_pair_coverage.csv",pairs)
    csv_new(output/"TRAIN_only_class_coverage.csv",coverage)
    identity["attributes_sha256"] = sha(path)
    json_new(record,identity)
    return dict(states=states,reliable=reliable),identity


def direction(model,outputs,y,attribute,rival=None):
    """Conditional derivative q. r and W are detached; p/z never enter the auxiliary graph."""
    import torch
    n = len(y)
    if rival is None:
        with torch.no_grad():
            nontrue = outputs["logits"][:n].detach().clone()
            nontrue.scatter_(1,y[:,None],float("-inf"))
            rival = nontrue.argmax(1)
    require(rival.shape==y.shape and not rival.requires_grad and (rival!=y).all(),"invalid rival")
    weight = model.core.c2y_model[0].weight.detach().reshape(200,112,32)
    w = weight[y]-weight[rival]
    delta = outputs["positive"][:n]-outputs["negative"][:n]
    q = (w*delta).sum(-1)
    sy,sr = attribute["states"][y],attribute["states"][rival]
    valid = attribute["reliable"][y]&attribute["reliable"][rival]&(sy!=sr)
    t = (sy-sr).to(q.dtype).detach()
    require(torch.isfinite(q).all(),"nonfinite q/context; no clipping or automatic repair")
    return dict(q=q,w=w,rival=rival,t=t,class_opposite=valid,delta=delta)


def extra_loss(arm,model,outputs,y,targets,legal,attribute):
    import torch
    from torch.nn import functional as F
    n = len(y)
    require(targets.shape==(n,112) and torch.isnan(targets[~legal]).all(),"TRAIN-U concept target escaped sanitization")
    bundle = direction(model,outputs,y,attribute)
    valid_target = torch.isfinite(targets)&((targets==0)|(targets==1))
    mask = legal[:,None]&valid_target&bundle["class_opposite"]&(targets==attribute["states"][y])
    bundle["mask"] = mask
    selected = int(mask.sum())
    c3t = F.softplus(-bundle["t"][mask]*bundle["q"][mask]).mean() if selected else (
        outputs["positive"][:n].sum()+outputs["negative"][:n].sum())*0
    bce = F.binary_cross_entropy(outputs["p"][:n][legal],targets[legal]) if bool(legal.any()) else outputs["p"][:n].sum()*0
    require(arm in ("C","D") and torch.isfinite(c3t) and torch.isfinite(bce),"invalid auxiliary loss")
    chosen = bce if arm=="C" else c3t
    bundle.update(c3t=c3t,bce=bce)
    return chosen,bundle


def diagnostics(outputs,bundle,n,mask=None):
    """Detached measurements only; no norm/cosine appears in the training loss."""
    import torch
    with torch.no_grad():
        selected = bundle["mask"] if mask is None else mask
        positive,negative = outputs["positive"][:n].double(),outputs["negative"][:n].double()
        difference = positive-negative
        midpoint = (positive+negative)/2
        result = {}
        for name,value in (("positive",positive),("negative",negative),("difference",difference),
                           ("midpoint",midpoint),("native_z",outputs["z"][:n].double())):
            norms = value.norm(dim=-1)
            result[name+"_norm_mean"] = float(norms.mean())
            result[name+"_norm_max"] = float(norms.max())
        count = int(selected.sum())
        result.update(eligible_images=int(selected.any(1).sum()),eligible_slots=count,
            positive_t_slots=int((selected&(bundle["t"]==1)).sum()),
            negative_t_slots=int((selected&(bundle["t"]==-1)).sum()),
            q_mean=None,q_abs_mean=None,signed_q_mean=None,aligned_fraction=None,
            selected_difference_norm_mean=None,selected_weight_difference_norm_mean=None,
            signed_cosine_mean=None,cosine_defined_slots=0)
        if count:
            q = bundle["q"].detach().double()[selected]
            t = bundle["t"][selected].double()
            denominator = bundle["w"].double().norm(dim=-1)*difference.norm(dim=-1)
            cosine_valid = selected&(denominator>0)
            q_double_diagnostic = (bundle["w"].double()*difference).sum(-1)
            signed_cosine = (bundle["t"][cosine_valid].double()*q_double_diagnostic[cosine_valid]/
                             denominator[cosine_valid])
            result.update(q_mean=float(q.mean()),q_abs_mean=float(q.abs().mean()),
                signed_q_mean=float((t*q).mean()),aligned_fraction=float((t*q>0).double().mean()),
                selected_difference_norm_mean=float(difference.norm(dim=-1)[selected].mean()),
                selected_weight_difference_norm_mean=float(bundle["w"].double().norm(dim=-1)[selected].mean()),
                signed_cosine_mean=float(signed_cosine.mean()) if signed_cosine.numel() else None,
                cosine_defined_slots=int(cosine_valid.sum()))
    return result


def gradient_group(name):
    return ("adapter_linear" if name.startswith("adapter.1.") else
            "adapter_LayerNorm" if name.startswith("adapter.0.") else
            "head" if name.startswith("core.c2y_model.") else
            "context" if name.startswith("core.concept_context_generators.") else "probability")


def grad_groups(named,gradients):
    totals = {key:0. for key in GROUPS}
    unused = {key:0 for key in GROUPS}
    for (name,param),grad in zip(named,gradients):
        require(param.grad is None,"VJP audit contaminated optimizer")
        group = gradient_group(name)
        if grad is None:
            unused[group] += 1
        else:
            import torch
            require(torch.isfinite(grad).all(),"nonfinite auxiliary VJP")
            totals[group] += float(grad.double().square().sum())
    return {key:math.sqrt(value) for key,value in totals.items()},unused


def derivative_and_route_gate(model,outputs,y,bundle,named):
    """Owner-runtime pre-step gate. Mathematical p is cloned independently, with both contexts fixed."""
    import torch
    from torch.nn import functional as F
    n = len(y)
    p = outputs["p"][:n].detach().clone().requires_grad_(True)
    positive,negative = outputs["positive"][:n].detach(),outputs["negative"][:n].detach()
    z = model.core.compute_concept_embedding(positive,negative,p)
    layer = model.core.c2y_model[0]
    scores = F.linear(z.flatten(1),layer.weight.detach(),None if layer.bias is None else layer.bias.detach())
    index = torch.arange(n,device=y.device)
    partial, = torch.autograd.grad((scores[index,y]-scores[index,bundle["rival"]]).sum(),p)
    torch.testing.assert_close(partial,bundle["q"].detach(),atol=1e-5,rtol=1e-5)
    keys = ("positive","negative","p","z","logits")
    gradients = torch.autograd.grad(bundle["c3t"],[outputs[k] for k in keys]+[v for _,v in named],
                                   retain_graph=True,allow_unused=True)
    require(gradients[0] is not None and gradients[1] is not None,"C3T context graph missing")
    require(all(g is None for g in gradients[2:5]),"C3T directly reached p/z/logits")
    mask = bundle["mask"]
    factor = torch.zeros_like(bundle["q"])
    if bool(mask.any()):
        factor[mask] = -bundle["t"][mask]*torch.sigmoid(-bundle["t"][mask]*bundle["q"].detach()[mask])/mask.sum()
    expected = torch.zeros_like(outputs["positive"])
    expected[:n] = factor.unsqueeze(-1)*bundle["w"]
    torch.testing.assert_close(gradients[0],expected,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(gradients[1],-expected,atol=1e-6,rtol=1e-5)
    require((gradients[0][n:]==0).all() and (gradients[0][:n][~mask]==0).all(),"C3T permission/secondary leak")
    for (name,_),grad in zip(named,gradients[5:]):
        if name.startswith(("core.c2y_model.","core.concept_prob_generators.")):
            require(grad is None,"detached W/probability generator received C3T gradient")
    groups,unused = grad_groups(named,gradients[5:])
    return dict(status="PASS",eligible_slots=int(mask.sum()),q_derivative_max_abs=float((partial-bundle["q"].detach()).abs().max()),
        unscaled_C3T_group_norms=groups,unused_parameter_tensors=unused,
        e_positive_negative_gradients_opposite=True,direct_p_z_logits_gradients_absent=True,
        head_and_probability_generator_C3T_gradients_absent=True,primary_legal_selected_slots_only=True,
        effective_nonzero_groups={k:v>0 for k,v in groups.items()})


def magnitude_probe(arm,base_loss,extra,outputs,legal,named,coefficient):
    import torch
    base_gradients = torch.autograd.grad(base_loss,[v for _,v in named],retain_graph=True,allow_unused=True)
    extra_gradients = torch.autograd.grad(extra,[v for _,v in named],retain_graph=True,allow_unused=True)
    base_norms,_ = grad_groups(named,base_gradients)
    extra_norms,unused = grad_groups(named,extra_gradients)
    if arm=="C":
        gp, = torch.autograd.grad(extra,outputs["p"],retain_graph=True)
        n = len(legal)
        require((gp[n:]==0).all() and (gp[:n][~legal]==0).all(),"extra BCE permission leak")
    return dict(arm=arm,base_group_norms=base_norms,extra_unscaled_group_norms=extra_norms,
        extra_scaled_group_norms={k:coefficient*v for k,v in extra_norms.items()},
        extra_scaled_to_base_ratio={k:coefficient*extra_norms[k]/base_norms[k] if base_norms[k]>0 else None for k in GROUPS},
        unused_auxiliary_parameter_tensors=unused,effective_nonzero_groups={k:v>0 for k,v in extra_norms.items()},
        coefficient=coefficient)

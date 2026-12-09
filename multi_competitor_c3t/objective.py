"""Approved Top-3 and matched Single-Evidence objectives; no model/data execution at import."""
import sys
sys.dont_write_bytecode = True
import math
from c3t.method import require,grad_groups


def select_rivals(logits,y,k=3):
    import torch
    require(k in (1,3) and logits.ndim==2 and logits.shape[0]==len(y)
        and logits.shape[1]>k and torch.isfinite(logits).all(),"invalid rival inputs")
    with torch.no_grad():
        scores = logits.detach().clone()
        scores.scatter_(1,y[:,None],float("-inf"))
        # Original column order is ascending class ID; stable descending sort preserves it on ties.
        rivals = torch.argsort(scores,dim=1,descending=True,stable=True)[:,:k]
        require((rivals!=y[:,None]).all() and not rivals.requires_grad,"true/trainable rival")
        require(torch.equal(rivals[:,0],scores.argmax(1)),"Top-1 differs from original argmax")
    return rivals


def reduce_terms(q,t,mask,connected_zero):
    """M: pooled valid triples. S: the same total mass on each (image,concept), first legal rank only."""
    import torch
    from torch.nn import functional as F
    require(q.ndim==3 and q.shape==t.shape==mask.shape and mask.dtype==torch.bool
        and not mask.requires_grad and not t.requires_grad and torch.isfinite(q).all()
        and ((t[mask]==1)|(t[mask]==-1)).all(),"invalid evidence layout/sign")
    count = int(mask.sum())
    h = mask.sum(1)
    first = mask.to(torch.int64).argmax(1)
    single_weights = torch.zeros_like(q)
    single_weights.scatter_(1,first[:,None,:],h[:,None,:].to(q.dtype))
    multi_weights = mask.to(q.dtype)
    require(torch.equal(single_weights.sum(1),h.to(q.dtype))
        and torch.equal(multi_weights.sum(1),h.to(q.dtype))
        and not bool(((single_weights>0)&~mask).any()),"S coverage/mass differs from M")
    active = h>0
    first_report = torch.where(active,first,torch.full_like(first,-1))
    if count:
        multi = F.softplus(-t[mask]*q[mask]).mean()
        selected = single_weights>0
        single = (F.softplus(-t[selected]*q[selected])*single_weights[selected]).sum()/count
        rank_M,rank_S = [],[]
        for j in range(q.shape[1]):
            chosen = mask[:,j]
            selected = single_weights[:,j]>0
            rank_M.append(F.softplus(-t[:,j][chosen]*q[:,j][chosen]).sum()/count if bool(chosen.any()) else connected_zero)
            rank_S.append((F.softplus(-t[:,j][selected]*q[:,j][selected])*single_weights[:,j][selected]).sum()/count
                if bool(selected.any()) else connected_zero)
    else:
        multi,single = connected_zero,connected_zero
        rank_M = [connected_zero for _ in range(q.shape[1])]
        rank_S = [connected_zero for _ in range(q.shape[1])]
    chosen = mask[:,0]
    top1 = F.softplus(-t[:,0][chosen]*q[:,0][chosen]).mean() if bool(chosen.any()) else connected_zero
    require(all(torch.isfinite(v) for v in (multi,single,top1)),"nonfinite evidence loss; no repair")
    return dict(M=multi,S=single,top1=top1,count=count,h=h,first=first_report,
        weights_M=multi_weights,weights_S=single_weights,rank_M=rank_M,rank_S=rank_S)


def evidence(model,outputs,y,targets,legal,attribute,k=3):
    import torch
    n = len(y)
    ep,en = outputs["positive"][:n],outputs["negative"][:n]
    concepts,embedding = ep.shape[1:]
    require(targets.shape==(n,concepts) and torch.isnan(targets[~legal]).all(),
        "TRAIN-U concept GT escaped sanitization")
    layer = model.core.c2y_model[0]
    require(layer.weight.shape==(outputs["logits"].shape[1],concepts*embedding),"head is not native block-linear")
    rivals = select_rivals(outputs["logits"][:n],y,k)
    weight = layer.weight.detach().reshape(layer.out_features,concepts,embedding)
    w = weight[y][:,None]-weight[rivals]
    delta = ep-en
    q = (w*delta[:,None]).sum(-1)
    sy,sr = attribute["states"][y][:,None],attribute["states"][rivals]
    opposite = attribute["reliable"][y][:,None]&attribute["reliable"][rivals]&(sy!=sr)
    valid = torch.isfinite(targets)&((targets==0)|(targets==1))
    mask = legal[:,None,None]&valid[:,None]&opposite&(targets[:,None]==sy)
    t = (sy-sr).to(q.dtype).detach()
    zero = (outputs["positive"][:n].sum()+outputs["negative"][:n].sum())*0
    reduced = reduce_terms(q,t,mask,zero)
    return dict(**reduced,q=q,t=t,w=w,rivals=rivals,mask=mask,delta=delta,legal=legal,y=y)


def extra_loss(arm,model,outputs,y,targets,legal,attribute):
    require(arm in ("M","S"),"only approved M/S arms")
    bundle = evidence(model,outputs,y,targets,legal,attribute,k=3)
    return bundle[arm],bundle


def analytical_context_gradient(bundle,arm):
    import torch
    coefficient = torch.zeros_like(bundle["q"])
    selected = bundle["weights_"+arm]>0
    if bundle["count"]:
        coefficient[selected] = (-bundle["t"][selected]
            *torch.sigmoid(-bundle["t"][selected]*bundle["q"].detach()[selected])
            *bundle["weights_"+arm][selected]/bundle["count"])
    return (coefficient.unsqueeze(-1)*bundle["w"]).sum(1)


def route_gate(model,outputs,y,bundle,named,arm,atol=1e-6,rtol=1e-5):
    import torch
    from torch.nn import functional as F
    n = len(y)
    independent_p = outputs["p"][:n].detach().clone().requires_grad_(True)
    z = model.core.compute_concept_embedding(outputs["positive"][:n].detach(),
        outputs["negative"][:n].detach(),independent_p)
    layer = model.core.c2y_model[0]
    logits = F.linear(z.flatten(1),layer.weight.detach(),None if layer.bias is None else layer.bias.detach())
    index = torch.arange(n,device=y.device)
    errors = []
    for j in range(bundle["rivals"].shape[1]):
        derivative, = torch.autograd.grad((logits[index,y]-logits[index,bundle["rivals"][:,j]]).sum(),
            independent_p,retain_graph=True)
        torch.testing.assert_close(derivative,bundle["q"][:,j].detach(),atol=1e-5,rtol=1e-5)
        errors.append(float((derivative-bundle["q"][:,j].detach()).abs().max()))
    keys = ("positive","negative","p","z","logits")
    gradients = torch.autograd.grad(bundle[arm],[outputs[key] for key in keys]+[v for _,v in named],
        retain_graph=True,allow_unused=True)
    require(gradients[0] is not None and gradients[1] is not None,"Context auxiliary graph missing")
    require(all(g is None for g in gradients[2:5]),"evidence directly reached p/z/logits")
    expected = torch.zeros_like(outputs["positive"])
    expected[:n] = analytical_context_gradient(bundle,arm)
    torch.testing.assert_close(gradients[0],expected,atol=atol,rtol=rtol)
    torch.testing.assert_close(gradients[1],-expected,atol=atol,rtol=rtol)
    allowed = bundle["h"]>0
    require((gradients[0][n:]==0).all() and (gradients[0][:n][~allowed]==0).all(),
        "secondary/unauthorized auxiliary Context gradient")
    for (name,_),gradient in zip(named,gradients[5:]):
        if name.startswith(("core.c2y_model.","core.concept_prob_generators.")):
            require(gradient is None,"detached head/probability generator received evidence gradient")
    groups,unused = grad_groups(named,gradients[5:])
    return dict(status="PASS",arm=arm,valid_triples=bundle["count"],unique_image_concept_slots=int(allowed.sum()),
        q_conditional_p_derivative_max_abs=max(errors),group_norms=groups,unused_parameter_tensors=unused,
        direct_head_probability_p_z_logits_gradients_absent=True,primary_legal_only=True)


def gradient_probe(base,bundle,named,coefficient=.1):
    """Same-state probes only; no .backward, .grad accumulation, optimizer or gradient modification."""
    import torch
    values = [base,bundle["M"],bundle["S"],bundle["top1"]]+bundle["rank_M"]
    gradients = [torch.autograd.grad(value,[p for _,p in named],retain_graph=True,allow_unused=True) for value in values]
    labels = ["base","M","S","Top1"]+["rank"+str(j+1) for j in range(len(bundle["rank_M"]))]
    grouped = {name:grad_groups(named,g)[0] for name,g in zip(labels,gradients)}
    def dot(left,right):
        return sum(float((a.double()*b.double()).sum()) for a,b in zip(left,right) if a is not None and b is not None)
    def norm(value):
        return math.sqrt(max(0.,dot(value,value)))
    def cosine(left,right):
        denominator = norm(left)*norm(right)
        return dot(left,right)/denominator if denominator>0 else None
    ranks = gradients[4:]
    norm_sum = sum(norm(g) for g in ranks)
    for index,actual in enumerate(gradients[1]):
        pieces = [g[index] for g in ranks if g[index] is not None]
        if actual is not None:
            total = sum(pieces[1:],pieces[0]) if pieces else torch.zeros_like(actual)
            torch.testing.assert_close(total,actual,atol=1e-6,rtol=1e-5)
        else:
            require(not pieces or all((p==0).all() for p in pieces),"rank gradient sum has unexpected dependency")
    return dict(status="PASS",group_norms=grouped,coefficient=coefficient,
        scaled_M_group_norms={k:coefficient*v for k,v in grouped["M"].items()},
        scaled_S_group_norms={k:coefficient*v for k,v in grouped["S"].items()},
        scaled_to_base={arm:{k:coefficient*v/grouped["base"][k] if grouped["base"][k]>0 else None
            for k,v in grouped[arm].items()} for arm in ("M","S")},
        rank_parameter_cosines={str(a+1)+"_"+str(b+1):cosine(ranks[a],ranks[b])
            for a in range(len(ranks)) for b in range(a+1,len(ranks))},
        parameter_cancellation=1-norm(gradients[1])/norm_sum if norm_sum>0 else None,
        Top1_dot_M=dot(gradients[3],gradients[1]),Top1_M_cosine=cosine(gradients[3],gradients[1]),
        M_S_cosine=cosine(gradients[1],gradients[2]),
        effective_ranks=[norm(g)>0 for g in ranks],no_gradient_rescaling=True)


def diagnostics(outputs,bundle,n):
    import torch
    with torch.no_grad():
        ep,en = outputs["positive"][:n].double(),outputs["negative"][:n].double()
        delta,midpoint = ep-en,(ep+en)/2
        result = {}
        for name,value in (("positive",ep),("negative",en),("difference",delta),("midpoint",midpoint),
                           ("native_z",outputs["z"][:n].double())):
            result[name+"_norm_mean"] = float(value.norm(dim=-1).mean())
            result[name+"_norm_max"] = float(value.norm(dim=-1).max())
        mask,h,legal = bundle["mask"],bundle["h"],bundle["legal"]
        count = bundle["count"]
        active = h>0
        q,t,w = bundle["q"].double(),bundle["t"].double(),bundle["w"].double()
        denominator = w.norm(dim=-1)*delta.norm(dim=-1)[:,None]
        defined = mask&(denominator>0)
        cosine = torch.zeros_like(q)
        cosine[defined] = (t*(w*delta[:,None]).sum(-1))[defined]/denominator[defined]
        result.update(eligible_images=int(active.any(1).sum()),eligible_slots=count,
            unique_image_concept_slots=int(active.sum()),top1_slots=int(mask[:,0].sum()),
            added_unique_slots=int((active&~mask[:,0]).sum()),
            positive_t_slots=int((mask&(t==1)).sum()),negative_t_slots=int((mask&(t==-1)).sum()),
            q_mean=float(q[mask].mean()) if count else None,
            q_abs_mean=float(q[mask].abs().mean()) if count else None,
            signed_q_mean=float((t*q)[mask].mean()) if count else None,
            aligned_fraction=float(((t*q)[mask]>0).double().mean()) if count else None,
            selected_difference_norm_mean=float(delta.norm(dim=-1)[:,None].expand_as(q)[mask].mean()) if count else None,
            selected_weight_difference_norm_mean=float(w.norm(dim=-1)[mask].mean()) if count else None,
            signed_cosine_mean=float(cosine[defined].mean()) if bool(defined.any()) else None,
            cosine_defined_slots=int(defined.sum()),M_potential_loss=float(bundle["M"].detach()),
            S_potential_loss=float(bundle["S"].detach()),Top1_potential_loss=float(bundle["top1"].detach()),
            native_p_saturated_fraction=float(((outputs["p"][:n]<=.01)|(outputs["p"][:n]>=.99)).double().mean()))
        index = torch.arange(n,device=outputs["logits"].device)
        native_margin = outputs["logits"][:n][index,bundle["y"]]-outputs["logits"][:n][index,bundle["rivals"][:,0]]
        result["native_current_Top1_margin_mean"] = float(native_margin.mean())
        for j in range(mask.shape[1]):
            result["rank"+str(j+1)+"_valid_triples"] = int(mask[:,j].sum())
            result["rank"+str(j+1)+"_valid_images"] = int(mask[:,j].any(1).sum())
        for k in range(4):
            result["legal_L_slots_with_"+str(k)+"_rivals"] = int(((h==k)&legal[:,None]).sum())
        oriented = t.unsqueeze(-1)*w
        counts = negative = near_opposing = 0
        cos_sum = 0.
        for a in range(mask.shape[1]):
            for b in range(a+1,mask.shape[1]):
                denom = oriented[:,a].norm(dim=-1)*oriented[:,b].norm(dim=-1)
                valid = mask[:,a]&mask[:,b]&(denom>0)
                if bool(valid.any()):
                    value = (oriented[:,a]*oriented[:,b]).sum(-1)[valid]/denom[valid]
                    counts += int(valid.sum())
                    negative += int((value<0).sum())
                    near_opposing += int((value<=-1+1e-6).sum())
                    cos_sum += float(value.sum())
        result.update(local_orientation_defined_pairs=counts,local_orientation_negative_pairs=negative,
            local_orientation_near_opposing_pairs=near_opposing,
            local_orientation_cosine_mean=cos_sum/counts if counts else None)
    return result

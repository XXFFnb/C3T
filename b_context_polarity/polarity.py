"""Direct positive/negative context algebra and descriptive saturation summaries; owner execution only."""
import sys
sys.dont_write_bytecode = True

TERMS = ("shared_midpoint","context_polarity","probability","interaction")
DERIVED = "polarity_dependent_total"
CATEGORIES = ("low","interior","high")


def groups(labels,logitsR,logitsF):
    import numpy as np
    correctR,correctF = logitsR.argmax(1)==labels,logitsF.argmax(1)==labels
    return dict(all=np.ones(len(labels),bool),R_wrong=~correctR,
                F_corrected=~correctR&correctF,F_new_errors=correctR&~correctF)


def decompose(core,parts,zR,zF,logitsR,logitsF,labels,rival,config,plan):
    """Never recover contexts from z or divide by p. All components use original raw context tensors."""
    import torch
    from b_mechanism_decomposition.audit import require
    tol = plan["tolerances"]
    pR,pF = parts["R"]["p"].double().unsqueeze(-1),parts["F"]["p"].double().unsqueeze(-1)
    posR,negR = parts["R"]["positive"].double(),parts["R"]["negative"].double()
    posF,negF = parts["F"]["positive"].double(),parts["F"]["negative"].double()
    mR,mF = (posR+negR)/2,(posF+negF)/2
    dR,dF = (posR-negR)/2,(posF-negF)/2
    dm,dd,dp = mF-mR,dF-dR,pF-pR
    tensors = dict(shared_midpoint=dm,context_polarity=(2*pR-1)*dd,
                   probability=2*dp*dR,interaction=2*dp*dd)
    centeredR,centeredF = mR+(2*pR-1)*dR,mF+(2*pF-1)*dF
    total = sum(tensors.values())
    centered_delta = centeredF-centeredR
    require(all(t.shape==zR.shape and torch.isfinite(t).all() for t in tensors.values()),
            "invalid polarity tensor/dimensions")
    torch.testing.assert_close(total,centered_delta,atol=tol["fp64_embedding_atol"],rtol=tol["fp64_embedding_rtol"])
    for actual,expected in ((centeredR,zR.double()),(centeredF,zF.double())):
        torch.testing.assert_close(actual,expected,atol=tol["centered_vs_native_embedding_atol"],
                                   rtol=tol["centered_vs_native_embedding_rtol"])
    native_delta = zF.double()-zR.double()
    torch.testing.assert_close(total,native_delta,atol=tol["delta_vs_native_embedding_atol"],
                               rtol=tol["delta_vs_native_embedding_rtol"])
    # Use the SAME frozen linear c2y weights. Its class biases cancel in F-R;
    # applying c2y(term) four times with bias would double-count the intercept.
    layer = core.c2y_model[0]
    require(layer.weight.shape==(200,3584) and not layer.weight.requires_grad,"unexpected linear head")
    weight = layer.weight.detach().double().reshape(200,112,32)
    w = weight[labels]-weight[rival]
    contributions = {name:(value*w).sum(-1) for name,value in tensors.items()}
    summed = sum(value.sum(1) for value in contributions.values())
    exact_delta = (w*centered_delta).sum((1,2))
    torch.testing.assert_close(summed,exact_delta,atol=tol["fp64_margin_atol"],rtol=tol["fp64_margin_rtol"])
    index = torch.arange(len(labels),device=labels.device)
    marginR = logitsR[index,labels].double()-logitsR[index,rival].double()
    marginF = logitsF[index,labels].double()-logitsF[index,rival].double()
    native_margin_delta = marginF-marginR
    margin_atol,margin_rtol = 4*config["replay_logits_atol"],4*config["replay_logits_rtol"]
    torch.testing.assert_close(summed,native_margin_delta,atol=margin_atol,rtol=margin_rtol)
    per_image_L2 = {name:value.flatten(1).norm(dim=1) for name,value in tensors.items()}
    errors = dict(fp64_elementwise_identity_max_abs=float((total-centered_delta).abs().max()),
        centered_R_native_max_abs=float((centeredR-zR.double()).abs().max()),
        centered_F_native_max_abs=float((centeredF-zF.double()).abs().max()),
        native_elementwise_delta_max_abs=float((total-native_delta).abs().max()),
        fp64_margin_sum_max_abs=float((summed-exact_delta).abs().max()),
        native_margin_sum_max_abs=float((summed-native_margin_delta).abs().max()),
        native_margin_atol=margin_atol,native_margin_rtol=margin_rtol)
    return contributions,per_image_L2,marginR,marginF,errors


def extended_contributions(slot_terms):
    return dict(slot_terms,polarity_dependent_total=slot_terms["context_polarity"]+
                slot_terms["probability"]+slot_terms["interaction"])


def summaries(slot_terms,embedding_L2,group_masks,labels):
    import numpy as np
    extended = extended_contributions(slot_terms)
    rows,concepts,classes = [],[],[]
    for group,selected in group_masks.items():
        n = int(selected.sum())
        for term,slots in extended.items():
            data = slots[selected]
            signed = data.sum(1)
            rows.append(dict(group=group,component=term,images=n,
                role="derived_subtotal_NOT_fifth_additive_term" if term==DERIVED else "additive_term",
                signed_mean=float(signed.mean()) if n else None,
                mean_absolute_image_contribution=float(np.abs(signed).mean()) if n else None,
                mean_sum_absolute_concept_contribution=float(np.abs(data).sum(1).mean()) if n else None,
                positive_images=int((signed>0).sum()),negative_images=int((signed<0).sum()),
                zero_images=int((signed==0).sum()),
                mean_embedding_L2=float(embedding_L2[term][selected].mean()) if n and term in embedding_L2 else None,
                unit="fixed_R_rival_logit_margin",causal_attribution=False))
    for term,slots in extended.items():
        concepts.extend(dict(component=term,concept_index=k,images=len(labels),
            signed_mean=float(slots[:,k].mean()),mean_absolute_slot_contribution=float(np.abs(slots[:,k]).mean()))
            for k in range(112))
        classes.extend(dict(component=term,class_id=cls,images=int((labels==cls).sum()),
            signed_mean=float(slots[labels==cls].sum(1).mean()),
            mean_absolute_image_contribution=float(np.abs(slots[labels==cls].sum(1)).mean()),
            mean_sum_absolute_concept_contribution=float(np.abs(slots[labels==cls]).sum(1).mean()))
            for cls in range(200))
    return rows,concepts,classes


def probability_categories(p,epsilon):
    import numpy as np
    result = np.ones(p.shape,dtype=np.int8)
    result[p<=epsilon] = 0
    result[p>=1-epsilon] = 2
    return result


def pearson(x,y,minimum_images):
    import numpy as np
    if len(x)<minimum_images:
        return None
    x,y = np.asarray(x,np.float64),np.asarray(y,np.float64)
    x,y = x-x.mean(),y-y.mean()
    xx,yy = float((x*x).sum()),float((y*y).sum())
    if xx<=0 or yy<=0:
        return None
    return float(np.clip((x*y).sum()/np.sqrt(xx*yy),-1,1))


def saturation_analysis(pR,pF,slot_terms,group_masks,plan):
    """All thresholds/strata fixed before VAL. Slot and image denominators are separately named."""
    import numpy as np
    epsilon = plan["saturation"]["epsilon"]
    codes = dict(R=probability_categories(pR,epsilon),F=probability_categories(pF,epsilon))
    saturated = {name:values!=1 for name,values in codes.items()}
    extended = extended_contributions(slot_terms)
    strata = {}
    for branch,values in codes.items():
        strata[branch+"_saturated"] = saturated[branch]
        for k,name in enumerate(CATEGORIES):
            strata[branch+"_"+name] = values==k
    for r,r_name in enumerate(CATEGORIES):
        for f,f_name in enumerate(CATEGORIES):
            strata["R_"+r_name+"_to_F_"+f_name] = (codes["R"]==r)&(codes["F"]==f)
    summary,stratified,correlations = [],[],[]
    for group,images in group_masks.items():
        n = int(images.sum())
        denom = n*112
        for branch,values in codes.items():
            count = int(saturated[branch][images].sum())
            summary.append(dict(group=group,branch=branch,images=n,concept_slots=denom,
                epsilon=epsilon,low_slots=int((values[images]==0).sum()),high_slots=int((values[images]==2).sum()),
                interior_slots=int((values[images]==1).sum()),saturated_slots=count,
                saturated_fraction=count/denom if denom else None,
                low_fraction=float((values[images]==0).mean()) if denom else None,
                high_fraction=float((values[images]==2).mean()) if denom else None,
                images_all_112_saturated=int(saturated[branch][images].all(1).sum()),
                denominator_definition="group_images_x_112"))
        for name,mask in strata.items():
            selected = mask & images[:,None]
            count = int(selected.sum())
            for term,slots in extended.items():
                data = slots[selected]
                stratified.append(dict(group=group,stratum=name,component=term,group_images=n,
                    group_concept_slots=denom,stratum_slots=count,slot_fraction=count/denom if denom else None,
                    images_with_stratum_slots=int(selected.any(1).sum()),
                    signed_mean_per_slot=float(data.mean()) if count else None,
                    mean_absolute_per_slot=float(np.abs(data).mean()) if count else None,
                    signed_sum_per_group_image=float(data.sum()/n) if n else None,
                    absolute_sum_per_group_image=float(np.abs(data).sum()/n) if n else None,
                    derived_subtotal=term==DERIVED))
        for branch,mask in saturated.items():
            x = mask.mean(1)[images]
            for term,slots in extended.items():
                data = slots[images]
                variants = dict(signed_image=data.sum(1),absolute_image=np.abs(data.sum(1)),
                                sum_absolute_concept=np.abs(data).sum(1))
                for kind,y in variants.items():
                    correlations.append(dict(group=group,branch=branch,component=term,contribution_summary=kind,
                        images=n,Pearson_r=pearson(x,y,plan["associations"]["correlation_minimum_images"]),
                        unavailable_if="fewer_than_3_images_or_constant_variable",
                        independent_causal_effect=False))
    return summary,stratified,correlations,codes

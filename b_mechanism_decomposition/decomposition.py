"""Fixed two-factor symmetric contrasts. All numerical functions run only in the owner's audit."""
import sys
sys.dont_write_bytecode = True


def symmetric(a,b,c,d):
    """Interaction is reported separately; it is ALREADY half allocated to both symmetric terms."""
    import numpy as np
    a,b,c,d = [np.asarray(x,dtype=np.float64) for x in (a,b,c,d)]
    interaction = d-b-c+a
    probability = .5*((b-a)+(d-c))
    contexts = .5*((c-a)+(d-b))
    total = d-a
    np.testing.assert_allclose(probability+contexts,total,atol=1e-10,rtol=1e-10)
    return dict(probability_at_R_contexts=b-a,contexts_at_R_probability=c-a,
        interaction=interaction,probability_symmetric=probability,contexts_symmetric=contexts,total=total)


def fixed_rival_concept_terms(core,parts,logits,labels,c):
    """Analytic continuous per-concept margin contributions, not accuracy attribution."""
    import torch
    n = len(labels)
    baseline = logits["A"].clone()
    baseline.scatter_(1,labels[:,None],float("-inf"))
    rival = baseline.argmax(1)
    layer = core.c2y_model[0]
    weight = layer.weight.detach().double().reshape(200,112,32)
    w = weight[labels]-weight[rival]
    pR,pF = parts["R"]["p"].double().unsqueeze(-1),parts["F"]["p"].double().unsqueeze(-1)
    posR,negR = parts["R"]["positive"].double(),parts["R"]["negative"].double()
    dpos = parts["F"]["positive"].double()-posR
    dneg = parts["F"]["negative"].double()-negR
    dp = pF-pR
    dot = lambda value: (w*value).sum(-1)
    p0 = dot(dp*(posR-negR))
    cpos,cneg = dot(pR*dpos),dot((1-pR)*dneg)
    ipos,ineg = dot(dp*dpos),dot(-dp*dneg)
    context = cpos+cneg
    interaction = ipos+ineg
    result = dict(probability_at_R_contexts=p0,contexts_at_R_probability=context,
        contexts_positive_at_R_probability=cpos,contexts_negative_at_R_probability=cneg,
        interaction_positive=ipos,interaction_negative=ineg,interaction=interaction,
        probability_symmetric=p0+.5*interaction,contexts_symmetric=context+.5*interaction,
        total=p0+context+interaction)
    # Margins use ONE rival chosen from A, frozen across all four conditions.
    margin = {name:value.gather(1,labels[:,None]).squeeze(1).double()-
                   value.gather(1,rival[:,None]).squeeze(1).double() for name,value in logits.items()}
    actual = dict(probability_at_R_contexts=margin["B"]-margin["A"],
        contexts_at_R_probability=margin["C"]-margin["A"],
        interaction=margin["D"]-margin["B"]-margin["C"]+margin["A"],
        probability_symmetric=.5*((margin["B"]-margin["A"])+(margin["D"]-margin["C"])),
        contexts_symmetric=.5*((margin["C"]-margin["A"])+(margin["D"]-margin["B"])),
        total=margin["D"]-margin["A"])
    errors = {}
    for key,expected in actual.items():
        analytic = result[key].sum(1)
        # The interaction of four two-class margins contains eight native logits.
        # Fix this accumulated replay bound before any owner VAL execution.
        torch.testing.assert_close(analytic,expected,atol=8*c["replay_logits_atol"],
                                   rtol=8*c["replay_logits_rtol"])
        errors[key] = float((analytic-expected).abs().max())
    return rival,margin,result,errors


def proxy_concept_analysis(pR,pF,truth,rows,labels,logits,names):
    """Class-attribute proxy relationship only. No image-level truth or causal fidelity inference."""
    import numpy as np
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.evaluation import concept_metrics
    actual = truth.astype(bool)
    correctR,correctF = (pR>=.5)==actual,(pF>=.5)==actual
    corrected,worsened = ~correctR&correctF,correctR&~correctF
    delta = pF.astype(np.float64)-pR.astype(np.float64)
    oriented = (2*truth.astype(np.float64)-1)*delta
    with torch.no_grad():
        target = torch.from_numpy(truth.astype(np.float32))
        bceR = F.binary_cross_entropy(torch.from_numpy(pR),target,reduction="none").numpy()
        bceF = F.binary_cross_entropy(torch.from_numpy(pF),target,reduction="none").numpy()
    scores,perconcept = {},{}
    summaries = []
    for branch,p,bce in (("R",pR,bceR),("F",pF,bceF)):
        scores[branch],perconcept[branch] = concept_metrics(p,truth)
        summaries.append(dict(probability_source=branch,annotation_scope="VAL_CLASS_ATTRIBUTE_PROXY",
            accuracy=scores[branch]["accuracy"],macro_F1=scores[branch]["macro_F1"],
            positive_recall=scores[branch]["positive_recall"],negative_recall=scores[branch]["negative_recall"],
            BCE=float(bce.mean(dtype=np.float64)),Brier=float(((p.astype(np.float64)-truth)**2).mean()),
            elements=int(truth.size),images=len(rows)))
    images = [dict(image_id=row["image_id"],class_id=int(labels[i]),
        R_proxy_accuracy=float(correctR[i].mean()),F_proxy_accuracy=float(correctF[i].mean()),
        proxy_corrected=int(corrected[i].sum()),proxy_worsened=int(worsened[i].sum()),
        proxy_net=int(corrected[i].sum()-worsened[i].sum()),
        R_proxy_BCE=float(bceR[i].mean()),F_proxy_BCE=float(bceF[i].mean()),
        mean_abs_delta_p=float(np.abs(delta[i]).mean()),mean_proxy_oriented_delta_p=float(oriented[i].mean()))
        for i,row in enumerate(rows)]
    concepts = [dict(concept_index=k,R_proxy_accuracy=perconcept["R"][k]["accuracy"],
        F_proxy_accuracy=perconcept["F"][k]["accuracy"],R_proxy_F1=perconcept["R"][k]["F1"],
        F_proxy_F1=perconcept["F"][k]["F1"],positive_proxy_labels=int(actual[:,k].sum()),
        negative_proxy_labels=int((~actual[:,k]).sum()),proxy_corrected=int(corrected[:,k].sum()),
        proxy_worsened=int(worsened[:,k].sum()),R_proxy_BCE=float(bceR[:,k].mean()),
        F_proxy_BCE=float(bceF[:,k].mean()),mean_delta_p=float(delta[:,k].mean()),
        mean_abs_delta_p=float(np.abs(delta[:,k]).mean()),mean_proxy_oriented_delta_p=float(oriented[:,k].mean()),
        moved_toward_proxy=int((oriented[:,k]>0).sum()),moved_away_from_proxy=int((oriented[:,k]<0).sum()))
        for k in range(112)]
    classes = []
    for cls in range(200):
        select = labels==cls
        classes.append(dict(class_id=cls,class_name=names[cls],images=int(select.sum()),
            R_proxy_accuracy=float(correctR[select].mean()),F_proxy_accuracy=float(correctF[select].mean()),
            proxy_corrected=int(corrected[select].sum()),proxy_worsened=int(worsened[select].sum()),
            R_proxy_BCE=float(bceR[select].mean()),F_proxy_BCE=float(bceF[select].mean()),
            mean_proxy_oriented_delta_p=float(oriented[select].mean())))
    old,new = logits["A"].argmax(1)==labels,logits["D"].argmax(1)==labels
    groups = dict(all=np.ones(len(labels),bool),A_correct=old,A_wrong=~old,
        D_vs_A_corrected=~old&new,D_vs_A_worsened=old&~new,both_correct=old&new,both_wrong=~old&~new)
    grouped = []
    for name,select in groups.items():
        size = int(select.sum())
        grouped.append(dict(group=name,images=size,
            mean_proxy_corrected_concepts=float(corrected[select].sum(1).mean()) if size else None,
            mean_proxy_worsened_concepts=float(worsened[select].sum(1).mean()) if size else None,
            mean_abs_delta_p=float(np.abs(delta[select]).mean()) if size else None,
            mean_proxy_oriented_delta_p=float(oriented[select].mean()) if size else None,
            mean_proxy_BCE_F_minus_R=float((bceF[select]-bceR[select]).mean()) if size else None))
    return summaries,images,concepts,classes,grouped,scores


def contribution_summary(values,labels,correctA,correctD):
    """Predeclared descriptive groups; never select concepts/images to alter the model."""
    import numpy as np
    groups = dict(all=np.ones(len(labels),bool),A_correct=correctA,A_wrong=~correctA,
        D_vs_A_corrected=~correctA&correctD,D_vs_A_worsened=correctA&~correctD,
        both_correct=correctA&correctD,both_wrong=~correctA&~correctD)
    rows = []
    for name,selected in groups.items():
        for key,array in values.items():
            data = np.asarray(array,dtype=np.float64)[selected]
            rows.append(dict(group=name,component=key,images=int(selected.sum()),
                mean=float(data.mean()) if len(data) else None,
                mean_absolute=float(np.abs(data).mean()) if len(data) else None,
                positive_images=int((data>0).sum()),negative_images=int((data<0).sum()),zero_images=int((data==0).sum()),
                unit="fixed_A_rival_true_class_logit_margin",independent_causal_effect=False))
    return rows

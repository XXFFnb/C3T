"""Frozen train-L diagnostic concepts and full200-class prediction analysis."""

from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score


def freeze_d(dataset,pairs):
    result=[]
    for pair in pairs:
        t,b=pair['target'],pair['base']
        rows={c:[i for i in dataset.labeled_global_indices if dataset.data[i]['class_label']==c] for c in (t,b)}
        if not rows[t] or not rows[b]:raise ValueError('D diagnosis needs authorized L evidence for both classes')
        means={c:np.asarray([dataset.data[i]['attribute_label'] for i in rows[c]],dtype=float).mean(0) for c in (t,b)}
        difference=means[t]-means[b]
        indices=np.flatnonzero(difference!=0)
        result.append(dict(target=int(t),base=int(b),indices=indices.tolist(),
            signs=np.sign(difference[indices]).astype(int).tolist(),target_L_global_indices=rows[t],base_L_global_indices=rows[b],
            target_L_mean=means[t].tolist(),base_L_mean=means[b].tolist(),
            rule='all112 concepts with nonzero target-L minus base-L prevalence; orientation follows sign; no rank/cap/validation input',
            U_GT_used=False,validation_used=False))
    return result


def margins(logits,labels,other):
    labels=np.asarray(labels,dtype=int);other=np.asarray(other,dtype=int)
    true=logits[np.arange(len(labels)),labels]
    competing=logits.copy();competing[np.arange(len(labels)),labels]=-np.inf
    return true-logits[np.arange(len(labels)),other],true-competing.max(1)


def numeric_mean(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def ratio(a,b):return float(a/b) if b else None


def concept_counts(probability,truth):
    positive=probability>.5;truth=truth>.5
    tp=int((positive&truth).sum());fn=int((~positive&truth).sum())
    fp=int((positive&~truth).sum());tn=int((~positive&~truth).sum())
    return dict(accuracy=ratio(tp+tn,tp+fn+fp+tn),positive_recall=ratio(tp,tp+fn),
        negative_recall=ratio(tn,tn+fp),fnr=ratio(fn,tp+fn),fpr=ratio(fp,fp+tn),
        tp=tp,fn=fn,fp=fp,tn=tn)


def analyze_pairs(logits,native,spatial,labels,concepts,image_ids,frozen):
    prediction=logits.argmax(1);pairs=[];image_rows=[];concept_rows=[]
    for pair_id,definition in enumerate(frozen):
        t,b=definition['target'],definition['base'];idx=np.flatnonzero((labels==t)|(labels==b))
        y=labels[idx];other=np.where(y==t,b,t)
        selected_margin,full_margin=margins(logits[idx],y,other)
        by_class={}
        for class_id,name in ((t,'target'),(b,'base')):
            mask=y==class_id;local=np.flatnonzero(mask);correct=int((prediction[idx[mask]]==class_id).sum())
            wrong=Counter(int(c) for c in prediction[idx[mask]] if c!=class_id)
            chosen_other=b if class_id==t else t
            by_class[name]=dict(class_id=int(class_id),support=int(mask.sum()),correct=correct,accuracy=ratio(correct,int(mask.sum())),
                wrong_to_selected_other=int(wrong.get(chosen_other,0)),other_competitor_counts={str(k):v for k,v in sorted(wrong.items()) if k!=chosen_other},
                selected_pair_margin_mean=numeric_mean(selected_margin[mask]),true_vs_best199_margin_mean=numeric_mean(full_margin[mask]),
                selected_margin_positive_but_multiclass_wrong=int(((selected_margin[mask]>0)&(prediction[idx[mask]]!=class_id)).sum()))
            for j in local:
                image_rows.append(dict(pair_id=pair_id,class_role=name,class_id=int(class_id),image_id=int(image_ids[idx[j]]),
                    validation_global_index=int(idx[j]),prediction=int(prediction[idx[j]]),correct=int(prediction[idx[j]]==class_id),
                    selected_pair_margin=float(selected_margin[j]),true_vs_best199_margin=float(full_margin[j])))
        d=np.asarray(definition['indices'],dtype=int);sign=np.asarray(definition['signs'])
        d_metrics={}
        for route,probability in (('native',native),('spatial',spatial)):
            prob=probability[idx][:,d];truth=concepts[idx][:,d]
            aucs=[];separations=[]
            for column,concept_id in enumerate(d):
                actual_truth=truth[:,column];auc=float(roc_auc_score(actual_truth,prob[:,column])) if len(np.unique(actual_truth))==2 else None
                oriented=prob[:,column] if sign[column]>0 else 1-prob[:,column]
                separation=float(oriented[y==t].mean()-oriented[y==b].mean())
                aucs.append(auc);separations.append(separation)
                concept_rows.append(dict(pair_id=pair_id,route=route,concept_id=int(concept_id),sign=int(sign[column]),
                    auc=auc,target_oriented_probability=float(oriented[y==t].mean()),base_oriented_probability=float(oriented[y==b].mean()),
                    probability_separation=separation,**concept_counts(prob[:,column],actual_truth)))
            d_metrics[route]=dict(**concept_counts(prob,truth),concept_macro_auc=numeric_mean(aucs),
                signed_target_base_probability_separation=numeric_mean(separations),D_count=len(d),auc_valid_concepts=sum(v is not None for v in aucs))
        pairs.append(dict(pair_id=pair_id,target=by_class['target'],base=by_class['base'],
            pair_micro_accuracy=ratio(by_class['target']['correct']+by_class['base']['correct'],len(idx)),
            pair_macro_accuracy=numeric_mean([by_class['target']['accuracy'],by_class['base']['accuracy']]),D=d_metrics))
    aggregate={}
    for role in ('target','base'):
        correct=sum(p[role]['correct'] for p in pairs);support=sum(p[role]['support'] for p in pairs)
        aggregate[role]=dict(correct=correct,support=support,micro_accuracy=ratio(correct,support),
            class_macro_accuracy=numeric_mean([p[role]['accuracy'] for p in pairs]),
            true_vs_best199_margin_pair_macro=numeric_mean([p[role]['true_vs_best199_margin_mean'] for p in pairs]),
            selected_pair_margin_pair_macro=numeric_mean([p[role]['selected_pair_margin_mean'] for p in pairs]))
    aggregate.update(pair_micro_accuracy=ratio(sum(p[r]['correct'] for p in pairs for r in ('target','base')),sum(p[r]['support'] for p in pairs for r in ('target','base'))),
        pair_macro_accuracy=numeric_mean([p['pair_macro_accuracy'] for p in pairs]),target_to_selected_base_count=sum(p['target']['wrong_to_selected_other'] for p in pairs))
    for route in ('native','spatial'):
        aggregate[route+'_D']=dict(pair_macro_auc=numeric_mean([p['D'][route]['concept_macro_auc'] for p in pairs]),
            pair_macro_probability_separation=numeric_mean([p['D'][route]['signed_target_base_probability_separation'] for p in pairs]),
            pair_macro_positive_recall=numeric_mean([p['D'][route]['positive_recall'] for p in pairs]),
            pair_macro_negative_recall=numeric_mean([p['D'][route]['negative_recall'] for p in pairs]))
    return dict(pairs=pairs,aggregate=aggregate,definitions=dict(
        top1='argmax over all200 classes; no pair classifier',pair_macro='mean5 of mean(target class accuracy, base class accuracy)',
        D_auc='per-concept ROC AUC vs actual binary concept GT within pair, mean concepts then mean5 pairs; N/A if one-sided/no D',
        separation='mean D signed target-oriented probability minus base-oriented probability; sign from train-L only',
        full_margin='true class logit minus best of the other199 logits')),image_rows,concept_rows

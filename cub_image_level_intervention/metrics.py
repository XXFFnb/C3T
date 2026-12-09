"""Image-level metrics. Percentages are 0–100, differences between them are percentage points."""
from itertools import product
from statistics import mean, stdev

import numpy as np
from cub_concept_intervention.core import selector, task_metrics
from .common import ALL_PAIRS, ARMS, BUDGETS, SUBSETS, require


def rank_concepts(b_prob, valid):
    require(b_prob.shape == valid.shape and valid.dtype == np.bool_, "ranking mask")
    require(np.all(np.isfinite(b_prob)) and np.all((b_prob >= 0) & (b_prob <= 1)), "invalid sealed B probability")
    distance = np.where(valid, np.abs(b_prob.astype(np.float64) - 0.5), np.inf)
    order = np.argsort(distance, axis=1, kind="stable")[:, :max(BUDGETS)].copy()
    order[np.arange(order.shape[1])[None, :] >= valid.sum(1)[:, None]] = -1
    return order


def selected_masks(ranked, valid):
    masks = {}
    for k in BUDGETS:
        selected = selector(ranked, k, valid.shape[1])
        require(not (selected & ~valid).any(), "invalid intervention target")
        masks[k,"all_selected"] = selected
    return masks


def add_proxy_diagnostics(primary, truth, image_proxy):
    require(truth.shape == image_proxy.shape, "diagnostic target shapes")
    agreement = truth == image_proxy
    masks = dict(primary)
    for (k, _), selected in primary.items():
        masks[k,"proxy_agree"] = selected & agreement
        masks[k,"proxy_disagree"] = selected & ~agreement
    return masks


def concept_metrics(p, truth, valid):
    require(p.shape == truth.shape == valid.shape and np.isin(truth[valid], (0,1)).all(), "concept labels")
    positive, actual = p >= 0.5, truth == 1
    pos, neg = (valid & actual).sum(0), (valid & ~actual).sum(0)
    tp, tn = (valid & positive & actual).sum(0), (valid & ~positive & ~actual).sum(0)
    supported = pos + neg > 0
    both = (pos > 0) & (neg > 0)
    f1_den = 2*tp + (neg-tn) + (pos-tp)
    f1 = np.divide(2.*tp, f1_den, out=np.zeros(p.shape[1]), where=f1_den>0)
    return dict(concept_accuracy_pct=100*int((tp+tn).sum())/int(valid.sum()) if valid.any() else None,
                concept_macro_f1_pct=float(100*f1[supported].mean()) if supported.any() else None,
                concept_balanced_accuracy_pct=float(50*(tp[both]/pos[both]+tn[both]/neg[both]).mean()) if both.any() else None,
                coverage_pct=100*float(valid.mean()), valid_slots=int(valid.sum()), possible_slots=valid.size,
                valid_images=int(valid.any(1).sum()), macro_f1_concepts=int(supported.sum()),
                balanced_accuracy_concepts=int(both.sum()))


def task_row(y, before, after, selected):
    n = len(y)
    pre, post = task_metrics(y, before), task_metrics(y, after)
    actual = selected.sum(1)
    touched = actual > 0
    require(np.array_equal(before[~touched], after[~touched]), "no-op image changed class")
    ok0, ok1 = before==y, after==y
    corrected, harmed = int((~ok0 & ok1).sum()), int((ok0 & ~ok1).sum())
    gain = 100*(corrected-harmed)/n
    require(abs(post["accuracy_percent"]-pre["accuracy_percent"]-gain) < 1e-10, "transition identity")
    return dict(images=n, selected_slots=int(actual.sum()), supported_images=int(touched.sum()),
                actual_k=float(actual.mean()), pre_task_accuracy_pct=pre["accuracy_percent"],
                post_task_accuracy_pct=post["accuracy_percent"], gain_pp=gain,
                corrected=corrected, new_errors=harmed, pre_task_macro_f1_pct=pre["macro_f1_percent"],
                post_task_macro_f1_pct=post["macro_f1_percent"], pre_balanced_accuracy_pct=pre["balanced_accuracy_percent"],
                post_balanced_accuracy_pct=post["balanced_accuracy_percent"],
                supported_gain_pp=100*(corrected-harmed)/int(touched.sum()) if touched.any() else None)


def moments(values):
    values = list(values)
    return (mean(values), stdev(values)) if len(values)==4 and all(x is not None for x in values) else (None,None)


def summarize(records):
    # Wide per-seed rows retain measurement units. Only same-setting/same-seed rows are subtracted.
    keys = ("scope","k","method","seed")
    lookup = {tuple(row[k] for k in keys):row for row in records}
    settings = [("concept",0)] + list(product(SUBSETS, BUDGETS))
    require(len(lookup)==len(records) and set(lookup)=={(g,k,a,s) for g,k in settings for a in ARMS for s in range(4)},
            "missing/duplicate seed, method, budget or subset")
    summaries, paired = [], []
    for group,k in settings:
        metrics = [m for m in lookup[group,k,"B",0] if m not in keys]
        for arm in ARMS:
            result = dict(scope=group,k=k,method=arm,seeds=4)
            for metric in metrics:
                vals = [lookup[group,k,arm,s][metric] for s in range(4)]
                result[metric+"_mean"],result[metric+"_sd"] = moments(vals)
            summaries.append(result)
        for target,base in ALL_PAIRS:
            for metric in metrics:
                changes = []
                for s in range(4):
                    x, y = lookup[group,k,target,s][metric], lookup[group,k,base,s][metric]
                    changes.append(None if x is None or y is None else x-y)
                mu,sd = moments(changes)
                paired.append(dict(scope=group,k=k,target=target,baseline=base,metric=metric,
                                   **{f"FT{s}":x for s,x in enumerate(changes)},
                                   defined_seeds=sum(x is not None for x in changes),mean=mu,sample_sd=sd))
    return summaries,paired

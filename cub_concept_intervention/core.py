"""Intervention mathematics and metric definitions, independent of model construction."""
from .common import BUDGETS, STRATA, require


def selections(mask, signed_q):
    import numpy as np
    mask, signed_q = np.asarray(mask, bool), np.asarray(signed_q)
    require(mask.shape == signed_q.shape and mask.ndim == 2, 'candidate geometry shape')
    require(np.isfinite(signed_q).all(), 'finite ranking scores')
    scores = np.where(mask, np.abs(signed_q), -np.inf)
    order = np.argsort(-scores, axis=1, kind='stable')
    count = mask.sum(1).astype(np.int64)
    chosen = order[:, :5].copy()
    chosen[np.arange(chosen.shape[1])[None, :] >= count[:, None]] = -1
    return chosen, count


def selector(chosen, budget, concepts=112):
    import numpy as np
    out = np.zeros((len(chosen), concepts), dtype=bool)
    for j in range(min(budget, chosen.shape[1])):
        ok = chosen[:, j] >= 0
        out[np.flatnonzero(ok), chosen[ok, j]] = True
    return out


def task_metrics(y, predictions, classes=200):
    import numpy as np
    y, predictions = np.asarray(y), np.asarray(predictions)
    require(y.ndim == 1 and predictions.shape == y.shape, 'task metric input dimensions')
    if not len(y):
        return dict(accuracy_percent=None, macro_f1_percent=None, balanced_accuracy_percent=None,
                    supported_classes=0, correct=0)
    require(((y >= 0) & (y < classes) & (predictions >= 0) & (predictions < classes)).all(), 'class index bounds')
    c = np.bincount(y * classes + predictions, minlength=classes * classes).reshape(classes, classes)
    tp, support, predicted = np.diag(c), c.sum(1), c.sum(0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(classes), where=(support + predicted) > 0)
    present = support > 0
    return dict(accuracy_percent=float(100 * tp.sum() / len(y)), macro_f1_percent=float(100 * f1.mean()),
                balanced_accuracy_percent=float(100 * (tp[present] / support[present]).mean()),
                supported_classes=int(present.sum()), correct=int(tp.sum()))


def metric_row(y, before, after, rival, include, candidate_count, budget, signed_q, alignment, valid, selected):
    import numpy as np
    idx = np.flatnonzero(include)
    pred0, pred1 = before.argmax(1), after.argmax(1)
    ok0, ok1 = pred0 == y, pred1 == y
    pre, post = task_metrics(y[idx], pred0[idx]), task_metrics(y[idx], pred1[idx])
    margin0 = before[np.arange(len(y)), y].astype(np.float64) - before[np.arange(len(y)), rival]
    margin1 = after[np.arange(len(y)), y].astype(np.float64) - after[np.arange(len(y)), rival]
    n = len(idx)
    correct0, wrong0 = int((include & ok0).sum()), int((include & ~ok0).sum())
    corrected, harmed = int((include & ~ok0 & ok1).sum()), int((include & ok0 & ~ok1).sum())
    row = dict(images=n, supported_classes=pre['supported_classes'], initial_correct=correct0, initial_wrong=wrong0,
        pre_accuracy_percent=pre['accuracy_percent'], post_accuracy_percent=post['accuracy_percent'],
        accuracy_change_pp=post['accuracy_percent'] - pre['accuracy_percent'] if n else None,
        corrected_count=corrected, harmed_count=harmed,
        corrected_percent_all=100 * corrected / n if n else None,
        harmed_percent_all=100 * harmed / n if n else None,
        correction_rate_initial_wrong_percent=100 * corrected / wrong0 if wrong0 else None,
        harm_rate_initial_correct_percent=100 * harmed / correct0 if correct0 else None,
        pre_macro_f1_percent=pre['macro_f1_percent'], post_macro_f1_percent=post['macro_f1_percent'],
        macro_f1_change_pp=post['macro_f1_percent'] - pre['macro_f1_percent'] if n else None,
        pre_balanced_accuracy_percent=pre['balanced_accuracy_percent'], post_balanced_accuracy_percent=post['balanced_accuracy_percent'],
        balanced_accuracy_change_pp=post['balanced_accuracy_percent'] - pre['balanced_accuracy_percent'] if n else None,
        pre_margin_mean=float(margin0[idx].mean()) if n else None,
        post_margin_mean=float(margin1[idx].mean()) if n else None,
        margin_change_mean=float((margin1 - margin0)[idx].mean()) if n else None,
        margin_increase_percent=float(100 * ((margin1 - margin0)[idx] > 0).mean()) if n else None,
        actual_interventions_mean=float(np.minimum(candidate_count[idx], budget).mean()) if n else None,
        fewer_than_requested_images=int((candidate_count[idx] < budget).sum()),
        no_candidate_images=int((candidate_count[idx] == 0).sum()),
        no_candidate_percent=float(100 * (candidate_count[idx] == 0).mean()) if n else None)
    for name, mask in [('candidate', valid), ('selected', selected)]:
        slots = mask & include[:, None]
        row[name + '_slots'] = int(slots.sum())
        row[name + '_R_sign_percent'] = float(100 * (signed_q[slots] > 0).mean()) if slots.any() else None
        row[name + '_R_align'] = float(alignment[slots].mean()) if slots.any() else None
    return row


def aggregate_endpoint(data, b_correct):
    import numpy as np
    y, ids = data['labels'], data['image_ids'].astype(str)
    pred0 = data['before_logits'].argmax(1)
    right = pred0 == y
    partitions = {'VAL1198': np.ones(len(y), bool), 'VAL1197': ids != '3310',
                  'VAL1196': ~np.isin(ids, ['3310', '10474'])}
    groups = {'all': np.ones(len(y), bool), 'model_initial_correct': right, 'model_initial_wrong': ~right,
              'B_initial_correct': b_correct, 'B_initial_wrong': ~b_correct}
    result = []
    for part, keep in partitions.items():
        for j, budget in enumerate(BUDGETS):
            sel = selector(data['chosen_concepts'], budget)
            for group in STRATA:
                row = metric_row(y, data['before_logits'], data['after_logits'][j], data['rival'],
                                 keep & groups[group], data['candidate_count'], budget,
                                 data['signed_q'], data['alignment'], data['candidate_mask'], sel)
                row.update(partition=part, budget=budget, stratum=group)
                result.append(row)
    return result


def intervene(p, positive, negative, head_weight, head_bias, targets, chosen):
    """No generator calls; direct native CEM mixture + frozen linear head for every budget."""
    import torch
    import torch.nn.functional as F
    import numpy as np
    require(not torch.is_grad_enabled(), 'evaluation must run without autograd')
    require(p.device.type == positive.device.type == negative.device.type == head_weight.device.type == 'cpu', 'CPU tensors only')
    y = torch.as_tensor(targets, dtype=p.dtype, device='cpu')
    result = []
    for budget in BUDGETS:
        mask = torch.from_numpy(selector(np.asarray(chosen), budget, p.shape[1]))
        changed = torch.where(mask, y, p)
        z = positive * changed.unsqueeze(-1) + negative * (1 - changed.unsqueeze(-1))
        result.append(F.linear(z.flatten(1), head_weight, head_bias))
    return torch.stack(result)

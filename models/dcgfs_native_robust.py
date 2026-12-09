"""Fixed native concept-box support functions; no model/data side effects."""
import torch
from torch import nn
from torch.nn import functional as F


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def linear_head(model):
    head = model.c2y_model
    require(type(head) is nn.Sequential and len(head) == 1
            and type(head[0]) is nn.Linear, "NR-DCS requires the original single Linear head")
    require((head[0].in_features, head[0].out_features) == (112 * 32, 200),
            "Expected native 112x32 embedding and 200 classes")
    require(model.n_concepts == 112 and model.emb_size == 32 and model.n_tasks == 200,
            "Model dimensions disagree with the approved protocol")
    return head[0]


def freeze_except_head(model):
    model.eval()
    model.requires_grad_(False)
    head = linear_head(model)
    head.requires_grad_(True)
    require({n for n, p in model.named_parameters() if p.requires_grad}
            == {"c2y_model.0.weight", "c2y_model.0.bias"}, "Unexpected trainable parameters")
    return head


def probability_intervals(p, radii):
    """Preserve total width 2s by translating at the probability boundaries."""
    require(p.shape == radii.shape, "Probability/radius shape mismatch")
    require(torch.isfinite(p).all() and torch.isfinite(radii).all(), "Nonfinite intervals")
    require(((p >= 0) & (p <= 1)).all(), "Probability outside [0,1]")
    require(((radii >= 0) & (radii <= .5)).all(), "Radius outside [0,.5]")
    lower = torch.maximum(torch.zeros_like(p), torch.minimum(p - radii, 1 - 2 * radii))
    upper = lower + 2 * radii
    # Tiny arithmetic error in relative endpoints is bounded by float tolerance.
    require(((lower >= -1e-7) & (upper <= 1 + 1e-7)
             & (lower <= p + 1e-7) & (upper >= p - 1e-7)).all(), "Illegal box")
    # Algebraically identical relative endpoints, avoiding L-p cancellation
    # for a tiny nonzero radius on a highly saturated concept.
    ell = torch.maximum(-p, torch.minimum(-radii, 1 - p - 2 * radii))
    hi = ell + 2 * radii
    require(((ell <= 1e-7) & (hi >= -1e-7)
             & (p + ell >= -1e-7) & (p + hi <= 1 + 1e-7)).all(),
            "Relative endpoints violate the legal anchored box")
    return ell, hi


def multiclass_support_penalty(weight, d, labels, ell, upper, chunk=32):
    """Exact per-logit-difference support, NOT one common worst-case CE."""
    batch, concepts, emb = d.shape
    classes = weight.shape[0]
    require(weight.shape[1] == concepts * emb, "Head/context dimension mismatch")
    require(ell.shape == upper.shape == (batch, concepts), "Box shape mismatch")
    w = weight.reshape(classes, concepts, emb)
    wy = w[labels]
    reference = (wy * d).sum(-1)
    pieces = []
    class_ids = torch.arange(classes, device=labels.device)
    for start in range(0, classes, chunk):
        stop = min(start + chunk, classes)
        a = torch.einsum("kce,bce->bkc", w[start:stop], d) - reference[:, None, :]
        values = torch.maximum(a * ell[:, None, :], a * upper[:, None, :]).sum(-1)
        # Explicitly zero true-class h, including floating-point einsum residuals.
        values = torch.where(class_ids[None, start:stop] == labels[:, None],
                             torch.zeros_like(values), values)
        pieces.append(values)
    h = torch.cat(pieces, dim=1)
    require(torch.isfinite(h).all() and (h >= -1e-5).all(), "Invalid support value")
    return h


def native_robust_loss(head, z, p, d, labels, radii, chunk=32):
    require(z.ndim == 3 and z.shape == d.shape and p.shape == z.shape[:2],
            "Native cache geometry mismatch")
    logits = head(z.flatten(1))
    ell, upper = probability_intervals(p, radii)
    h = multiclass_support_penalty(head.weight, d, labels, ell, upper, chunk)
    diff = logits - logits.gather(1, labels[:, None])
    bound = torch.logsumexp(diff + h, dim=1)
    ce = F.cross_entropy(logits, labels, reduction="none")
    require(torch.isfinite(bound).all() and (bound >= ce - 1e-4).all(),
            "Robust CE must upper-bound native CE")
    return logits, ce, bound, h


def temperature_kl(student, teacher, temperature=2.):
    return F.kl_div(F.log_softmax(student / temperature, dim=1),
                    F.softmax(teacher / temperature, dim=1),
                    reduction="batchmean") * temperature ** 2


def fixed_objective(logits, ce, bound, teacher, labels, bases, arm):
    require(arm in {"h0", "hr", "hn"}, "Unknown fixed arm")
    task = ce.mean() if arm == "h0" else (.5 * ce + .5 * bound).mean()
    global_kl = temperature_kl(logits, teacher)
    selected = (labels[:, None] == bases[None, :]).any(1)
    base_kl = (temperature_kl(logits[selected], teacher[selected])
               if selected.any() else logits.sum() * 0)
    total = task + .05 * global_kl + .15 * base_kl
    require(torch.isfinite(total), "Nonfinite training loss")
    return total, {"ce": float(ce.mean().detach()), "upper": float(bound.mean().detach()),
                   "global_kl": float(global_kl.detach()), "base_kl": float(base_kl.detach()),
                   "total": float(total.detach())}

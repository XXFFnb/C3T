"""Dimension-general preparation reference; not a certified native training loop.

This implements the existing CUB formula with runtime dimensions. No visual
model, checkpoint, image, optimizer, or RNG is used by these functions.
"""
from .common import require


def evidence(head, outputs, y, targets, legal, attribute, k=1):
    import torch
    from torch.nn import functional as F
    n = len(y)
    ep, en = outputs["positive"][:n], outputs["negative"][:n]
    require(ep.ndim == 3 and ep.shape == en.shape and ep.shape[2] == 32, "Contexts must be [B,concepts,32]")
    concepts, embedding = ep.shape[1:]
    classes = outputs["logits"].shape[1]
    require(k in (1, 3) and classes > k and head.weight.shape == (classes, concepts * embedding),
            "Native block-linear head/dimensions required")
    require(y.dtype == torch.int64 and y.shape == (n,) and bool(((y >= 0) & (y < classes)).all()), "Invalid task labels")
    require(legal.shape == (n,) and legal.dtype == torch.bool and targets.shape == (n, concepts)
            and bool(torch.isnan(targets[~legal]).all()), "TRAIN-U targets must be NaN with an explicit L mask")
    states, reliable = attribute["states"], attribute["reliable"]
    require(states.shape == reliable.shape == (classes, concepts) and reliable.dtype == torch.bool
            and not states.requires_grad and not reliable.requires_grad
            and bool(((states == 0) | (states == 1)).all()), "Invalid L-derived class reference")
    require(bool(torch.isfinite(ep).all()) and bool(torch.isfinite(en).all())
            and bool(torch.isfinite(outputs["logits"]).all()), "Nonfinite contexts/logits; STOP without clipping")
    with torch.no_grad():
        scores = outputs["logits"][:n].detach().clone()
        scores.scatter_(1, y[:, None], float("-inf"))
        rivals = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
        require(torch.equal(rivals[:, 0], scores.argmax(1)), "Top1 tie rule differs from original")
    weight = head.weight.detach().reshape(classes, concepts, embedding)
    v = weight[y][:, None] - weight[rivals]
    q = (v * (ep - en)[:, None]).sum(-1)
    sy, sr = states[y][:, None], states[rivals]
    opposite = reliable[y][:, None] & reliable[rivals] & (sy != sr)
    valid_target = torch.isfinite(targets) & ((targets == 0) | (targets == 1))
    mask = legal[:, None, None] & valid_target[:, None] & opposite & (targets[:, None] == sy)
    t = (sy - sr).to(q.dtype).detach()
    count = int(mask.sum())
    zero = (ep.sum() + en.sum()) * 0
    loss = F.softplus(-t[mask] * q[mask]).mean() if count else zero
    require(bool(torch.isfinite(loss)) and bool(torch.isfinite(q).all())
            and bool(((t[mask] == 1) | (t[mask] == -1)).all()), "Invalid C3T sign/value")
    unique = mask.any(1)
    denominator = int(legal.sum()) * concepts
    return dict(loss=loss, q=q, v=v, t=t, mask=mask, rivals=rivals, count=count,
                unique_mask=unique, unique_slots=int(unique.sum()),
                valid_triple_fraction=count / (denominator * k) if denominator else 0.,
                unique_slot_fraction=int(unique.sum()) / denominator if denominator else 0.,
                legal_L_concept_slots=denominator, empty_mask=count == 0)


def analytical_context_gradient(bundle):
    import torch
    coefficient = torch.zeros_like(bundle["q"])
    if bundle["count"]:
        mask = bundle["mask"]
        coefficient[mask] = (-bundle["t"][mask] * torch.sigmoid(
            -bundle["t"][mask] * bundle["q"].detach()[mask]) / bundle["count"])
    return (coefficient[..., None] * bundle["v"]).sum(1)


def labeled_bce(p, targets, legal):
    import torch
    from torch.nn import functional as F
    require(legal.dtype == torch.bool and targets.shape == p.shape
            and bool(torch.isnan(targets[~legal]).all()), "BCE input escaped L/U sanitization")
    require(bool(torch.isfinite(p).all()) and bool(((p >= 0) & (p <= 1)).all()), "Invalid concept probability")
    if bool(legal.any()):
        require(bool(torch.isfinite(targets[legal]).all())
                and bool(((targets[legal] == 0) | (targets[legal] == 1)).all()), "Invalid authorized BCE label")
        return F.binary_cross_entropy(p[legal], targets[legal])
    return p.sum() * 0


def extra_loss(arm, head, outputs, y, targets, legal, attribute):
    require(arm in ("B", "C", "D", "M"), "Only predeclared B/C/D/M are permitted")
    if arm == "B":
        return outputs["p"].sum() * 0, None
    if arm == "C":
        return labeled_bce(outputs["p"][:len(y)], targets, legal), None
    bundle = evidence(head, outputs, y, targets, legal, attribute, 1 if arm == "D" else 3)
    return bundle["loss"], bundle


def base_terms(outputs, teacher_logits, y, targets, legal):
    """Synthetic reference for the unchanged B objective; primary then secondary."""
    import torch
    from torch.nn import functional as F
    n = len(y)
    logits = outputs["logits"]
    require(logits.shape[0] == 2 * n and teacher_logits.shape == logits.shape
            and not teacher_logits.requires_grad, "Two actual views and frozen same-view teacher required")
    ce = .5 * (F.cross_entropy(logits[:n], y) + F.cross_entropy(logits[n:], y))
    kl = .5 * sum(F.kl_div(F.log_softmax(a, dim=-1), F.softmax(b, dim=-1), reduction="batchmean")
                  for a, b in zip(logits.split(n), teacher_logits.split(n)))
    bce = labeled_bce(outputs["p"][:n], targets, legal)
    total = ce + .05 * kl + .1 * bce
    require(bool(torch.isfinite(total)), "Nonfinite base objective")
    return dict(ce=ce, kl=kl, bce=bce, total=total)

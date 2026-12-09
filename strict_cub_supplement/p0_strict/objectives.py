"""Masked objectives for the strict raw-annotation P0 protocol."""
from __future__ import annotations


def masked_bce(probabilities, targets, valid, authorized=None, weights=None):
    """BCE over explicitly valid binary labels or soft targets in [0, 1]."""
    import torch
    from torch.nn import functional as F

    if probabilities.shape != targets.shape or valid.shape != targets.shape or valid.dtype != torch.bool:
        raise ValueError("P0 target, probability and validity shapes differ")
    if authorized is not None:
        if authorized.dtype != torch.bool or authorized.shape != targets.shape[:1]:
            raise ValueError("P0 authorization mask must be one boolean per image")
        valid = valid & authorized[:, None]
    if not torch.isnan(targets[~valid]).all():
        raise ValueError("masked or unauthorized P0 targets must remain NaN")
    selected = targets[valid]
    if selected.numel() == 0:
        return probabilities.sum() * 0
    if not torch.isfinite(selected).all() or (selected < 0).any() or (selected > 1).any():
        raise ValueError("valid P0 BCE targets must be finite and lie in [0, 1]")
    element_loss = F.binary_cross_entropy(probabilities, torch.nan_to_num(targets, nan=0.0), reduction="none")
    if weights is not None:
        if weights.shape != targets.shape[1:] or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("P0 per-concept BCE weights are invalid")
        element_loss = element_loss * weights[None, :]
    return element_loss[valid].mean()


def authorized_neighbor_pseudolabels(targets, valid, legal, neighbors, weights):
    """Create U pseudo-targets from a fixed neighbor list referencing TRAIN-L only."""
    import numpy as np

    targets = np.asarray(targets, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    legal = np.asarray(legal, dtype=bool)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != valid.shape:
        raise ValueError("P0 raw targets and validity mask must be equal 2D arrays")
    if legal.shape != (len(targets),) or not np.isnan(targets[~legal]).all() or valid[~legal].any():
        raise ValueError("P0 U rows must contain no raw targets")
    if neighbors.ndim != 2 or neighbors.shape[0] != len(targets) or weights.shape != neighbors.shape:
        raise ValueError("P0 neighbor index/weight shapes differ")
    if neighbors.size == 0 or neighbors.min() < 0 or neighbors.max() >= len(targets):
        raise ValueError("P0 neighbor index is outside TRAIN")
    if not legal[neighbors].all():
        raise ValueError("P0 pseudo-label source includes a non-authorized image")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("P0 neighbor weights must be finite and nonnegative")
    if not np.allclose(weights.sum(1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("P0 neighbor weights must sum to one")

    pseudo = np.full_like(targets, np.nan)
    pseudo_valid = np.zeros_like(valid)
    for index in np.flatnonzero(~legal):
        source_indices = neighbors[index]
        source_valid = valid[source_indices]
        weighted_valid = source_valid * weights[index, :, None]
        denominator = weighted_valid.sum(axis=0)
        available = denominator > 0
        if available.any():
            source_values = np.nan_to_num(targets[source_indices], nan=0.0)
            pseudo[index, available] = (
                (source_values[:, available] * weighted_valid[:, available]).sum(axis=0)
                / denominator[available]
            ).astype(np.float32)
            pseudo_valid[index, available] = True
    # This artifact is exclusively for U pseudo-supervision. L raw targets
    # remain on their separate target/validity path and must stay masked here.
    if pseudo_valid[~legal].any() and not np.isfinite(pseudo[~legal][pseudo_valid[~legal]]).all():
        raise ValueError("P0 generated pseudo-labels are nonfinite")
    if pseudo_valid[~legal].any() and not ((pseudo[~legal][pseudo_valid[~legal]] >= 0)
                                           & (pseudo[~legal][pseudo_valid[~legal]] <= 1)).all():
        raise ValueError("P0 generated pseudo-labels leave [0,1]")
    return pseudo, pseudo_valid


def topk_c3t(logits, positive, negative, labels, targets, valid, legal,
             class_states, class_reliable, head_weight, k):
    """Detached-head C3T polarity loss over reliable raw-label triples."""
    import torch
    from torch.nn import functional as F

    batch, concepts, width = positive.shape
    if k not in (1, 3) or negative.shape != positive.shape:
        raise ValueError("P0 C3T supports Top-1 or Top-3 and equal Context tensors")
    if targets.shape != (batch, concepts) or valid.shape != targets.shape:
        raise ValueError("P0 C3T raw supervision layout differs")
    if legal.shape != (batch,) or legal.dtype != torch.bool or valid.dtype != torch.bool:
        raise ValueError("P0 C3T requires boolean authorization and validity masks")
    if class_states.shape != class_reliable.shape or class_states.shape[1] != concepts:
        raise ValueError("P0 class-reference layout differs")
    if not torch.isnan(targets[~valid]).all() or valid[~legal].any():
        raise ValueError("P0 C3T received unauthorized or masked raw values")
    if logits.ndim != 2 or logits.shape[0] != batch or logits.shape[1] <= k:
        raise ValueError("P0 C3T logits shape is invalid")
    if head_weight.shape != (logits.shape[1], concepts * width):
        raise ValueError("P0 C3T classifier head is not the registered block-linear layer")

    with torch.no_grad():
        scores = logits.detach().clone()
        scores.scatter_(1, labels[:, None], float("-inf"))
        rivals = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    blocks = head_weight.detach().reshape(logits.shape[1], concepts, width)
    weight_delta = blocks[labels][:, None] - blocks[rivals]
    delta = positive - negative
    q = (weight_delta * delta[:, None]).sum(-1).transpose(1, 2)
    own = class_states[labels][:, None]
    rival = class_states[rivals]
    reliable = class_reliable[labels][:, None] & class_reliable[rivals]
    opposite = reliable & (own != rival)
    raw_valid = valid[:, None].expand(-1, k, -1).transpose(1, 2)
    target_matches = targets[:, :, None] == own.transpose(1, 2)
    mask = legal[:, None, None] & raw_valid & opposite.transpose(1, 2) & target_matches
    sign = (own - rival).transpose(1, 2).to(q.dtype).detach()
    if bool(mask.any()) and not ((sign[mask] == 1) | (sign[mask] == -1)).all():
        raise ValueError("every valid P0 C3T triplet must have binary polarity sign -1 or +1")
    if not torch.isfinite(q).all() or not torch.isfinite(sign[mask]).all():
        raise FloatingPointError("P0 C3T received nonfinite evidence")
    if bool(mask.any()):
        loss = F.softplus(-sign[mask] * q[mask]).mean()
    else:
        loss = (positive.sum() + negative.sum()) * 0
    return loss, dict(rivals=rivals, q=q, sign=sign, mask=mask,
                      valid_triples=int(mask.sum()), active_image_concept_slots=int(mask.any(2).sum()))

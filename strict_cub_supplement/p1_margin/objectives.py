"""Fixed Top-3 C3T and ordinary-margin control objectives for P1."""


def reduce_masked(values, mask, connected_zero):
    import torch

    if values.shape != mask.shape or mask.dtype != torch.bool or mask.requires_grad:
        raise ValueError("invalid fixed P1 mask")
    if not bool(mask.any()):
        return connected_zero
    return values[mask].mean()


def margin_losses(model, outputs, y, bundle):
    """Return native and context-detached Top-3 margin losses on C3T support."""
    import torch
    from torch.nn import functional as F

    logits = outputs["logits"]
    n, concepts, rivals_count = bundle["mask"].shape
    if logits.shape[0] < n or rivals_count != 3:
        raise ValueError("P1 requires the fixed three-rival layout")
    rivals = bundle["rivals"]
    true_logits = logits[:n].gather(1, y[:, None])
    margins = true_logits - logits[:n].gather(1, rivals)
    expanded_margin = margins[:, None, :].expand(n, concepts, rivals_count)
    zero = (outputs["positive"][:n].sum() + outputs["negative"][:n].sum()) * 0
    native = reduce_masked(F.softplus(-expanded_margin), bundle["mask"], zero)

    layer = model.core.c2y_model[0]
    weights = layer.weight.detach().reshape(logits.shape[1], concepts, -1)
    class_delta = weights[y][:, None] - weights[rivals]
    p = outputs["p"][:n].detach()
    ep, en = outputs["positive"][:n], outputs["negative"][:n]
    z_slot = p[:, :, None] * ep + (1 - p[:, :, None]) * en
    slot_margin = (class_delta * z_slot[:, None]).sum(-1).transpose(1, 2)
    detached_margin = margins.detach()[:, None, :] + slot_margin - slot_margin.detach()
    detached = reduce_masked(F.softplus(-detached_margin), bundle["mask"], zero)
    if not torch.isfinite(native) or not torch.isfinite(detached):
        raise FloatingPointError("nonfinite P1 margin loss")
    return {"Margin-Native": native, "Margin-Detached": detached,
            "native_margin": margins.detach(), "detached_margin": detached_margin.detach(),
            "valid_triples": int(bundle["mask"].sum()),
            "context_only_graph": detached_margin.requires_grad}


def cosine_similarity(left, right):
    import torch

    pairs = [(a.detach().double(), b.detach().double())
             for a, b in zip(left, right) if a is not None and b is not None]
    if not pairs:
        return None
    dot = torch.stack([(a * b).sum() for a, b in pairs]).sum()
    left_norm = torch.sqrt(torch.stack([a.square().sum() for a, _ in pairs]).sum())
    right_norm = torch.sqrt(torch.stack([b.square().sum() for _, b in pairs]).sum())
    denominator = left_norm * right_norm
    return float(dot / denominator) if float(denominator) else None


def gradient_audit(base, c3t, margin, parameters):
    """Same-state VJP measurements; no accumulation or rescaling."""
    import math
    import torch

    names, values = zip(*parameters)
    vectors = {}
    for name, loss in (("base", base), ("C3T", c3t), ("margin", margin)):
        gradients = torch.autograd.grad(loss, values, retain_graph=True, allow_unused=True)
        vectors[name] = gradients
    def norm(gradient_tuple, predicate):
        total = sum(float(gradient.detach().double().square().sum())
                    for (parameter_name, _), gradient in zip(parameters, gradient_tuple)
                    if gradient is not None and predicate(parameter_name))
        return math.sqrt(total)

    def is_context(parameter_name):
        return "concept_context_generators" in parameter_name

    result = {loss_name + "_norm": norm(gradient_tuple, lambda _name: True)
              for loss_name, gradient_tuple in vectors.items()}
    result.update({loss_name + "_context_norm": norm(gradient_tuple, is_context)
                   for loss_name, gradient_tuple in vectors.items()})
    result["margin_to_C3T_cosine"] = cosine_similarity(vectors["margin"], vectors["C3T"])
    result["margin_coefficient"] = 0.1
    result["same_coefficient_is_not_gradient_scale_matching"] = True
    return result

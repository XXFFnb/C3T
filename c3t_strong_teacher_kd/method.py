"""Only the approved full-class two-view KD is added to unchanged StageA1 losses."""
import math
from .common import ARMS, require


def forward(arm, c, model, teacher, batch, features, targets, attributes, device):
    import torch
    from c3t_stagea1_top3.common import forward as original_top3_forward
    from rced.method import kd_loss
    require(arm in ARMS, "unknown arm")
    values = original_top3_forward(c, model, teacher, batch, features, attributes, device)
    indices, flips = batch["index"].to(device), values["flips"].to(device)
    primary, flipped = targets
    external = torch.cat((primary[indices], torch.where(flips[:, None], flipped[indices], primary[indices])), 0).detach()
    require(not external.requires_grad and external.shape == values["outputs"]["logits"].shape, "teacher view/shape mismatch")
    kd = kd_loss(values["outputs"]["logits"], external, temperature=2)
    extra = values["extra"]
    values.update(kd=kd, external_logits=external, c3t=extra,
        loss=values["base"] + kd + (.1 * extra if arm == "C3T_KD" else 0.))
    require(torch.isfinite(values["loss"]), "nonfinite fixed objective; no automatic rescaling")
    return values


def gradient_audit(model, values, named, arm, require_effective=False):
    """Read-only VJPs; report actual gradients and conflicts without modifying optimization."""
    import torch
    from c3t.method import grad_groups
    from multi_competitor_c3t.objective import route_gate
    variables = [v for _, v in named]
    losses = {"base": values["base"], "KD_weight1": values["kd"], "C3T_weight0p1_potential": .1 * values["c3t"]}
    gradients = {name: torch.autograd.grad(loss, variables, retain_graph=True, allow_unused=True)
                 for name, loss in losses.items()}
    def dot(a, b):
        return sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b) if x is not None and y is not None)
    norms = {name: math.sqrt(max(0., dot(g, g))) for name, g in gradients.items()}
    conflicts = {}
    for a, b in (("base", "KD_weight1"), ("base", "C3T_weight0p1_potential"), ("KD_weight1", "C3T_weight0p1_potential")):
        product = dot(gradients[a], gradients[b])
        denominator = norms[a] * norms[b]
        conflicts[a + "__" + b] = dict(dot=product, cosine=product / denominator if denominator > 0 else None)
    groups = {name: grad_groups(named, g)[0] for name, g in gradients.items()}
    keys = ("p", "positive", "negative", "z")
    route = torch.autograd.grad(values["kd"], [values["outputs"][key] for key in keys], retain_graph=True, allow_unused=False)
    require(all(torch.isfinite(v).all() for v in route), "nonfinite KD native gradient")
    if require_effective:
        for required in ("context", "probability", "head", "adapter_linear"):
            require(groups["KD_weight1"][required] > 0, "KD has no effective " + required + " gradient")
    native = dict(zip(keys, (float(v.norm()) for v in route)))
    n = len(values["y"])
    primary, secondary = route[0][:n], route[0][n:]
    require(primary.shape == secondary.shape, "two-view KD gradient shape")
    c3t_route = route_gate(model, values["outputs"], values["y"], values["bundle"], named, "M")
    require(all(v.grad is None for _, v in named), "gradient diagnostic accumulated .grad")
    return dict(arm=arm, group_norms=groups, parameter_norms=norms, conflicts=conflicts,
        scaled_to_base={name: {group: value / groups["base"][group] if groups["base"][group] > 0 else None
            for group, value in groups[name].items()} for name in ("KD_weight1", "C3T_weight0p1_potential")},
        KD_native_gradients=native, KD_primary_p_gradient=float(primary.norm()), KD_secondary_p_gradient=float(secondary.norm()),
        C3T_route=c3t_route, C3T_potential_only_in_B_KD=arm == "B_KD", no_gradient_rescaling=True)

"""Approved asymmetric projection of KD in one fixed, joint shared-parameter space."""
import math
from .common import require

SHARED_PREFIXES = ("core.concept_context_generators.", "adapter.1.", "adapter.0.")
GROUP_NAMES = ("context", "adapter_linear", "adapter_LayerNorm", "adapter_all", "shared", "head", "probability", "all_trainable")


def groups(named):
    result = {key: [] for key in GROUP_NAMES}
    for i, (name, _) in enumerate(named):
        group = ("context" if name.startswith(SHARED_PREFIXES[0]) else
                 "adapter_linear" if name.startswith(SHARED_PREFIXES[1]) else
                 "adapter_LayerNorm" if name.startswith(SHARED_PREFIXES[2]) else
                 "head" if name.startswith("core.c2y_model.") else
                 "probability" if name.startswith("core.concept_prob_generators.") else None)
        require(group is not None, "unexpected trainable parameter: " + name)
        result[group].append(i)
        result["all_trainable"].append(i)
        if name.startswith(SHARED_PREFIXES):
            result["shared"].append(i)
        if name.startswith(("adapter.1.", "adapter.0.")):
            result["adapter_all"].append(i)
    require(all(result[k] for k in ("context", "adapter_linear", "adapter_LayerNorm", "head", "probability")), "missing fixed parameter group")
    return result


def inner(a, b, indices=None):
    """Float64 products/reduction; None means an absent derivative, not a fabricated contribution."""
    selected = range(len(a)) if indices is None else indices
    parts = [(a[i].detach().double() * b[i].detach().double()).sum()
             for i in selected if a[i] is not None and b[i] is not None]
    if not parts:
        return 0.
    import torch
    value = float(torch.stack(parts).sum().item())
    require(math.isfinite(value), "nonfinite gradient inner product")
    return value


def norm(a, indices=None):
    square = inner(a, a, indices)
    require(square >= 0., "negative squared gradient norm")
    return math.sqrt(square)


def pair_statistics(a, b, indices):
    dot, na, nb = inner(a, b, indices), norm(a, indices), norm(b, indices)
    return dict(dot=dot, cosine=dot / (na * nb) if na > 0. and nb > 0. else None,
                KD_norm=na, C3T_weighted_norm=nb, defined=na > 0. and nb > 0., negative=dot < 0.)


def finite_gradients(gradients):
    import torch
    require(all(g is None or torch.isfinite(g).all() for g in gradients), "nonfinite parameter gradient; no epsilon/clipping repair")


def capture(values, named):
    """Read-only VJPs of the three original, correctly weighted losses. No .grad accumulation."""
    import torch
    require(all(v.grad is None for _, v in named), "VJP capture must precede ordinary backward")
    variables = [v for _, v in named]
    losses = dict(base=values["base"], KD=values["kd"], C3T=.1 * values["c3t"])
    gradients = {key: torch.autograd.grad(value, variables, retain_graph=True, allow_unused=True)
                 for key, value in losses.items()}
    indices = groups(named)
    for grad in gradients.values():
        finite_gradients(grad)
    for i in indices["shared"]:
        require(gradients["KD"][i] is not None and gradients["C3T"][i] is not None, "fixed shared parameter lost its dependency")
    for i in indices["head"] + indices["probability"]:
        require(gradients["C3T"][i] is None, "C3T directly reached detached head/probability generator")
    require(all(v.grad is None for _, v in named), "read-only VJP accumulated optimizer gradients")
    return gradients


def projection(kd, c3t, indices):
    """One joint projection; exact no-op for d>=0 or ||c||=0; no tunable threshold/epsilon."""
    finite_gradients(kd)
    finite_gradients(c3t)
    before = pair_statistics(kd, c3t, indices)
    corrections = [None] * len(kd)
    active = before["dot"] < 0. and before["C3T_weighted_norm"] > 0.
    if active:
        length = before["C3T_weighted_norm"]
        # Equivalent to -(d/||c||^2)c, but avoids a large intermediate 1/||c||^2.
        amount = -before["dot"] / length
        for i in indices:
            if c3t[i] is not None:
                corrections[i] = (amount * (c3t[i].detach().double() / length)).to(c3t[i].dtype)
    finite_gradients(corrections)
    projected = tuple(k if correction is None else correction.clone() if k is None else k + correction
                      for k, correction in zip(kd, corrections))
    finite_gradients(projected)
    after = pair_statistics(projected, c3t, indices)
    return corrections, dict(active=active, before=before, after=after,
        planned_correction_norm=norm(corrections, indices), KD_norm_change=after["KD_norm"] - before["KD_norm"],
        correction_relative_KD=norm(corrections, indices) / before["KD_norm"] if before["KD_norm"] > 0 else None)


def assert_projection(kd, c3t, corrections, result, indices, factor=64):
    """Fixed floating-point roundoff check, never a training activation threshold."""
    import torch
    active = result["active"]
    require(active == (result["before"]["dot"] < 0. and result["before"]["C3T_weighted_norm"] > 0.), "projection branch differs")
    outside = set(range(len(kd))) - set(indices)
    require(all(corrections[i] is None for i in outside), "projection escaped fixed shared set")
    if not active:
        require(all(v is None for v in corrections) and result["before"] == result["after"], "nonconflict/zero branch not exact identity")
        return dict(active=False, roundoff_dot_bound=0., residual=0., norm_identity_error=0., norm_identity_bound=0.)
    eps = max(torch.finfo(c3t[i].dtype).eps for i in indices if c3t[i] is not None)
    before, after = result["before"], result["after"]
    scale = max(before["KD_norm"], after["KD_norm"]) * before["C3T_weighted_norm"]
    bound = factor * eps * scale
    require(abs(after["dot"]) <= bound, "joint KD-C3T orthogonality residual exceeds preregistered roundoff bound")
    require(after["KD_norm"] <= before["KD_norm"] * (1. + factor * eps), "projection unexpectedly enlarged KD norm")
    expected_square = before["KD_norm"]**2 - (before["dot"] / before["C3T_weighted_norm"])**2
    identity_error = abs(after["KD_norm"]**2 - expected_square)
    identity_bound = factor * eps * before["KD_norm"]**2
    require(identity_error <= identity_bound, "projection Pythagorean norm identity failed")
    return dict(active=True, roundoff_dot_bound=bound, residual=after["dot"], norm_identity_error=identity_error, norm_identity_bound=identity_bound)


def apply_projection(named, corrections, active):
    """Increment ONLY the ordinary total backward gradients; do not reconstruct the no-op branch."""
    if not active:
        require(all(v is None for v in corrections), "inactive projection has a correction")
        return
    import torch
    with torch.no_grad():
        for (name, parameter), correction in zip(named, corrections):
            if correction is None:
                continue
            require(name.startswith(SHARED_PREFIXES) and parameter.grad is not None, "invalid correction recipient")
            parameter.grad.add_(correction)


def clone_total(named):
    return tuple(None if v.grad is None else v.grad.detach().clone() for _, v in named)


def assert_applied(named, before, corrections, active):
    import torch
    for (name, v), old, correction in zip(named, before, corrections):
        require((old is None) == (v.grad is None), "projection changed None-gradient semantics")
        if old is None:
            continue
        if correction is None or not active:
            require(torch.equal(old, v.grad), "unmodified gradient changed: " + name)
        else:
            torch.testing.assert_close(v.grad, old + correction, atol=0, rtol=0)
    finite_gradients([v.grad for _, v in named])


def statistics(named, gradients, corrections, result, original_total, actual_total):
    indices = groups(named)
    k, c, b = gradients["KD"], gradients["C3T"], gradients["base"]
    kp = tuple(v if d is None else d.clone() if v is None else v + d for v, d in zip(k, corrections))
    changed = tuple(None if a is None else a - old for a, old in zip(actual_total, original_total))
    records = {}
    for group, selection in indices.items():
        before, after = pair_statistics(k, c, selection), pair_statistics(kp, c, selection)
        records[group] = dict(**before, KD_projected_dot=after["dot"], KD_projected_cosine=after["cosine"],
            KD_projected_norm=after["KD_norm"], base_norm=norm(b, selection), base_dot_C3T=inner(b, c, selection),
            total_dot_C3T_before=inner(original_total, c, selection), total_dot_C3T_after=inner(actual_total, c, selection),
            planned_correction_norm=norm(corrections, selection), actual_total_gradient_change_norm=norm(changed, selection))
    return dict(projection=result, groups=records)


def adam_displacement(named, before_parameters, c3t):
    """Actual Adam displacement, not a claim about Euclidean projected-gradient descent."""
    changes = tuple(v.detach() - old for (_, v), old in zip(named, before_parameters))
    finite_gradients(changes)
    records = {}
    for name, selection in groups(named).items():
        dot = inner(changes, c3t, selection)
        size, nc = norm(changes, selection), norm(c3t, selection)
        records[name] = dict(parameter_displacement_norm=size, delta_theta_dot_C3T=dot,
            descent_displacement_dot_C3T=-dot,
            descent_displacement_cosine=-dot / (size * nc) if size > 0 and nc > 0 else None)
    return records


def assert_group_additivity(diagnostic, atol=1e-12, rtol=1e-12):
    records = diagnostic["groups"]
    for metric in ("dot", "KD_projected_dot", "base_dot_C3T", "total_dot_C3T_before", "total_dot_C3T_after"):
        shared_sum = sum(records[name][metric] for name in ("context", "adapter_linear", "adapter_LayerNorm"))
        adapter_sum = records["adapter_linear"][metric] + records["adapter_LayerNorm"][metric]
        require(math.isclose(shared_sum, records["shared"][metric], rel_tol=rtol, abs_tol=atol), "module inner products do not sum to joint shared product")
        require(math.isclose(adapter_sum, records["adapter_all"][metric], rel_tol=rtol, abs_tol=atol), "adapter group product inconsistent")


def assert_adam_finite(optimizer):
    import torch
    for state in optimizer.state.values():
        require(all(not isinstance(value, torch.Tensor) or torch.isfinite(value).all() for value in state.values()),
                "nonfinite original Adam moment/state; stop without optimizer repair")


def flatten_record(record):
    """Lossless fixed-key flattening for compact CSV batch diagnostics."""
    result = {}
    def visit(prefix, value):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(prefix + "__" + key if prefix else key, item)
        else:
            require(value is None or isinstance(value, (str, bool, int, float)), "unexpected diagnostic payload")
            if isinstance(value, float):
                require(math.isfinite(value), "nonfinite diagnostic scalar")
            result[prefix] = value
    visit("", record)
    return result

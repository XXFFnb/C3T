"""Exactly original Top1 mask/sign/reduction; change ONLY the rival within each lawful slot."""
from .common import require, local_seed


def select_slot_rivals(y, attributes, mask, hard, seed, epoch, step):
    import torch
    require(mask.shape == (len(y), 112) and hard.shape == y.shape and not hard.requires_grad, "wrong evidence dimensions")
    # Only lawful selected slots are enumerated; unknown and U positions are never supplied to sampling.
    positions = mask.detach().cpu().nonzero(as_tuple=False)
    selected = hard.detach()[:, None].expand(-1, 112).clone()
    fallback = torch.zeros_like(mask)
    counts = torch.zeros_like(mask, dtype=torch.long)
    if len(positions):
        ys = y.detach().cpu()[positions[:, 0]]
        ks = positions[:, 1]
        states, reliable = attributes["states"].detach().cpu(), attributes["reliable"].detach().cpu()
        sy = states[ys, ks]
        require(reliable[ys, ks].all() and ((sy == 0) | (sy == 1)).all(), "selected true-class state is not reliable binary")
        classes = torch.arange(200)
        candidates = reliable[:, ks].T & (states[:, ks].T == (1 - sy)[:, None]) & (classes[None, :] != ys[:, None])
        old = hard.detach().cpu()[positions[:, 0]]
        require(candidates[torch.arange(len(positions)), old].all(), "hard rival absent from lawful candidates; stop, no new labels")
        alternatives = candidates & (classes[None, :] != old[:, None])
        has_alternative = alternatives.any(1)
        pool = torch.where(has_alternative[:, None], alternatives, candidates)
        generator = torch.Generator(device="cpu").manual_seed(local_seed(seed, epoch, step))
        draw = torch.multinomial(pool.to(torch.float32), num_samples=1, replacement=False, generator=generator).squeeze(1)
        require(pool[torch.arange(len(draw)), draw].all() and (draw != ys).all()
            and torch.equal(draw == old, ~has_alternative), "rival is illegal or avoidable Top1 fallback occurred")
        device = y.device
        i, k = positions[:, 0].to(device), ks.to(device)
        selected[i, k] = draw.to(device)
        fallback[i, k] = (~has_alternative).to(device)
        counts[i, k] = pool.sum(1).to(device)
    return selected.detach(), fallback, counts


def objective(mode, model, outputs, y, targets, legal, attributes, seed, epoch, step):
    import torch
    from torch.nn import functional as F
    from c3t.method import extra_loss
    require(mode in ("HARD", "RANDOM_MATCHED"), "no other experiment arm")
    hard_loss, hard = extra_loss("D", model, outputs, y, targets, legal, attributes)
    mask = hard["mask"]
    n = len(y)
    if mode == "HARD":
        rivals = hard["rival"][:, None].expand(-1, 112)
        fallback, counts = torch.zeros_like(mask), torch.zeros_like(mask, dtype=torch.long)
        q, v, loss = hard["q"], hard["w"], hard_loss
    else:
        rivals, fallback, counts = select_slot_rivals(y, attributes, mask, hard["rival"], seed, epoch, step)
        weight = model.core.c2y_model[0].weight.detach().reshape(200, 112, 32)
        concept = torch.arange(112, device=y.device)[None, :]
        v = weight[y] - weight[rivals, concept]
        q = (v * hard["delta"]).sum(-1)
        loss = F.softplus(-hard["t"][mask] * q[mask]).mean() if bool(mask.any()) else (
            outputs["positive"][:n].sum() + outputs["negative"][:n].sum()) * 0
    require(torch.isfinite(loss) and torch.isfinite(q).all() and not v.requires_grad and not rivals.requires_grad,
            "invalid auxiliary loss/detach")
    concept = torch.arange(112, device=y.device)[None, :]
    sr = attributes["states"][rivals, concept]
    reliable = attributes["reliable"][rivals, concept]
    sy = attributes["states"][y]
    require((reliable[mask]).all() and ((sy - sr)[mask] == hard["t"][mask]).all()
        and (rivals[mask] != y[:, None].expand_as(mask)[mask]).all(), "selected rival violates original polarity/permissions")
    with torch.no_grad():
        scores = outputs["logits"][:n].detach().clone()
        scores.scatter_(1, y[:, None], float("-inf"))
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(1, 201, device=y.device).expand(n, -1))
        rank = ranks.gather(1, rivals)
        require((rank[mask] >= 1).all() and (rank[mask] <= 199).all(), "selected rival rank includes the true class")
    bundle = dict(hard, q=q, w=v, v=v, c3t=loss, mode=mode, slot_rival=rivals,
        fallback_mask=fallback, candidate_count=counts, slot_rank=rank, base_legal=legal,
        correct_D_loss=hard_loss, correct_D_bundle=hard, ft_seed=seed, epoch=epoch, step=step)
    # Legacy loop's row-wise rival counters refer ONLY to the Top1 mask reference, never to sampled rivals.
    require(torch.equal(bundle["mask"], hard["mask"]) and torch.equal(bundle["t"], hard["t"]), "same-state mask/sign mismatch")
    return loss, bundle


def analytical_context_gradient(bundle):
    import torch
    factor = torch.zeros_like(bundle["q"])
    mask = bundle["mask"]
    if bool(mask.any()):
        factor[mask] = -bundle["t"][mask] * torch.sigmoid(-bundle["t"][mask] * bundle["q"].detach()[mask]) / mask.sum()
    return factor[:, :, None] * bundle["v"]


def route_gate(model, outputs, y, bundle, named, atol=1e-6, rtol=1e-5):
    """Test each slot against the ACTUAL linear native head, not a fictitious one-rival margin."""
    import torch
    from torch.nn import functional as F
    from c3t.method import grad_groups
    n = len(y)
    p = outputs["p"][:n].detach().clone().requires_grad_(True)
    positive, negative = outputs["positive"][:n].detach(), outputs["negative"][:n].detach()
    z = model.core.compute_concept_embedding(positive, negative, p)
    layer = model.core.c2y_model[0]
    scores = F.linear(z.flatten(1), layer.weight.detach(), None if layer.bias is None else layer.bias.detach())
    index = torch.arange(n, device=y.device)
    # Different concepts may use different rivals. Extract the diagonal partials of their respective full-logit margins.
    columns = []
    for k in range(112):
        partial, = torch.autograd.grad((scores[index, y] - scores[index, bundle["slot_rival"][:, k]]).sum(), p, retain_graph=k != 111)
        columns.append(partial[:, k])
    observed_q = torch.stack(columns, 1)
    torch.testing.assert_close(observed_q, bundle["q"].detach(), atol=atol, rtol=rtol)
    keys = ("positive", "negative", "p", "z", "logits")
    grads = torch.autograd.grad(bundle["c3t"], [outputs[k] for k in keys] + [v for _, v in named], retain_graph=True, allow_unused=True)
    expected = torch.zeros_like(outputs["positive"])
    expected[:n] = analytical_context_gradient(bundle)
    torch.testing.assert_close(grads[0], expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(grads[1], -expected, atol=atol, rtol=rtol)
    require(all(g is None for g in grads[2:5]) and (grads[0][n:] == 0).all()
        and (grads[0][:n][~bundle["mask"]] == 0).all(), "auxiliary reached p/z/logits, secondary or forbidden positions")
    for (name, _), grad in zip(named, grads[5:]):
        if name.startswith(("core.c2y_model.", "core.concept_prob_generators.")):
            require(grad is None, "auxiliary directly reached detached classifier or independent probability generator")
    norms, unused = grad_groups(named, grads[5:])
    return dict(status="PASS", eligible_slots=int(bundle["mask"].sum()),
        q_derivative_max_abs=float((observed_q - bundle["q"].detach()).abs().max()), unscaled_C3T_group_norms=norms,
        unused_parameter_tensors=unused, actual_per_slot_rival_derivative_checked=True,
        head_and_probability_generator_C3T_gradients_absent=True, primary_legal_selected_slots_only=True)


def diagnostic(outputs, bundle, n):
    from c3t.method import diagnostics
    mask = bundle["mask"]
    count = int(mask.sum())
    fallback = int(bundle["fallback_mask"].sum())
    report = diagnostics(outputs, bundle, n)
    report.update(actual_rivals_are_per_concept=True, Top1_rival_field_is_mask_reference_only=True,
        same_state_HARD_slots=int(bundle["correct_D_bundle"]["mask"].sum()), sampled_slots=count,
        fallback_to_Top1_slots=fallback, fallback_to_Top1_fraction=fallback / count if count else None,
        changed_rival_slots=int((mask & (bundle["slot_rival"] != bundle["rival"][:, None])).sum()),
        sampled_rival_rank_mean=float(bundle["slot_rank"][mask].double().mean()) if count else None,
        sampled_rival_rank_min=int(bundle["slot_rank"][mask].min()) if count else None,
        sampled_rival_rank_max=int(bundle["slot_rank"][mask].max()) if count else None,
        candidate_count_mean=float(bundle["candidate_count"][mask].double().mean()) if count else None,
        same_state_HARD_loss=float(bundle["correct_D_loss"].detach()),
        rival_sampling_seed=local_seed(bundle["ft_seed"], bundle["epoch"], bundle["step"]))
    return report

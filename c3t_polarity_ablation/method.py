"""Original Top-1 evidence, with ONLY the requested sign or rival manipulation."""
import hashlib
from .common import require


def local_seed(purpose, seed, epoch, step):
    require(purpose in ("SHUFFLE", "RANDOM_RIVAL") and seed in (0, 1, 2, 3)
        and 1 <= epoch <= 20 and 1 <= step <= 75, "invalid fixed RNG coordinates")
    value = f"c3t-polarity-v1|{purpose}|{seed}|{epoch}|{step}".encode("ascii")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**63)


def shuffled_signs(t, mask, seed, epoch, step):
    import torch
    generator = torch.Generator(device="cpu").manual_seed(local_seed("SHUFFLE", seed, epoch, step))
    count = int(mask.sum())
    permutation = torch.randperm(count, generator=generator, device="cpu").to(t.device)
    result = t.detach().clone()
    result[mask] = t.detach()[mask][permutation]
    require(torch.equal(result[~mask], t.detach()[~mask])
        and torch.equal(result[mask].sort().values, t.detach()[mask].sort().values), "shuffle changed sign histogram or unselected slots")
    return result


def random_rivals(y, seed, epoch, step, classes=200):
    import torch
    require(classes == 200, "only original CUB200 classes are registered")
    generator = torch.Generator(device="cpu").manual_seed(local_seed("RANDOM_RIVAL", seed, epoch, step))
    draw = torch.randint(0, classes - 1, (len(y),), generator=generator, device="cpu")
    labels = y.detach().cpu()
    rival = (draw + (draw >= labels).long()).to(y.device)
    require((rival != y).all() and not rival.requires_grad and ((rival >= 0) & (rival < classes)).all(), "invalid random rival")
    return rival


def _reduce(q, t, mask, outputs, n):
    from torch.nn import functional as F
    return F.softplus(-t[mask] * q[mask]).mean() if bool(mask.any()) else (
        outputs["positive"][:n].sum() + outputs["negative"][:n].sum()) * 0


def objective(variant, model, outputs, y, targets, legal, attribute, seed, epoch, step):
    import torch
    from c3t.method import extra_loss as original_extra, direction as original_direction
    require(variant in ("D", "FLIP", "SHUFFLE", "RANDOM_RIVAL"), "unknown ablation arm")
    original_loss, original = original_extra("D", model, outputs, y, targets, legal, attribute)
    bundle = dict(original)
    if variant == "RANDOM_RIVAL":
        rival = random_rivals(y, seed, epoch, step)
        bundle.update(original_direction(model, outputs, y, attribute, rival=rival))
        valid = torch.isfinite(targets) & ((targets == 0) | (targets == 1))
        bundle["mask"] = legal[:, None] & valid & bundle["class_opposite"] & (targets == attribute["states"][y])
    original_t = bundle["t"].detach().clone()
    t = original_t.clone()
    if variant == "FLIP":
        t[bundle["mask"]] = -t[bundle["mask"]]
    elif variant == "SHUFFLE":
        t = shuffled_signs(original_t, bundle["mask"], seed, epoch, step)
    bundle["t"] = t.detach()
    loss = original_loss if variant == "D" else _reduce(bundle["q"], bundle["t"], bundle["mask"], outputs, len(y))
    require(torch.isfinite(loss), "nonfinite auxiliary loss; no repair")
    if variant in ("D", "FLIP", "SHUFFLE"):
        require(torch.equal(bundle["mask"], original["mask"]) and torch.equal(bundle["rival"], original["rival"])
            and torch.equal(bundle["q"], original["q"]) and torch.equal(bundle["w"], original["w"]), "sign arm changed evidence or coverage")
    bundle.update(c3t=loss, original_t=original_t, v=bundle["w"], variant=variant,
        correct_D_loss=original_loss, correct_D_bundle=original, base_legal=legal,
        ft_seed=seed, epoch=epoch, step=step,
        sign_changed_slots=int(((bundle["t"] != original_t) & bundle["mask"]).sum()),
        valid_slots=int(bundle["mask"].sum()), D_valid_slots=int(original["mask"].sum()))
    return loss, bundle


def analytical_context_gradient(bundle):
    import torch
    factor = torch.zeros_like(bundle["q"])
    mask = bundle["mask"]
    if bool(mask.any()):
        factor[mask] = -bundle["t"][mask] * torch.sigmoid(-bundle["t"][mask] * bundle["q"].detach()[mask]) / mask.sum()
    return factor.unsqueeze(-1) * bundle["w"]


def diagnostic(outputs, bundle, n):
    import torch
    from c3t.method import diagnostics
    report = diagnostics(outputs, bundle, n)
    mask, correct = bundle["mask"], bundle["correct_D_bundle"]["mask"]
    report.update(ablation_variant=bundle["variant"], correct_D_on_same_state_loss=float(bundle["correct_D_loss"].detach()),
        correct_D_on_same_state_slots=int(correct.sum()), actual_auxiliary_slots=int(mask.sum()),
        actual_positive_signs=int((mask & (bundle["t"] == 1)).sum()), actual_negative_signs=int((mask & (bundle["t"] == -1)).sum()),
        changed_sign_slots=bundle["sign_changed_slots"], valid_signs_unchanged=bundle["sign_changed_slots"] == 0,
        auxiliary_valid_fraction_of_legal_slots=int(mask.sum()) / (int(bundle["base_legal"].sum()) * 112) if bool(bundle["base_legal"].any()) else None,
        shuffle_seed=local_seed("SHUFFLE", bundle["ft_seed"], bundle["epoch"], bundle["step"]) if bundle["variant"] == "SHUFFLE" else None,
        random_rival_seed=local_seed("RANDOM_RIVAL", bundle["ft_seed"], bundle["epoch"], bundle["step"]) if bundle["variant"] == "RANDOM_RIVAL" else None)
    return report

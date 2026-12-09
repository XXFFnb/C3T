"""Small synthetic CPU modules only. No real backbone, data, checkpoint or optimizer updates."""
from .common import require, local_seed


def run(p):
    import os
    import random
    import torch
    from torch.nn import functional as F
    from c3t.method import extra_loss, derivative_and_route_gate
    from concept_consistent_reweight.native import base_objective
    from .method import objective, route_gate, analytical_context_gradient, select_slot_rivals, diagnostic
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU smoke must hide CUDA before torch import")
    torch.set_num_threads(2)
    dtype, n = torch.float64, 4
    generator = torch.Generator(device="cpu").manual_seed(613031)
    class ToyCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.concept_context_generators = torch.nn.ModuleList([
                torch.nn.Sequential(torch.nn.Linear(4, 64), torch.nn.ReLU()) for _ in range(112)])
            self.concept_prob_generators = torch.nn.ModuleList([torch.nn.Linear(64, 1)])
            self.c2y_model = torch.nn.Sequential(torch.nn.Linear(3584, 200))
        def compute_concept_embedding(self, positive, negative, probability):
            return negative + probability[:, :, None] * (positive - negative)
    class ToyStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = ToyCore()
            self.adapter = torch.nn.Sequential(torch.nn.LayerNorm(4), torch.nn.Linear(4, 4))
        def forward(self, value):
            value = value + self.adapter(value)
            contexts = torch.stack([layer(value) for layer in self.core.concept_context_generators], 1)
            positive, negative = contexts[:, :, :32], contexts[:, :, 32:]
            probability = self.core.concept_prob_generators[0](contexts).squeeze(-1).sigmoid()
            z = self.core.compute_concept_embedding(positive, negative, probability)
            return dict(positive=positive, negative=negative, p=probability, z=z, logits=self.core.c2y_model(z.flatten(1)))
    saved = torch.random.get_rng_state().clone()
    try:
        torch.random.default_generator.manual_seed(613033)
        model = ToyStudent().double().eval()
    finally:
        torch.random.set_rng_state(saved)
    with torch.no_grad():
        model.core.c2y_model[0].bias.zero_(); model.core.c2y_model[0].bias[199] = 1000.
    outputs = model(torch.randn((2 * n, 4), generator=generator, dtype=dtype))
    y = torch.arange(n)
    legal = torch.tensor([True, False, True, True])
    pattern = (torch.arange(112) % 2).long()
    states = pattern.repeat(200, 1)
    reliable = torch.zeros((200, 112), dtype=torch.bool)
    reliable[:4] = True
    for cls in (10, 11, 199):
        states[cls] = 1 - pattern; reliable[cls] = True
    reliable[10:12, 0] = False  # Exactly one lawful rival -> mandatory, recorded fallback.
    reliable[199, 1] = False   # This original Top1 slot is not eligible and must never be added.
    reliable[:4, 3] = False
    attributes = dict(states=states, reliable=reliable)
    targets = states[y].to(dtype).clone(); targets[:, 2] = 1 - targets[:, 2]
    targets[~legal] = float("nan")
    named = list(model.named_parameters()); variables = [v for _, v in named]
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    hard, old = extra_loss("D", model, outputs, y, targets, legal, attributes)
    hard_again, hb = objective("HARD", model, outputs, y, targets, legal, attributes, 0, 1, 1)
    torch.testing.assert_close(hard, hard_again, atol=0, rtol=0)
    first = torch.autograd.grad(hard, variables, retain_graph=True, allow_unused=True)
    second = torch.autograd.grad(hard_again, variables, retain_graph=True, allow_unused=True)
    for a, b in zip(first, second):
        require((a is None) == (b is None), "original HARD dependency changed")
        if a is not None:
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    derivative_and_route_gate(model, outputs, y, old, named)
    rng, python_rng = torch.random.get_rng_state().clone(), random.getstate()
    records = []
    for seed in range(4):
        loss, bundle = objective("RANDOM_MATCHED", model, outputs, y, targets, legal, attributes, seed, 1, 1)
        _, repeated = objective("RANDOM_MATCHED", model, outputs, y, targets, legal, attributes, seed, 1, 1)
        require(torch.equal(bundle["mask"], old["mask"]) and torch.equal(bundle["t"], old["t"])
            and torch.equal(bundle["slot_rival"], repeated["slot_rival"]), "mask/sign/budget or private determinism changed")
        mask = bundle["mask"]
        require(int(mask.sum()) == 327 and int(bundle["fallback_mask"].sum()) == 3
            and int((mask & (bundle["slot_rival"] != old["rival"][:, None])).sum()) == 324
            and (bundle["candidate_count"][mask & ~bundle["fallback_mask"]] == 2).all(), "known CPU candidate/fallback fixture mismatch")
        route = route_gate(model, outputs, y, bundle, named, p["CPU_algebra_atol"], p["CPU_algebra_rtol"])
        grads = torch.autograd.grad(loss, [outputs["positive"], outputs["negative"]], retain_graph=True)
        expected = torch.zeros_like(outputs["positive"]); expected[:n] = analytical_context_gradient(bundle)
        torch.testing.assert_close(grads[0], expected, atol=p["CPU_algebra_atol"], rtol=p["CPU_algebra_rtol"])
        require(all(torch.isfinite(g).all() for g in grads), "nonfinite Context gradient")
        coefficient = -bundle["t"][mask] * torch.sigmoid(-bundle["t"][mask] * bundle["q"].detach()[mask]) / mask.sum()
        require(coefficient.numel() == old["mask"].sum(), "denominator/exposure mismatch")
        finite_errors = []
        for i, k in mask.nonzero(as_tuple=False)[:4].tolist():
            h = p["CPU_finite_difference_step"]
            delta = bundle["delta"].detach()
            plus, minus = delta.clone(), delta.clone()
            plus[i, k, 0] += h; minus[i, k, 0] -= h
            value = lambda d: F.softplus(-bundle["t"][mask] * (bundle["v"] * d).sum(-1)[mask]).mean()
            difference = (value(plus) - value(minus)) / (2 * h)
            torch.testing.assert_close(difference, expected[i, k, 0], atol=p["CPU_finite_difference_atol"], rtol=p["CPU_finite_difference_rtol"])
            finite_errors.append(float((difference - expected[i, k, 0]).abs()))
        altered_gradient = torch.autograd.grad(loss, variables, retain_graph=True, allow_unused=True)
        require(any(a is not None and b is not None and torch.count_nonzero(a - b) > 0 for a, b in zip(first, altered_gradient)),
                "changed rival fixture produced no auxiliary parameter-gradient change")
        records.append(dict(ft_seed=seed, valid_slots=int(mask.sum()), hard_slots=int(old["mask"].sum()),
            changed_rivals=324, fallback_slots=3, route=route, finite_difference_max_abs=max(finite_errors),
            diagnostics=diagnostic(outputs, bundle, n)))
    require(torch.equal(rng, torch.random.get_rng_state()) and python_rng == random.getstate(), "sampling changed global RNG")
    # A singleton legal pool must reproduce the old loss AND parameter gradients exactly.
    one_reliable = reliable.clone(); one_reliable[10:12] = False
    singleton = dict(states=states, reliable=one_reliable)
    reference, one_old = extra_loss("D", model, outputs, y, targets, legal, singleton)
    value, one = objective("RANDOM_MATCHED", model, outputs, y, targets, legal, singleton, 0, 1, 1)
    torch.testing.assert_close(value, reference, atol=0, rtol=0)
    require(torch.equal(one["slot_rival"][one["mask"]], one_old["rival"][:, None].expand_as(one["mask"])[one["mask"]])
        and torch.equal(one["fallback_mask"], one["mask"]), "singleton fallback is not exact")
    a = torch.autograd.grad(reference, variables, retain_graph=True, allow_unused=True)
    b = torch.autograd.grad(value, variables, retain_graph=True, allow_unused=True)
    for x, z in zip(a, b):
        require((x is None) == (z is None), "fallback dependency mismatch")
        if x is not None:
            torch.testing.assert_close(x, z, atol=0, rtol=0)
    empty, eb = objective("RANDOM_MATCHED", model, outputs, y, torch.full_like(targets, float("nan")),
        torch.zeros_like(legal), attributes, 0, 1, 1)
    require(float(empty.detach()) == 0 and not eb["mask"].any(), "empty supervision did not safely skip")
    route_gate(model, outputs, y, eb, named, p["CPU_algebra_atol"], p["CPU_algebra_rtol"])
    bad = dict(states=states, reliable=torch.zeros_like(reliable))
    try:
        select_slot_rivals(y, bad, old["mask"], old["rival"], 0, 1, 1)
    except RuntimeError as error:
        require("selected true-class state" in str(error), "unexpected illegal-candidate error")
    else:
        raise RuntimeError("illegal known mask silently accepted")
    config = dict(teacher_temperature=1, teacher_weight=.05, concept_weight=.1)
    teacher_logits = outputs["logits"].detach() + torch.randn(outputs["logits"].shape, generator=generator, dtype=dtype)
    base, _, _ = base_objective(outputs["p"], outputs["logits"], teacher_logits, y, targets, legal, torch.ones(n), config)
    bg = torch.autograd.grad(base, variables, retain_graph=True, allow_unused=True)
    for poison in (0., 1., float("nan")):
        altered = targets.clone(); altered[~legal] = poison
        other, _, _ = base_objective(outputs["p"], outputs["logits"], teacher_logits, y, altered, legal, torch.ones(n), config)
        torch.testing.assert_close(other, base, atol=0, rtol=0)
        og = torch.autograd.grad(other, variables, retain_graph=True, allow_unused=True)
        for a, b in zip(bg, og):
            require((a is None) == (b is None), "U poison changed base dependency")
            if a is not None:
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        if poison == poison:
            try:
                objective("RANDOM_MATCHED", model, outputs, y, altered, legal, attributes, 0, 1, 1)
            except RuntimeError as error:
                require("TRAIN-U concept target escaped sanitization" in str(error), "wrong U permission error")
            else:
                raise RuntimeError("TRAIN-U concepts admitted to auxiliary")
    extremes = torch.tensor([-1e6, 1e6], dtype=dtype, requires_grad=True)
    extreme_loss = F.softplus(extremes).mean()
    eg, = torch.autograd.grad(extreme_loss, extremes)
    require(torch.isfinite(extreme_loss) and torch.isfinite(eg).all() and all(v.grad is None for _, v in named)
        and all(torch.equal(value, initial[name]) for name, value in model.state_dict().items()), "numerical/state/update invariant failed")
    return dict(records=records, original_HARD_loss_and_parameter_gradients_exact=True,
        original_mask_sign_normalization_exact=True, correct_nonempty_candidate_and_fallback_tests=True,
        uniform_pool_is_unit_weight_categorical=True, singleton_recovers_HARD_exactly=True,
        analytical_autograd_and_central_finite_difference=True, all112_actual_head_slot_derivatives=True,
        auxiliary_probability_head_routes_absent=True, base_loss_and_U_poison_gradient_invariance=True,
        private_RNG_and_empty_set_and_extreme_softplus=True, optimizer_updates=0)

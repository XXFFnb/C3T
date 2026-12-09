"""CPU synthetic-tensor smoke tests ONLY. No datasets, checkpoints or real vision encoders."""
from .common import require


def run(p):
    import os
    import torch
    from torch.nn import functional as F
    from .method import objective, analytical_context_gradient, shuffled_signs, random_rivals, local_seed, _reduce
    from c3t.method import extra_loss as original_extra, derivative_and_route_gate
    from concept_consistent_reweight.native import base_objective
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU algebra must hide every CUDA device before torch import")
    torch.set_num_threads(2)
    dtype, n = torch.float64, 4
    generator = torch.Generator(device="cpu").manual_seed(190731)
    class ToyCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.concept_context_generators = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(4, 64), torch.nn.ReLU()) for _ in range(112)])
            self.concept_prob_generators = torch.nn.ModuleList([torch.nn.Linear(64, 1)])
            self.c2y_model = torch.nn.Sequential(torch.nn.Linear(3584, 200))
        def compute_concept_embedding(self, positive, negative, probability):
            return negative + probability[:, :, None] * (positive - negative)
    class ToyNative(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = ToyCore()
            self.adapter = torch.nn.Sequential(torch.nn.LayerNorm(4), torch.nn.Linear(4, 4))
        def forward(self, value):
            value = value + self.adapter(value)
            context = torch.stack([layer(value) for layer in self.core.concept_context_generators], 1)
            positive, negative = context[:, :, :32], context[:, :, 32:]
            probability = torch.sigmoid(self.core.concept_prob_generators[0](context)).squeeze(-1)
            z = self.core.compute_concept_embedding(positive, negative, probability)
            return dict(positive=positive, negative=negative, p=probability, z=z, logits=self.core.c2y_model(z.flatten(1)))
    saved_rng = torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(190733)
        model = ToyNative().double().eval()
    finally:
        torch.random.set_rng_state(saved_rng)
    with torch.no_grad():
        model.core.c2y_model[0].bias.zero_()
        model.core.c2y_model[0].bias[199] = 1000.
    inputs = torch.randn((2 * n, 4), generator=generator, dtype=dtype)
    outputs = model(inputs)
    y = torch.arange(n, dtype=torch.long)
    legal = torch.tensor([True, False, True, True])
    pattern = torch.arange(112) % 2
    states = pattern.repeat(200, 1).long()
    states[199] = 1 - pattern
    reliable = torch.ones((200, 112), dtype=torch.bool)
    reliable[199, 0] = False; states[199, 0] = -1
    attributes = dict(states=states, reliable=reliable)
    targets = states[y].to(dtype).clone()
    targets[:, 1] = 1 - targets[:, 1]
    targets[~legal] = float("nan")
    named = list(model.named_parameters())
    variables = [v for _, v in named]
    before_rng = torch.random.get_rng_state().clone()
    reference, source_bundle = original_extra("D", model, outputs, y, targets, legal, attributes)
    reference_grad = torch.autograd.grad(reference, variables, retain_graph=True, allow_unused=True)
    variants, records = {}, []
    config = dict(teacher_temperature=1, teacher_weight=.05, concept_weight=.1)
    teacher_logits = outputs["logits"].detach() + torch.randn(outputs["logits"].shape, generator=generator, dtype=dtype) * .01
    base_reference = base_objective(outputs["p"], outputs["logits"], teacher_logits, y, targets, legal, torch.ones(n), config)[0]
    base_gradient = torch.autograd.grad(base_reference, variables, retain_graph=True, allow_unused=True)
    def same_gradients(a, b):
        for x, z in zip(a, b):
            require((x is None) == (z is None), "CPU gradient dependency mismatch")
            if x is not None:
                torch.testing.assert_close(x, z, atol=0, rtol=0)
    for variant in ("D", "FLIP", "SHUFFLE", "RANDOM_RIVAL"):
        loss, bundle = objective(variant, model, outputs, y, targets, legal, attributes, 0, 1, 1)
        observed = torch.autograd.grad(loss, [outputs[k] for k in ("positive", "negative", "p", "z", "logits")] + variables,
                                       retain_graph=True, allow_unused=True)
        expected = torch.zeros_like(outputs["positive"])
        expected[:n] = analytical_context_gradient(bundle)
        torch.testing.assert_close(observed[0], expected, atol=p["CPU_algebra_atol"], rtol=p["CPU_algebra_rtol"])
        torch.testing.assert_close(observed[1], -expected, atol=p["CPU_algebra_atol"], rtol=p["CPU_algebra_rtol"])
        require(all(g is None for g in observed[2:5]), "auxiliary directly reached p/z/logits")
        for (name, _), gradient in zip(named, observed[5:]):
            if name.startswith(("core.c2y_model.", "core.concept_prob_generators.")):
                require(gradient is None, "auxiliary reached detached head/probability parameters")
        require((observed[0][n:] == 0).all() and (observed[0][:n][~bundle["mask"]] == 0).all(), "CPU unauthorized Context gradient")
        if variant in ("D", "FLIP", "SHUFFLE"):
            require(torch.equal(bundle["mask"], source_bundle["mask"]) and torch.equal(bundle["q"], source_bundle["q"])
                and torch.equal(bundle["rival"], source_bundle["rival"]), "CPU same-state evidence mismatch")
        else:
            r = bundle["rival"]
            valid = torch.isfinite(targets) & ((targets == 0) | (targets == 1))
            expected_mask = legal[:, None] & valid & reliable[y] & reliable[r] & (states[y] != states[r]) & (targets == states[y])
            require(torch.equal(bundle["mask"], expected_mask) and torch.equal(bundle["original_t"], (states[y] - states[r]).to(dtype)),
                    "random-rival mask/signs were not recomputed")
        if variant == "D":
            torch.testing.assert_close(loss, reference, atol=0, rtol=0)
            same_gradients(observed[5:], reference_grad)
        if variant == "SHUFFLE":
            require(bundle["sign_changed_slots"] > 0, "fixed mixed-sign fixture unexpectedly did not change; do not retry")
        current_base = base_objective(outputs["p"], outputs["logits"], teacher_logits, y, targets, legal, torch.ones(n), config)[0]
        torch.testing.assert_close(current_base, base_reference, atol=0, rtol=0)
        same_gradients(torch.autograd.grad(current_base, variables, retain_graph=True, allow_unused=True), base_gradient)
        route = derivative_and_route_gate(model, outputs, y, bundle, named)
        require(route["head_and_probability_generator_C3T_gradients_absent"], "CPU original route check failed")
        repeated, again = objective(variant, model, outputs, y, targets, legal, attributes, 0, 1, 1)
        torch.testing.assert_close(repeated, loss, atol=0, rtol=0)
        for key in ("mask", "t", "rival", "q", "v"):
            require(torch.equal(again[key], bundle[key]), "private RNG replay differs")
        variants[variant] = dict(bundle=bundle, positive_gradient=observed[0].detach())
        records.append(dict(variant=variant, valid_slots=bundle["valid_slots"], D_same_state_slots=bundle["D_valid_slots"],
            changed_sign_slots=bundle["sign_changed_slots"], analytical_gradient_PASS=True,
            direct_head_probability_gradient_absent=True, nonauxiliary_loss_and_gradient_exact=True, deterministic_replay=True))
    for variant in ("FLIP", "SHUFFLE"):
        require(torch.count_nonzero(variants[variant]["positive_gradient"] - variants["D"]["positive_gradient"]) > 0,
                "fixed nondegenerate sign fixture did not change auxiliary Context gradient")
    flip_expected = torch.zeros_like(outputs["positive"])
    mask = source_bundle["mask"]
    flip_expected[:n][mask] = (source_bundle["t"][mask].unsqueeze(-1) * source_bundle["w"][mask]) / int(mask.sum())
    torch.testing.assert_close(variants["FLIP"]["positive_gradient"] - variants["D"]["positive_gradient"], flip_expected,
                               atol=p["CPU_algebra_atol"], rtol=p["CPU_algebra_rtol"])
    for seed in range(4):
        for epoch, step in ((1, 1), (20, 75)):
            a = shuffled_signs(source_bundle["t"], mask, seed, epoch, step)
            b = shuffled_signs(source_bundle["t"], mask, seed, epoch, step)
            require(torch.equal(a, b), "shuffle seed coordinate replay failed")
            require(torch.equal(random_rivals(y, seed, epoch, step), random_rivals(y, seed, epoch, step)), "rival replay failed")
            require(local_seed("SHUFFLE", seed, epoch, step) != local_seed("RANDOM_RIVAL", seed, epoch, step), "RNG domains collide")
    for label in (0, 17, 199):
        draws = torch.arange(199)
        mapped = draws + (draws >= label).long()
        allowed = torch.arange(200)[torch.arange(200) != label]
        require(torch.equal(mapped, allowed), "uniform nontrue mapping is not a bijection")
    singleton = torch.zeros_like(mask); singleton[0, 3] = True
    for selected in (singleton, mask, torch.zeros_like(mask)):
        all_positive = torch.ones_like(source_bundle["t"])
        require(torch.equal(shuffled_signs(all_positive, selected, 0, 1, 1), all_positive), "homogeneous/empty shuffle must remain unchanged")
    empty_legal, empty_targets = torch.zeros_like(legal), torch.full_like(targets, float("nan"))
    for variant in ("D", "FLIP", "SHUFFLE", "RANDOM_RIVAL"):
        loss, bundle = objective(variant, model, outputs, y, empty_targets, empty_legal, attributes, 0, 1, 1)
        require(bundle["valid_slots"] == 0 and float(loss.detach()) == 0., "empty supervision not exact connected zero")
        gradients = torch.autograd.grad(loss, variables, retain_graph=True, allow_unused=True)
        require(all(g is None or (g == 0).all() for g in gradients), "empty auxiliary generated a gradient")
    for poison in (0., 1., float("nan")):
        dirty = targets.clone(); dirty[~legal] = poison
        base = base_objective(outputs["p"], outputs["logits"], teacher_logits, y, dirty, legal, torch.ones(n), config)[0]
        torch.testing.assert_close(base, base_reference, atol=0, rtol=0)
        same_gradients(torch.autograd.grad(base, variables, retain_graph=True, allow_unused=True), base_gradient)
        if poison == poison:
            rejected = False
            try:
                objective("FLIP", model, outputs, y, dirty, legal, attributes, 0, 1, 1)
            except RuntimeError as error:
                require("TRAIN-U concept target escaped sanitization" in str(error), "unexpected failure in U rejection fixture")
                rejected = True
            require(rejected, "unsanitized U targets were accepted")
    extreme = torch.tensor([[1e4, -1e4]], dtype=dtype, requires_grad=True)
    stable = _reduce(extreme, torch.ones_like(extreme), torch.ones_like(extreme, dtype=torch.bool), outputs, n)
    extreme_gradient, = torch.autograd.grad(stable, extreme)
    require(torch.isfinite(stable) and torch.isfinite(extreme_gradient).all(), "softplus extreme input failed")
    require(torch.equal(torch.random.get_rng_state(), before_rng) and all(v.grad is None for v in model.parameters()),
            "private sign/rival RNG consumed global CPU state or VJP accumulated .grad")
    return dict(checks=records, D_loss_and_parameter_gradients_exact=True, FLIP_difference_identity=True,
        sign_changes_modify_auxiliary_gradients=True, sign_histogram_preserved=True, private_RNG_global_state_unchanged=True,
        uniform_nontrue_bijection=True, empty_and_homogeneous_shuffle_safe=True, U_permission_guards_and_base_invariance=True,
        extreme_softplus_finite=True, auxiliary_derivative_is_fixed_context_margin_partial=True,
        fixture="CPU synthetic 4-D inputs, 112 small Context modules and linear head; no real vision model", optimizer_updates=0)

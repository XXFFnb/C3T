"""Original FT arithmetic; consolidate finite checks and parallelize seeds."""
from pathlib import Path
from ..common import ROOT, require, sha


def extension_identity():
    return dict(
        implementation='awa2_ft_original_arithmetic_parallel_v2',
        source={str(p.relative_to(ROOT)): sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        formal_batch_size=64, precision='FP32_no_AMP_no_TF32',
        unchanged_optimizer_and_losses=True,
        original_context_forward_preserved=True,
        experimental_context_batching_enabled=False,
        concurrency='four independent seed processes; all B/C/D/M in every seed',
        equivalence_tolerance=dict(atol=3e-6, rtol=3e-5),
    )


def from_features(core, feature):
    import torch
    import torch.nn.functional as F
    generators = core.concept_context_generators
    weight = torch.cat([g[0].weight for g in generators], dim=0)
    bias = torch.cat([g[0].bias for g in generators])
    contexts = generators[0][1](F.linear(feature, weight, bias).reshape(-1, 85, 64))
    p = core.sigmoid(core.concept_prob_generators[0](contexts).squeeze(-1))
    positive, negative = contexts[..., :32], contexts[..., 32:]
    z = core.compute_concept_embedding(positive, negative, p)
    _, logits = core.predict_task_from_concept_embedding(z)
    return dict(positive=positive, negative=negative, p=p, z=z, logits=logits)


def supported(core):
    import torch
    require(core.shared_prob_gen and len(core.concept_context_generators) == 85,
            'unsupported FT concept interface')
    require(all(type(g[0]) is torch.nn.Linear and g[0].weight.shape == (64, 1000)
                and type(g[1]) is torch.nn.LeakyReLU and g[1].negative_slope == .01
                for g in core.concept_context_generators), 'unsupported context generator')


def install():
    from .. import models, runtime
    original_features = models.from_features
    original_gradients = models.checked_gradients
    original_identity = runtime.identity

    def checked_gradients(model, record=False):
        if record:
            return original_gradients(model, record=True)
        import torch
        gradients = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                require(parameter.grad is None, 'frozen parameter received gradient: ' + name)
            else:
                require(parameter.grad is not None, 'missing gradient: ' + name)
                gradients.append(parameter.grad.detach().reshape(-1))
        require(gradients and torch.isfinite(torch.cat(gradients)).all(),
                'nonfinite gradient; no clipping or repair')
        return {}

    def identity(args, out, stage, **extra):
        value = original_identity(args, out, stage, **extra)
        if stage == 'finetune':
            value['execution_extension'] = extension_identity()
        return value

    models.checked_gradients = checked_gradients
    runtime.identity = identity
    from .. import engine
    engine.checked_gradients = checked_gradients
    return original_features

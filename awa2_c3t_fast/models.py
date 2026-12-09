"""Same native modules, parameter layout and FP32 graph; fewer diagnostics."""
import copy
import torch
from clean_baseline.sscbm import CleanSSCBM, normalized_pseudo_concepts
from awa2_c3t_generalization.stagea_model import AwA2StageA
from .common import require


class SinglePassStageA(AwA2StageA):
    def _forward(self, x, *args, **kwargs):
        require(kwargs.get('latent') is None, 'single-pass route requires image input')
        self._current_image, self._layer4_map = x, None
        kwargs.update(output_interventions=True, output_embeddings=True)
        try:
            values = CleanSSCBM._forward(self, x, *args, **kwargs)
            self.effective_intervention_mask, self.last_contexts = values[4], values[5:7]
            return values
        finally:
            self._current_image = self._layer4_map = None

    def unlabeled_image_encoder(self, x):
        require(x is self._current_image and self._layer4_map is not None,
                'missing current-image frozen layer4 map')
        return self.fc(self._layer4_map.transpose(1, 3))


def use_single_pass(model):
    require(type(model) is AwA2StageA, 'unexpected StageA class')
    model.__class__ = SinglePassStageA
    def capture(module, args, output):
        require(model._current_image is not None and not output.requires_grad,
                'frozen image route unexpectedly carries gradients')
        model._layer4_map = output
    model.pre_concept_model.layer4.register_forward_hook(capture)
    return model


def stagea_loss(model, batch):
    x, y, c, legal, nbr_c, nbr_w = batch
    require(legal.dtype == torch.bool and torch.isnan(c[~legal]).all(), 'U targets not sanitized')
    values = model._forward(x, c=c, y=y, l=legal, train=True)
    p, _, spatial, logits = values[:4]
    ce = model.loss_task(logits, y)
    bce_l = model.loss_concept_labeled(p[legal], c[legal]) if legal.any() else p.sum()*0
    bce_u = spatial.sum()*0
    if (~legal).any():
        pseudo = normalized_pseudo_concepts(nbr_c, nbr_w)  # Same validated arithmetic, no scalar diagnostics.
        bce_u = model.loss_concept_unlabeled(spatial[~legal].float(), pseudo[~legal])
    loss = ce + model.concept_loss_weight_labeled*bce_l + model.concept_loss_weight_unlabeled*bce_u
    mask = model.effective_intervention_mask
    require(not torch.count_nonzero(mask[~legal]), 'unauthorized U intervention')
    return loss, torch.stack([loss.detach(), ce.detach(), bce_l.detach(), bce_u.detach()])


def checked_gradients(model, record=False):
    flags, grouped = [], {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            require(p.grad is None, 'frozen parameter received gradient: '+name)
            continue
        require(p.grad is not None, 'missing gradient: '+name)
        flags.append(torch.isfinite(p.grad).all())
        if record:
            group = ('context' if 'concept_context_generators.' in name else 'probability'
                     if 'concept_prob_generators.' in name else 'head' if 'c2y_model.' in name else
                     'adapter' if 'adapter.' in name else 'spatial')
            grouped.setdefault(group, []).append(p.grad.detach().double().square().sum())
    require(flags and torch.stack(flags).all(), 'nonfinite gradient; no clipping or repair')
    # Preserve original per-tensor reduction then Python summation for sampled norms.
    if record:
        names, lengths = list(grouped), [len(v) for v in grouped.values()]
        host = torch.stack([x for v in grouped.values() for x in v]).cpu().tolist()
        result, offset = {}, 0
        for name, length in zip(names, lengths):
            result[name] = sum(host[offset:offset+length])**.5
            offset += length
        return result
    return {}


class Student(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        core.requires_grad_(False)
        for name, p in core.named_parameters():
            p.requires_grad_(name.startswith(('concept_context_generators.', 'concept_prob_generators.', 'c2y_model.')))
        # Match the original unused Linear initialization's RNG isolation.
        with torch.random.fork_rng(devices=[]):
            self.adapter = torch.nn.Sequential(torch.nn.LayerNorm(768, eps=1e-5), torch.nn.Linear(768, 512))
            torch.nn.init.zeros_(self.adapter[1].weight)
            torch.nn.init.zeros_(self.adapter[1].bias)
        self.train()

    def train(self, mode=True):
        super().train(False)  # Original CUB FT keeps all module/BN modes eval.
        return self

    def forward(self, pool, dino):
        # Frozen FC must stay in autograd: adapter gets gradients through it.
        feature = self.core.pre_concept_model.fc(pool + self.adapter(dino))
        return from_features(self.core, feature)


def from_features(core, feature):
    contexts, probs = [], []
    for generator in core.concept_context_generators:
        context = generator(feature)
        contexts.append(context.unsqueeze(1))
        probs.append(core.sigmoid(core.concept_prob_generators[0](context)))
    contexts, p = torch.cat(contexts, 1), torch.cat(probs, -1)
    positive, negative = contexts[..., :32], contexts[..., 32:]
    z = core.compute_concept_embedding(positive, negative, p)
    _, logits = core.predict_task_from_concept_embedding(z)
    return dict(positive=positive, negative=negative, p=p, z=z, logits=logits)


def ft_optimizer(student):
    native, head, adapter = [], [], list(student.adapter.parameters())
    for name, p in student.core.named_parameters():
        if p.requires_grad:
            (head if name.startswith('c2y_model.') else native).append(p)
    require(sum(p.numel() for p in student.parameters() if p.requires_grad) == 5976819,
            'FT parameter count changed')
    return torch.optim.Adam([dict(params=native, lr=1e-5), dict(params=head, lr=1e-4),
                             dict(params=adapter, lr=1e-4)], betas=(.9,.999), eps=1e-8, weight_decay=0)


def ft_loss(student, teacher, raw, device, attribute, arm):
    from awa2_c3t_generalization.objective import base_terms, extra_loss
    pool, dino, y, targets, legal = [x.to(device, non_blocking=True) for x in raw[:5]]
    pool = torch.cat([pool[:,0], pool[:,1]])
    dino = torch.cat([dino[:,0], dino[:,1]])
    outputs = student(pool, dino)
    with torch.no_grad():
        teacher_logits = from_features(teacher, teacher.pre_concept_model.fc(pool))['logits']
    base = base_terms(outputs, teacher_logits, y, targets, legal)
    aux, bundle = extra_loss(arm, student.core.c2y_model[0], outputs, y, targets, legal, attribute)
    loss = base['total'] + .1*aux
    terms = torch.stack([loss.detach(), base['ce'].detach(), base['kl'].detach(), base['bce'].detach(), aux.detach()])
    return loss, terms, bundle

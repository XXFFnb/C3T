"""Synthetic CPU-only check of the production E3 loss and gradient audit."""
import torch
from torch import nn

import awa2_c3t_fast.models as fast_models
from .train import C3T_WEIGHT, EXTRA_BCE_WEIGHT, objective


class SyntheticStudent(nn.Module):
    def __init__(self, batch, classes, concepts, width):
        super().__init__()
        self.positive = nn.Parameter(torch.randn(2*batch, concepts, width))
        self.negative = nn.Parameter(torch.randn(2*batch, concepts, width))
        self.probability_logits = nn.Parameter(torch.randn(2*batch, concepts))
        core = nn.Module()
        core.c2y_model = nn.ModuleList([
            nn.Linear(concepts*width, classes, bias=False)])
        self.core = core

    def forward(self, pool, dino):
        probability = self.probability_logits.sigmoid()
        z = (probability.unsqueeze(-1)*self.positive
             - (1-probability.unsqueeze(-1))*self.negative)
        logits = self.core.c2y_model[0](z.flatten(1))
        return dict(positive=self.positive, negative=self.negative,
                    p=probability, z=z, logits=logits)


class SyntheticTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        encoder = nn.Module()
        encoder.fc = nn.Identity()
        self.pre_concept_model = encoder


def main():
    torch.manual_seed(731)
    batch, classes, concepts, width = 4, 5, 85, 32
    labels = torch.arange(batch, dtype=torch.long)
    legal = torch.ones(batch, dtype=torch.bool)
    states = torch.randint(0, 2, (classes, concepts), dtype=torch.int64)
    targets = states[labels].float()
    attribute = dict(states=states, reliable=torch.ones_like(states, dtype=torch.bool))
    student, teacher = SyntheticStudent(batch, classes, concepts, width), SyntheticTeacher()
    teacher_logits = torch.randn(2*batch, classes)
    original_from_features = fast_models.from_features
    fast_models.from_features = lambda core, feature: dict(logits=teacher_logits)
    try:
        raw = (torch.zeros(batch, 2, 512), torch.zeros(batch, 2, 768),
               labels, targets, legal)
        state = dict(start_updates=99, calls=0)
        loss, terms, bundle = objective(student, teacher, raw, torch.device('cpu'),
                                         attribute, state)
    finally:
        fast_models.from_features = original_from_features

    audit = bundle['component_gradient_audit']
    assert audit is not None and audit['update'] == 100 and bundle['count'] > 0
    torch.testing.assert_close(loss.detach(), terms[0])
    torch.testing.assert_close(terms[0], terms[1] + 0.05*terms[2]
        + 0.10*terms[3] + EXTRA_BCE_WEIGHT*terms[4] + C3T_WEIGHT*terms[5])
    norms = audit['weighted_component_norms']
    assert norms['weighted_C3T'] > 0 and audit['combined_weighted_BCE_norm'] > 0
    assert -1.000001 <= audit['weighted_C3T_vs_weighted_BCE_cosine'] <= 1.000001
    assert abs(float(bundle['loss_audit']['weighted_C3T'])
               - C3T_WEIGHT*float(terms[5])) < 1e-7
    print('E3_CPU_SMOKE_PASS', dict(valid_top3_triples=bundle['count'],
        weighted_CE_grad_norm=norms['CE'], weighted_KL_grad_norm=norms['weighted_KL'],
        combined_weighted_BCE_grad_norm=audit['combined_weighted_BCE_norm'],
        weighted_C3T_grad_norm=norms['weighted_C3T'],
        BCE_C3T_cosine=audit['weighted_C3T_vs_weighted_BCE_cosine']), flush=True)


if __name__ == '__main__':
    main()

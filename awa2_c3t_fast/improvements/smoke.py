"""Small deterministic CPU-only loss/gradient smoke test; no dataset I/O."""
import torch

from ..common import require
from awa2_c3t_generalization.objective import base_terms, evidence, labeled_bce
from .train import (CANDIDATES, component_gradients, compose_candidate_loss,
                    norm, dot)


def main():
    torch.manual_seed(417)
    n, classes, concepts, dim = 4, 5, 85, 32
    labels = torch.arange(n, dtype=torch.long)
    legal = torch.ones(n, dtype=torch.bool)
    states = torch.randint(0, 2, (classes, concepts), dtype=torch.int64)
    targets = states[labels].float()
    reliable = torch.ones_like(states, dtype=torch.bool)
    attribute = dict(states=states, reliable=reliable)

    positive = torch.randn(2*n, concepts, dim, requires_grad=True)
    negative = torch.randn(2*n, concepts, dim, requires_grad=True)
    probability_logits = (positive.mean(-1)+0.3*negative.mean(-1)).requires_grad_()
    probabilities = probability_logits.sigmoid()
    z = probabilities.unsqueeze(-1)*positive - (1-probabilities.unsqueeze(-1))*negative
    head = torch.nn.Linear(concepts*dim, classes, bias=False)
    logits = head(z.flatten(1))
    outputs = dict(positive=positive, negative=negative, p=probabilities,
                   z=z, logits=logits)
    teacher_logits = torch.randn_like(logits)
    teacher_logits.requires_grad_(False)

    base = base_terms(outputs, teacher_logits, labels, targets, legal)
    raw_bce = labeled_bce(probabilities[:n], targets, legal)
    top3 = evidence(head, outputs, labels, targets, legal, attribute, k=3)
    require(top3['count'] > 0 and 0 < top3['unique_slots'] <= top3['legal_L_concept_slots'],
            'synthetic Top-3 supervision coverage invalid')

    e1, e1_extra, e1_c3t = compose_candidate_loss(base['total'], raw_bce,
                                                   top3['loss'], 'E1')
    e2_005, e2_005_extra, e2_005_c3t = compose_candidate_loss(
        base['total'], raw_bce, top3['loss'], 'E2_L005')
    e2_0025, e2_0025_extra, e2_0025_c3t = compose_candidate_loss(
        base['total'], raw_bce, top3['loss'], 'E2_L0025')
    torch.testing.assert_close(e1, base['total']+0.10*raw_bce+0.10*top3['loss'])
    torch.testing.assert_close(e2_005, base['total']+0.05*top3['loss'])
    torch.testing.assert_close(e2_0025, base['total']+0.025*top3['loss'])
    require(float(e1_extra.detach()) > 0 and float(e2_005_extra.detach()) == 0
            and float(e2_0025_extra.detach()) == 0,
            'candidate-specific extra-BCE weights drifted')
    require(float(e1_c3t.detach()) > float(e2_005_c3t.detach())
            > float(e2_0025_c3t.detach()), 'candidate-specific C3T weights drifted')

    params = [positive, negative, probability_logits]
    gradients, norms = component_gradients({
        'weighted_BCE': 0.10*raw_bce,
        'C3T_010': 0.10*top3['loss'],
        'C3T_005': 0.05*top3['loss'],
        'C3T_0025': 0.025*top3['loss'],
    }, params)
    require(all(torch.isfinite(torch.tensor(value)) for value in norms.values()),
            'nonfinite smoke gradient norm')
    require(norms['C3T_005'] > 0 and norms['C3T_0025'] > 0,
            'weighted C3T gradient disappeared')
    require(abs(norms['C3T_005']/norms['C3T_010']-0.5) < 1e-6
            and abs(norms['C3T_0025']/norms['C3T_010']-0.25) < 1e-6,
            'C3T lambda did not linearly scale its gradient')
    bce_grad = gradients['weighted_BCE']
    c3t_grad = gradients['C3T_010']
    cosine = dot(bce_grad, c3t_grad)/(norm(bce_grad)*norm(c3t_grad))
    require(-1.000001 <= cosine <= 1.000001,
            'BCE/C3T gradient cosine outside valid range')
    print('CPU_SMOKE_PASS', dict(candidate_weights=CANDIDATES,
          valid_triples=top3['count'],
          unique_slots=top3['unique_slots'], legal_slots=top3['legal_L_concept_slots'],
          BCE_gradient_norm=norm(bce_grad), C3T_lambda_010_norm=norms['C3T_010'],
          BCE_C3T_cosine=cosine, C3T_lambda_005_ratio=norms['C3T_005']/norms['C3T_010'],
          C3T_lambda_0025_ratio=norms['C3T_0025']/norms['C3T_010']), flush=True)


if __name__ == '__main__':
    main()

"""Same executed StageA1 KD mathematics, with explicit A/B names for this replication."""
from c3t_strong_teacher_kd.method import forward as fixed_forward, gradient_audit as fixed_gradient_audit

MAPPING = {"A": "B_KD", "B": "C3T_KD"}


def forward(arm, c, model, teacher, batch, features, targets, attrs, device):
    return fixed_forward(MAPPING[arm], c, model, teacher, batch, features, targets, attrs, device)


def gradient_audit(model, values, named, arm, require_effective=False):
    result = fixed_gradient_audit(model, values, named, MAPPING[arm], require_effective=require_effective)
    return dict(result, experiment_arm=arm, stagea_seed=0, finetune_seed=0)

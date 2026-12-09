"""Unchanged Concept-Faithful F0 native network; no contrastive mechanism."""
import math
import torch
from torch.nn import functional as F

from .audit import ROOT, TRAINABLE_PREFIXES, require, sha, verify_state


def restore_clean(config, source, seed, device):
    from torchvision.models import resnet34
    from clean_baseline.sscbm import CleanSSCBM
    require(sha(ROOT / source["checkpoint"]) == source["checkpoint_sha256"], "clean checkpoint SHA mismatch")
    packed = torch.load(ROOT / source["checkpoint"], map_location="cpu", weights_only=True)
    require(packed["epoch"] == 100 and packed["global_step"] == 7400
            and packed["protocol"] == f"clean-sscbm-stagea-seed{seed}-v1", "not this seed's clean Stage A endpoint")
    state = packed["state_dict"]
    require(len(state) == 450 and all(isinstance(v, torch.Tensor) for v in state.values()),
            "expected complete 450-tensor clean state")

    def architecture(output_dim=None):
        require(output_dim is None, "backbone architecture changed")
        return resnet34(weights=None)

    model = CleanSSCBM(n_concepts=112, n_tasks=200, emb_size=32,
        c_extractor_arch=architecture, shared_prob_gen=True, embedding_activation="leakyrelu",
        training_intervention_prob=.25, concept_loss_weight_labeled=1,
        concept_loss_weight_unlabeled=.1, weight_loss=state["loss_concept_labeled.weight"].clone(),
        task_class_weights=state.get("loss_task.weight"), optimizer="sgd", learning_rate=.01,
        weight_decay=5e-6, momentum=.9)
    model.load_state_dict(state, strict=True)
    verify_state(model, state)
    require(model.pre_concept_model.fc.out_features == 1000 and model.emb_size == 32
            and len(model.concept_context_generators) == 112 and len(model.concept_prob_generators) == 1,
            "native architecture mismatch")
    require(len(model.c2y_model) == 1 and isinstance(model.c2y_model[0], torch.nn.Linear)
            and model.c2y_model[0].in_features == 3584 and model.c2y_model[0].out_features == 200,
            "original linear head mismatch")
    model.eval().requires_grad_(False)
    return model.to(device), state


def configure_student(model):
    model.eval().requires_grad_(False)
    for module in (model.concept_context_generators, model.concept_prob_generators, model.c2y_model):
        module.requires_grad_(True)
    for name, param in model.named_parameters():
        require(param.requires_grad == name.startswith(TRAINABLE_PREFIXES), "trainable scope mismatch: " + name)
    assert_frozen_modes(model)
    return [(name, p) for name, p in model.named_parameters() if p.requires_grad]


def assert_frozen_modes(model, teacher=False):
    require(not model.training and not model.pre_concept_model.training, "model/backbone must stay eval")
    require(all(not m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)),
            "BN running buffers are not frozen")
    require(all(not p.requires_grad and p.grad is None for p in model.pre_concept_model.parameters()),
            "backbone parameter is trainable/has gradient")
    if teacher:
        require(all(not p.requires_grad and p.grad is None for p in model.parameters()), "Teacher is trainable")


def native_forward(model, images):
    """Exact task dependency graph from SSCBM._forward, without its unused spatial branch.

    no_grad applies ONLY to frozen ResNet34. Contexts, p and z retain autograd.
    No GT/intervention/adapter/synthetic features enter this function.
    """
    with torch.no_grad():
        features = model.pre_concept_model(images)
    contexts, probabilities = [], []
    for index, context_gen in enumerate(model.concept_context_generators):
        context = context_gen(features)
        prob_gen = model.concept_prob_generators[0 if model.shared_prob_gen else index]
        probabilities.append(model.sigmoid(prob_gen(context)))
        contexts.append(context.unsqueeze(1))
    p = torch.cat(probabilities, dim=-1)
    context = torch.cat(contexts, dim=1)
    positive, negative = context[:, :, :model.emb_size], context[:, :, model.emb_size:]
    # Original arithmetic also preserves C0 numerical replay: z = e- + p(e+ - e-).
    z = model.compute_concept_embedding(positive, negative, p)
    _, logits = model.predict_task_from_concept_embedding(z)
    require(z.shape[1:] == (112, 32) and logits.shape[1] == 200, "native output shape mismatch")
    return p, z, logits


def check_original_path(model, images, native_outputs, config):
    """Read-only equivalence gate; caller runs under torch.no_grad()."""
    p, z, logits = native_outputs
    original = model._forward(images, train=False, output_embeddings=True)
    torch.testing.assert_close(p, original[0], atol=config["replay_p_atol"], rtol=0)
    torch.testing.assert_close(z.flatten(1), original[1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits, original[3], atol=config["replay_logits_atol"], rtol=config["replay_logits_rtol"])
    require(torch.equal(logits.argmax(1), original[3].argmax(1)), "native/original task decisions differ")
    return float((logits - original[3]).abs().max())


def base_objective(p, logits, teacher_logits, labels, concept_targets, concept_L, raw_weights, config):
    """Only per-image task CE changes; KL and primary-L BCE remain the F0 terms."""
    n = len(labels)
    require(raw_weights.shape == (n,) and not raw_weights.requires_grad
            and torch.isfinite(raw_weights).all() and ((raw_weights == 1) | (raw_weights == 2)).all(),
            "invalid/differentiable sample weights")
    normalized = raw_weights / raw_weights.mean()
    torch.testing.assert_close(normalized.mean(), torch.ones((), device=normalized.device), atol=1e-6, rtol=0)
    primary, secondary = logits[:n], logits[n:]
    ce_primary = F.cross_entropy(primary, labels, reduction="none")
    ce_secondary = F.cross_entropy(secondary, labels, reduction="none")
    ce = ((ce_primary * normalized).mean() + (ce_secondary * normalized).mean()) / 2
    t = config["teacher_temperature"]
    teacher_kl = F.kl_div(F.log_softmax(logits / t, dim=1), F.softmax(teacher_logits / t, dim=1),
                         reduction="batchmean") * (t * t)
    if bool(concept_L.any()):
        target = concept_targets[concept_L]
        bce = F.binary_cross_entropy(p[:n][concept_L], target)
    else:
        bce = p[:n].sum() * 0
    total = ce + config["teacher_weight"] * teacher_kl + config["concept_weight"] * bce
    # Detach scalar log receipts only. The returned total and native p/z keep
    # their original autograd graph for the one actual backward call.
    terms = dict(CE=ce.detach().item(), unweighted_CE=((ce_primary.mean() + ce_secondary.mean()) / 2).detach().item(),
        TeacherKL=teacher_kl.detach().item(), ConceptBCE_L=bce.detach().item(),
        raw_weight_mean=float(raw_weights.mean()), normalized_weight_mean=float(normalized.mean()),
        normalized_weight_min=float(normalized.min()), normalized_weight_max=float(normalized.max()))
    return total, terms, normalized


def group_gradient_norms(named_parameters, gradients):
    sums = {prefix[:-1]: 0. for prefix in TRAINABLE_PREFIXES}
    for (name, _), gradient in zip(named_parameters, gradients):
        if gradient is None:
            continue
        require(torch.isfinite(gradient).all(), "nonfinite gradient: " + name)
        group = next(prefix[:-1] for prefix in TRAINABLE_PREFIXES if name.startswith(prefix))
        sums[group] += float(gradient.double().square().sum())
    return {key: math.sqrt(value) for key, value in sums.items()}


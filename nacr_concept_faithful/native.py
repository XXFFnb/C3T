"""Original SSCBM native modules; the only new objective is masked rival CE."""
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


def masked_vectors(values, indices):
    """Both student [B,C,D] and Teacher candidates [B,K,C,D] use this exact map."""
    require(indices.ndim == 2 and indices.shape[1] == 10, "exactly ten concept slots required")
    if values.ndim == 3:
        selected = values.gather(1, indices[:, :, None].expand(-1, -1, values.shape[-1]))
        vector = selected.flatten(1)
    else:
        require(values.ndim == 4, "invalid candidate embedding rank")
        selected = values.gather(2, indices[:, None, :, None].expand(-1, values.shape[1], -1, values.shape[-1]))
        vector = selected.flatten(2)
    require(torch.isfinite(vector).all() and (vector.norm(dim=-1) > 1e-12).all(),
            "invalid/zero masked native vector")
    return F.normalize(vector, p=2, dim=-1, eps=1e-12)


def rival_contrast(z, labels, rivals, indices, prototypes, temperature=.1):
    require(rivals.shape == (len(labels), 5) and not (rivals == labels[:, None]).any(), "invalid five TRAIN rivals")
    require(not prototypes.requires_grad and prototypes.shape == (200, 112, 32), "Teacher prototypes must be frozen")
    candidates = torch.cat([labels[:, None], rivals], dim=1)
    anchor = masked_vectors(z, indices)
    targets = masked_vectors(prototypes[candidates], indices)
    similarity = torch.einsum("bd,bkd->bk", anchor, targets)
    loss = F.cross_entropy(similarity / temperature, torch.zeros(len(labels), dtype=torch.long, device=z.device))
    negative = similarity[:, 1:]
    conditional = F.softmax(negative / temperature, dim=1)
    effective = (-(conditional * conditional.clamp_min(1e-12).log()).sum(1)).exp()
    stats = dict(positive_similarity=float(similarity[:, 0].mean()),
        negative_similarity_mean=float(negative.mean()), negative_similarity_max=float(negative.max(1).values.mean()),
        positive_minus_hardest_negative=float((similarity[:, 0] - negative.max(1).values).mean()),
        effective_negative_count=float(effective.mean()), negative_slots=5, concept_slots=10,
        prototype_retrieval_accuracy=float((similarity.argmax(1) == 0).float().mean()))
    return loss, stats


def base_objective(p, logits, teacher_logits, labels, concept_targets, concept_L, config):
    n = len(labels)
    primary, secondary = logits[:n], logits[n:]
    ce = (F.cross_entropy(primary, labels) + F.cross_entropy(secondary, labels)) / 2
    t = config["teacher_temperature"]
    teacher_kl = F.kl_div(F.log_softmax(logits / t, dim=1), F.softmax(teacher_logits / t, dim=1),
                         reduction="batchmean") * (t * t)
    # Concept GT supervises ONLY the unchanged C0 primary view and legal L rows.
    # U is NaN; secondary-view probabilities never enter this BCE.
    if bool(concept_L.any()):
        target = concept_targets[concept_L]
        bce = F.binary_cross_entropy(p[:n][concept_L], target)
    else:
        bce = p[:n].sum() * 0
    total = ce + config["teacher_weight"] * teacher_kl + config["concept_weight"] * bce
    return total, dict(CE=float(ce), TeacherKL=float(teacher_kl), ConceptBCE_L=float(bce))


def group_gradient_norms(named_parameters, gradients):
    sums = {prefix[:-1]: 0. for prefix in TRAINABLE_PREFIXES}
    for (name, _), gradient in zip(named_parameters, gradients):
        if gradient is None:
            continue
        require(torch.isfinite(gradient).all(), "nonfinite gradient: " + name)
        group = next(prefix[:-1] for prefix in TRAINABLE_PREFIXES if name.startswith(prefix))
        sums[group] += float(gradient.double().square().sum())
    return {key: math.sqrt(value) for key, value in sums.items()}


def matched_mask_probe(z, p, labels, rivals, fn_mask, fr_mask, prototypes, named_parameters, config):
    """FR/FN at IDENTICAL weights, images, negatives; no optimizer or extra image pass.

    All three arms run the same diagnostic once per epoch on their first batch.
    This does not accumulate .grad and is excluded from the objective.
    """
    n = len(labels)
    inputs = [z, p] + [param for _, param in named_parameters]
    losses, stats, gradients = {}, {}, {}
    for mode, mask in (("FN", fn_mask), ("FR", fr_mask)):
        loss, stats[mode] = rival_contrast(z[n:], labels, rivals, mask, prototypes, config["contrast_temperature"])
        losses[mode] = float(loss)
        gradients[mode] = torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)
        for key in ("concept_context_generators", "concept_prob_generators"):
            norm = group_gradient_norms(named_parameters, gradients[mode][2:])[key]
            require(norm > 0, "RivalContrast has no generator gradient: " + mode + "/" + key)
    rows = []
    groups = {"strong_native_z": [0], "native_probability": [1]}
    for prefix in TRAINABLE_PREFIXES[:2]:
        groups[prefix[:-1]] = [i + 2 for i, (name, _) in enumerate(named_parameters) if name.startswith(prefix)]
    for group, positions in groups.items():
        aa = bb = dot = delta = 0.
        for index in positions:
            ga, gb = gradients["FN"][index], gradients["FR"][index]
            if ga is None and gb is None:
                continue
            ga = torch.zeros_like(inputs[index]) if ga is None else ga
            gb = torch.zeros_like(inputs[index]) if gb is None else gb
            require(torch.isfinite(ga).all() and torch.isfinite(gb).all(), "nonfinite mask probe gradient")
            ga, gb = ga.double(), gb.double()
            aa += float(ga.square().sum()); bb += float(gb.square().sum())
            dot += float((ga * gb).sum()); delta += float((ga - gb).square().sum())
        require(aa > 0 and bb > 0, "zero contrast gradient in matched mask probe: " + group)
        rows.append(dict(group=group, FN_gradient_l2=math.sqrt(aa), FR_gradient_l2=math.sqrt(bb),
            FN_minus_FR_gradient_l2=math.sqrt(delta), gradient_cosine=dot / math.sqrt(aa * bb),
            FN_loss=losses["FN"], FR_loss=losses["FR"],
            FN_negative_similarity=stats["FN"]["negative_similarity_mean"],
            FR_negative_similarity=stats["FR"]["negative_similarity_mean"],
            FN_effective_negatives=stats["FN"]["effective_negative_count"],
            FR_effective_negatives=stats["FR"]["effective_negative_count"],
            gradient_weight_in_training=config["rival_weight"], concept_slots=10, negative_slots=5))
    return rows

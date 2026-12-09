"""Differentiable, non-spatial concept representation repair for Phase 3B."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def native_concept_forward(model, images):
    """Use the SSCBM native context/probability/task route without spatial FC."""
    backbone_modes = [(module, module.training) for module in model.pre_concept_model.modules()]
    if not any(parameter.requires_grad for parameter in model.pre_concept_model.parameters()):
        model.pre_concept_model.eval()
    try:
        backbone_representation = model.pre_concept_model(images)
    finally:
        for module, training in backbone_modes:
            module.training = training
    contexts = []
    probabilities = []
    for index, generator in enumerate(model.concept_context_generators):
        context = generator(backbone_representation)
        probability_generator = model.concept_prob_generators[0 if model.shared_prob_gen else index]
        contexts.append(context.unsqueeze(1))
        probabilities.append(model.sigmoid(probability_generator(context)))
    contexts = torch.cat(contexts, dim=1)
    probabilities = torch.cat(probabilities, dim=-1)
    positive = contexts[:, :, :model.emb_size]
    negative = contexts[:, :, model.emb_size:]
    embedding = model.compute_concept_embedding(positive, negative, probabilities)
    _, logits = model.predict_task_from_concept_embedding(embedding)
    return {
        "base_concept_probs": probabilities,
        "base_pos_embeddings": positive,
        "base_neg_embeddings": negative,
        "base_concept_embedding": embedding,
        "base_task_logits": logits,
    }


def transport_concept_probabilities(base_probabilities, target_prototype, concept_mask, alpha):
    if base_probabilities.shape != target_prototype.shape or base_probabilities.shape != concept_mask.shape:
        raise ValueError("Base probabilities, target prototype and D mask must have the same shape")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("Fixed transport alpha must be in [0, 1]")
    if not torch.isfinite(base_probabilities).all() or not torch.isfinite(target_prototype).all():
        raise ValueError("Nonfinite concept probabilities or target prototype")
    if not ((base_probabilities >= 0) & (base_probabilities <= 1)).all():
        raise ValueError("Base prediction is outside the probability range")
    if not ((target_prototype >= 0) & (target_prototype <= 1)).all():
        raise ValueError("Target prototype is outside the probability range")
    if not ((concept_mask == 0) | (concept_mask == 1)).all():
        raise ValueError("D must be a binary, non-adaptive concept mask")
    selected = base_probabilities + float(alpha) * (target_prototype - base_probabilities)
    return torch.where(concept_mask.bool(), selected.clamp(0.0, 1.0), base_probabilities)


def differentiable_concept_repair_forward(model, base_images, target_prototype, concept_mask, alpha=0.725):
    base = native_concept_forward(model, base_images)
    repaired = transport_concept_probabilities(base["base_concept_probs"], target_prototype, concept_mask, alpha)
    embedding = model.compute_concept_embedding(base["base_pos_embeddings"], base["base_neg_embeddings"], repaired)
    _, logits = model.predict_task_from_concept_embedding(embedding)
    return {
        **base,
        "synthetic_concept_probs": repaired,
        "synthetic_concept_embedding": embedding,
        "synthetic_task_logits": logits,
    }


def masked_concept_mean(values, concept_mask):
    counts = concept_mask.sum(dim=1)
    per_sample = (values * concept_mask).sum(dim=1) / counts.clamp_min(1)
    return per_sample.mean()


def concept_repair_losses(outputs, target_prototype, concept_mask, target_labels, base_labels, pair_margin=1.0):
    repaired = outputs["synthetic_concept_probs"]
    repair_matrix = F.binary_cross_entropy(repaired.clamp(1e-6, 1 - 1e-6), target_prototype, reduction="none")
    repair_loss = masked_concept_mean(repair_matrix, concept_mask)
    non_selected_loss = masked_concept_mean((repaired - outputs["base_concept_probs"]).abs(), 1 - concept_mask)
    logits = outputs["synthetic_task_logits"]
    indices = torch.arange(len(target_labels), device=logits.device)
    margins = logits[indices, target_labels] - logits[indices, base_labels]
    pair_loss = F.relu(float(pair_margin) - margins).mean()
    return {"repair_D_loss": repair_loss, "non_D_preservation_loss": non_selected_loss, "pair_margin_loss": pair_loss, "pair_margins": margins}

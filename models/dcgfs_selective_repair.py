"""Phase 3C static selective transport and native non-D teacher preservation."""

import torch
import torch.nn.functional as F

from models.dcgfs_concept_repair import masked_concept_mean, native_concept_forward


def selective_repair_forward(model, base_images, target_prototype, concept_mask, strengths):
    base = native_concept_forward(model, base_images)
    probabilities = base["base_concept_probs"]
    if probabilities.shape != target_prototype.shape or strengths.shape != probabilities.shape or concept_mask.shape != probabilities.shape:
        raise ValueError("Selective transport requires equal [batch, concept] shapes")
    if not torch.isfinite(strengths).all() or not ((strengths >= 0) & (strengths <= 1)).all():
        raise ValueError("Static concept strengths must be finite probabilities")
    if strengths.requires_grad:
        raise ValueError("Phase 3C strengths are preregistered constants, not a learnable gate")
    if not ((concept_mask == 0) | (concept_mask == 1)).all() or (strengths[~concept_mask.bool()] != 0).any():
        raise ValueError("Strengths must have exactly the selected concept support")
    if not torch.isfinite(target_prototype).all() or not ((target_prototype >= 0) & (target_prototype <= 1)).all():
        raise ValueError("Invalid target probabilities")
    transported = probabilities + strengths * (target_prototype - probabilities)
    repaired = torch.where(concept_mask.bool(), transported.clamp(0, 1), probabilities)
    embedding = model.compute_concept_embedding(base["base_pos_embeddings"], base["base_neg_embeddings"], repaired)
    _, logits = model.predict_task_from_concept_embedding(embedding)
    return {**base, "synthetic_concept_probs": repaired, "synthetic_concept_embedding": embedding, "synthetic_task_logits": logits}


def selective_repair_losses(outputs, target_prototype, concept_mask, teacher_probabilities=None):
    repaired = outputs["synthetic_concept_probs"]
    repair = masked_concept_mean(F.binary_cross_entropy(repaired.clamp(1e-6, 1 - 1e-6), target_prototype, reduction="none"), concept_mask)
    teacher_loss = repaired.new_zeros(())
    if teacher_probabilities is not None:
        if teacher_probabilities.requires_grad or teacher_probabilities.shape != repaired.shape:
            raise ValueError("Teacher probabilities must be frozen native predictions of the same base images")
        teacher_loss = masked_concept_mean((outputs["base_concept_probs"] - teacher_probabilities).abs(), 1 - concept_mask)
    return {"repair_D_loss": repair, "non_D_teacher_loss": teacher_loss}

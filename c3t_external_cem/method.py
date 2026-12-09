"""Official vendored CEM architecture with an explicit TRAIN-L-only joint objective."""
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from .common import ROOT, require, sha, pretrained_file


class TrainImages(Dataset):
    def __init__(self, rows, labels, legal, targets):
        self.rows, self.labels, self.legal, self.targets = rows, labels, legal, targets
        # Same transform FAMILY/order as clean_baseline.cub.load_clean_data, not F0 fine-tuning.
        self.transform = transforms.Compose([
            transforms.ColorJitter(brightness=32 / 255, saturation=(.5, 1.5)),
            transforms.RandomResizedCrop(299), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize([.5] * 3, [2] * 3),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.rows[i]["path"]) as image:
            x = self.transform(image.convert("RGB"))
        # Never read self.targets[U], whose storage is deliberately NaN.
        target = torch.as_tensor(self.targets[i].copy()) if self.legal[i] else torch.zeros(112)
        return x, int(self.labels[i]), target, bool(self.legal[i]), i


def concept_weights(targets, legal):
    import numpy as np
    selected = targets[legal]
    require(selected.shape == (600, 112) and np.isfinite(selected).all(), "not the certified L600 concepts")
    positive = selected.astype(np.float64).sum(0)
    require((positive > 0).all(), "zero-positive concept; stop, do not invent a weight policy")
    # BCELoss(weight=...) weights BOTH binary terms, not just positives.
    return (600 / positive - 1).astype(np.float32)


def fresh_model(p, weights, device):
    import inspect
    from torchvision.models import resnet34
    from cem.models.cem import ConceptEmbeddingModel
    from clean_baseline.pretrained_verification import verify_pretrained_state
    require(torch.cuda.is_available() and device.type == "cuda", "owner CUDA required; no fallback")
    require(inspect.getfile(ConceptEmbeddingModel) == str(ROOT / "cem/cem/models/cem.py"),
            "wrong installed/vendored CEM module")
    path = pretrained_file()
    require(sha(path) == p["pins"]["resnet34_sha256"], "local official ImageNet weights missing/changed")
    packed = torch.load(path, map_location="cpu", weights_only=True)

    def architecture(output_dim=None):
        require(output_dim is None, "unexpected official CEM feature request")
        backbone = resnet34(weights=None)
        result = backbone.load_state_dict(packed, strict=True)
        require(not result.missing_keys and not result.unexpected_keys, "strict ImageNet load failed")
        verify_pretrained_state(backbone, packed)
        return backbone

    model = ConceptEmbeddingModel(n_concepts=112, n_tasks=200, emb_size=32,
        c_extractor_arch=architecture, shared_prob_gen=True, embedding_activation="leakyrelu",
        c2y_layers=[], training_intervention_prob=.25, concept_loss_weight=1, task_loss_weight=1,
        weight_loss=torch.tensor(weights, dtype=torch.float32), optimizer="sgd",
        learning_rate=.01, weight_decay=5e-6, momentum=.9,
        lr_scheduler_factor=.1, lr_scheduler_patience=10,
        intervention_policy=None, output_interventions=False, output_latent=False)
    verify_pretrained_state(model.pre_concept_model, packed)
    require(type(model) is ConceptEmbeddingModel and all(v.requires_grad for v in model.parameters()),
            "wrong model or trainable scope")
    require(model.pre_concept_model.fc.weight.shape == (1000, 512)
            and len(model.concept_context_generators) == 112
            and len(model.concept_prob_generators) == 1
            and model.c2y_model[0].weight.shape == (200, 3584)
            and len(model.c2y_model) == 1, "original CEM path dimensions differ")
    require(not any("spatial" in name or "adapter" in name for name, _ in model.named_parameters()),
            "SSCBM/DINO modules must not be added")
    return model.to(device)


def objective(model, x, y, concepts, legal):
    require(model.training and legal.dtype == torch.bool and concepts.shape == (len(y), 112),
            "wrong training call/permissions")
    # Only L values are indexed or validated. U may contain arbitrary values/NaN in the technical check.
    safe = torch.zeros_like(concepts)
    if bool(legal.any()):
        selected = concepts[legal]
        require(torch.isfinite(selected).all() and ((selected == 0) | (selected == 1)).all(), "invalid authorized concept GT")
        safe[legal] = selected
    random_slots = torch.bernoulli(model.ones * .25).to(device=x.device, dtype=torch.bool)
    mask = legal[:, None] & random_slots[None, :]
    outputs = model._forward(x, c=safe, train=True, intervention_idxs=mask, output_embeddings=True)
    probability, embedding, logits = outputs[:3]
    require(not bool(model._intervention_idxs[~legal].any()), "TRAIN-U intervention is forbidden")
    ce = F.cross_entropy(logits, y)
    bce = model.loss_concept(probability[legal], safe[legal]) if bool(legal.any()) else probability.sum() * 0
    loss = ce + bce
    require(torch.isfinite(loss), "nonfinite CEM loss; no automatic numerical/algorithm change")
    return loss, dict(CE=ce, ConceptBCE_L=bce), outputs, mask


def native(model, images):
    require(not model.training, "native evaluation must be eval/no GT")
    outputs = model._forward(images, train=False, output_embeddings=True)
    p, z, logits, positive, negative = outputs
    reconstructed = positive * p.unsqueeze(-1) + negative * (1 - p.unsqueeze(-1))
    torch.testing.assert_close(z.flatten(1), reconstructed.flatten(1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits, model.c2y_model(reconstructed.flatten(1)), atol=3e-4, rtol=1e-5)
    require(p.shape[1:] == (112,) and z.flatten(1).shape[1:] == (3584,)
            and logits.shape[1:] == (200,) and all(torch.isfinite(v).all() for v in outputs),
            "invalid official CEM native outputs")
    return p, logits


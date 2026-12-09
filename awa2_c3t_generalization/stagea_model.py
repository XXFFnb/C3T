"""Actual SSCBM modules with dynamic AwA2 geometry and permanently frozen visual path."""
import hashlib
import io
import random
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import Dataset

from .common import require, resource_path, sha
from .stagea_runtime import array_digest, tensor_digest
from clean_baseline.sscbm import CleanSSCBM

TRAINABLE_PREFIXES = ("concept_context_generators.", "concept_prob_generators.", "c2y_model.", "fc.")


class AwA2StageA(CleanSSCBM):
    def train(self, mode=True):
        super().train(mode)
        self.pre_concept_model.eval()
        return self

    def _forward(self, *args, **kwargs):
        kwargs["output_interventions"] = True
        kwargs["output_embeddings"] = True
        values = super()._forward(*args, **kwargs)
        self.observed = tuple(v.detach().clone() for v in values[:4])
        self.effective_intervention_mask = values[4]
        self.last_contexts = values[5:7]
        return values


def seed_zero():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def construct_core(factory, weights):
    from clean_baseline.construction import construct_clean_model
    cfg = dict(architecture="SemiSupervisedConceptEmbeddingModel", emb_size=32,
        shared_prob_gen=True, embedding_activation="leakyrelu", c2y_layers=[],
        training_intervention_prob=.25, concept_loss_weight_labeled=1,
        concept_loss_weight_unlabeled=.1, weight_loss=True, c_extractor_arch=factory,
        learning_rate=.01, weight_decay=5e-6, optimizer="sgd")
    seed_zero()
    model = construct_clean_model(85, 50, cfg, imbalance=weights)
    model.__class__ = AwA2StageA
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(TRAINABLE_PREFIXES))
    model.train()
    assert_scope(model)
    return model


def assert_scope(model):
    require(model.n_concepts == 85 and model.n_tasks == 50 and model.emb_size == 32,
            "Not the approved AwA2 model")
    require(model.pre_concept_model.fc.weight.shape == (1000, 512)
            and model.c2y_model[0].weight.shape == (50, 2720)
            and len(model.concept_context_generators) == 85
            and len(model.concept_prob_generators) == 1, "Native interface changed")
    for g in model.concept_context_generators:
        require(g[0].weight.shape == (64, 1000), "Not a pair of native 32-D contexts")
    for name, param in model.named_parameters():
        require(param.requires_grad == name.startswith(TRAINABLE_PREFIXES), "StageA trainable scope changed: " + name)
    require(not model.pre_concept_model.training
            and all(not module.training for module in model.pre_concept_model.modules()
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)), "Frozen visual BN entered train mode")
    count = sum(param.numel() for param in model.parameters() if param.requires_grad)
    require(count == 5597971, "Native trainable parameter count changed")
    return dict(trainable_parameters=count, total_parameters=sum(v.numel() for v in model.parameters()),
                classifier_shape=[50, 2720], context_shape=[85, 2, 32], all_visual_BN_eval=True)


def fresh_model(p, concept_weights, device):
    from torchvision.models import resnet34
    from clean_baseline.pretrained_verification import verify_pretrained_state
    spec = p["resources"]["resnet34"]
    path = resource_path(spec["path"])
    require(sha(path) == spec["sha256"], "Official ImageNet ResNet34 identity changed")
    raw = torch.load(path, map_location="cpu", weights_only=True)

    def local_resnet34(pretrained=True):
        require(pretrained is True, "Unexpected backbone construction")
        backbone = resnet34(weights=None)
        backbone.load_state_dict(raw, strict=True)
        verify_pretrained_state(backbone, raw)
        return backbone

    model = construct_core(local_resnet34, concept_weights)
    verify_pretrained_state(model.pre_concept_model, raw)
    require(len(model.state_dict()) == 396, "Unexpected AwA2 ResNet34/native state layout")
    initial = tensor_digest(model.state_dict())
    return model.to(device), initial


def native_forward(model, images):
    """GT-free native task path for interface replay, using the preserved FC."""
    backbone = model.pre_concept_model
    with torch.no_grad():
        value = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        value = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(value))))
        pooled = torch.flatten(backbone.avgpool(value), 1)
        features = backbone.fc(pooled)
    contexts = torch.stack([g(features) for g in model.concept_context_generators], dim=1)
    p = model.sigmoid(model.concept_prob_generators[0](contexts).squeeze(-1))
    positive, negative = contexts[..., :32], contexts[..., 32:]
    z = model.compute_concept_embedding(positive, negative, p)
    head_input, logits = model.predict_task_from_concept_embedding(z)
    require(head_input.shape[1] == 2720 and torch.equal(head_input, z.flatten(1)), "Native task path changed")
    return dict(positive=positive, negative=negative, p=p, z=z, logits=logits, pooled=pooled)


def knn_from_features(features, legal):
    from sklearn.metrics.pairwise import cosine_distances
    require(features.ndim == 2 and np.isfinite(features).all() and legal.dtype == bool
            and len(legal) == len(features) and int(legal.sum()) >= 3, "Invalid visual KNN inputs")
    reference = np.flatnonzero(legal)
    distance = cosine_distances(features, features[reference])
    # Stable ties use ascending legal TRAIN row ID. No task labels enter this function.
    local = np.argsort(distance, axis=1, kind="stable")[:, :3]
    chosen = np.take_along_axis(distance, local, axis=1)
    weights = 1 / (chosen + 1e-6)
    weights /= weights.sum(1, keepdims=True)
    global_indices = reference[local]
    require(np.isfinite(weights).all() and (weights >= 0).all() and np.all(legal[global_indices])
            and np.allclose(weights.sum(1), 1, atol=1e-6, rtol=0), "KNN labels/normalization invalid")
    return dict(reference_indices=reference, local_indices=local, global_indices=global_indices,
                distances=chosen, normalized_weights=weights)


class TrainImages(Dataset):
    def __init__(self, rows, contract, kind, knn=None, epoch=1):
        from torchvision import transforms
        self.rows, self.contract, self.kind, self.knn, self.epoch = rows, contract, kind, knn, epoch
        if kind == "knn":
            self.transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        else:
            require(kind == "stagea" and knn is not None, "Unsupported dataset path")
            self.transform = transforms.Compose([transforms.ColorJitter(brightness=32/255, saturation=(.5, 1.5)),
                transforms.RandomResizedCrop(299), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                transforms.Normalize([.5]*3, [2]*3)])
            require(np.all(contract["legal"][knn["global_indices"]]), "Unauthorized neighbor")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        row = self.rows[i]
        raw = Path(row["path"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["file_sha256"], "TRAIN image changed: " + row["image_id"])
        seed = int.from_bytes(hashlib.sha256(f"awa2-stagea0:{self.epoch}:{i}".encode()).digest()[:8], "big") % (2**63)
        with Image.open(io.BytesIO(raw)) as source:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)  # CPU only; never alter CUDA RNG for augmentation.
                x = self.transform(source.convert("RGB"))
        if self.kind == "knn":
            return i, x
        indices = self.knn["global_indices"][i]
        neighbor_targets = self.contract["targets"][indices]
        require(np.isfinite(neighbor_targets).all(), "KNN targets escaped L150 permissions")
        return (x, int(self.contract["labels"][i]), torch.from_numpy(self.contract["targets"][i].copy()),
                bool(self.contract["legal"][i]), torch.from_numpy(neighbor_targets.copy()),
                torch.from_numpy(self.knn["normalized_weights"][i].copy()), i, seed)


def batch_to_device(raw, device):
    values = [v.to(device) for v in raw[:6]]
    values[3] = values[3].bool()
    return tuple(values)


def gradients(model):
    sums = {name: 0. for name in ("context", "probability", "head", "spatial")}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            require(param.grad is None, "Frozen visual parameter received a gradient: " + name)
            continue
        require(param.grad is not None and torch.isfinite(param.grad).all(), "Missing/nonfinite gradient: " + name)
        group = ("context" if name.startswith("concept_context_generators.") else "probability"
                 if name.startswith("concept_prob_generators.") else "head" if name.startswith("c2y_model.") else "spatial")
        sums[group] += float(param.grad.detach().double().square().sum())
    return {name: value ** .5 for name, value in sums.items()}


def permission_probe(model, batch):
    """Zero updates: authorized output/loss/gradient equality with arbitrary U labels."""
    model.train()
    before = tensor_digest(model.state_dict())
    visual = tensor_digest(model.pre_concept_model.state_dict())
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if batch[0].is_cuda else None
    loss, terms = model._run_step(batch, 0, train=True)
    torch.testing.assert_close(loss.detach(), terms["task_loss"] + terms["c_loss_labeled"] + .1*terms["c_loss_unlabeled"])
    require(torch.isfinite(loss), "Nonfinite StageA loss")
    loss.backward()
    norms = gradients(model)
    require(all(value > 0 for value in norms.values()), "Inactive StageA gradient group")
    saved_gradients = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    observed = [v.clone() for v in model.observed]
    mask = model.effective_intervention_mask.clone()
    require(not torch.count_nonzero(mask[~batch[3]]), "U training intervention leak")
    model.zero_grad(set_to_none=True)
    poison = list(batch)
    poison[2] = batch[2].clone()
    poison[2][~batch[3]] = 123.456  # Not ground truth; proves U values cannot affect any path.
    torch.random.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    other, _ = model._run_step(tuple(poison), 0, train=True)
    torch.testing.assert_close(loss.detach(), other.detach(), atol=0, rtol=0)
    for a, b in zip(observed, model.observed):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    require(torch.equal(mask, model.effective_intervention_mask), "U labels changed intervention mask")
    other.backward()
    max_error = 0.
    for name, param in model.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.grad, saved_gradients[name], atol=1e-7, rtol=1e-5)
            max_error = max(max_error, float((param.grad - saved_gradients[name]).abs().max()))
    model.zero_grad(set_to_none=True)
    require(tensor_digest(model.state_dict()) == before and tensor_digest(model.pre_concept_model.state_dict()) == visual,
            "Zero-update probe changed model/visual state or BN")
    model.eval()
    native = native_forward(model, batch[0])
    direct = model._forward(batch[0], train=False)
    torch.testing.assert_close(native["p"], direct[0], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(native["z"].flatten(1), direct[1], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(native["logits"], direct[3], atol=3e-4, rtol=1e-5)
    ignored = model._forward(batch[0], c=poison[2], l=batch[3], y=batch[1], train=False)
    for a, b in zip(direct[:4], ignored[:4]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    require(tensor_digest(model.state_dict()) == before, "Native replay/eval changed model state")
    return dict(status="PASS_PERMISSION_AND_NATIVE_ROUTE", optimizer_updates=0,
        U_nan_and_arbitrary_poison_loss_outputs_gradients_invariant=True, U_intervention_slots=0,
        visual_and_BN_bitwise_unchanged=True, all_parameters_unchanged=True,
        max_U_poison_gradient_error=max_error, gradient_norms=norms,
        GT_free_eval=True, native_dim=2720, native_task_logits=50, **assert_scope(model))

"""CPU-only unit checks. No Trainer, optimizer steps, real-image forward or test split."""

import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.sscbm import SSCBM
from data import cub_loader as legacy
from clean_baseline.cub import CleanCUBDataset, labeled_concept_imbalance, map_neighbor_indices
from clean_baseline.construction import construct_clean_model
from clean_baseline.sscbm import CleanSSCBM, normalized_pseudo_concepts

ROOT = Path(__file__).resolve().parents[1]
OBSERVATIONS = {}


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 512, 1)
        self.bn1 = self.relu = self.maxpool = nn.Identity()
        self.layer1 = self.layer2 = self.layer3 = self.layer4 = nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, 4)

    def forward(self, x):
        return self.fc(self.avgpool(self.conv1(x)).flatten(1))


def model_pair(intervention_prob=0):
    torch.manual_seed(73)
    original = SSCBM(n_concepts=2, n_tasks=2, emb_size=2,
                     c_extractor_arch=lambda output_dim=None: TinyBackbone(),
                     training_intervention_prob=intervention_prob,
                     concept_loss_weight_labeled=1, concept_loss_weight_unlabeled=0.1)
    clean = copy.deepcopy(original)
    clean.__class__ = CleanSSCBM
    return original, clean


def batch(mask=(True, False, True, False), k=3):
    torch.manual_seed(19)
    x = torch.randn(4, 3, 2, 2)
    y = torch.tensor([0, 1, 0, 1])
    c = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 0.]])
    l = torch.tensor(mask)
    neighbors = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]]).repeat(4, 1, 1)[:, :k]
    weights = torch.full((4, k), 1. / k)
    return x, y, c, l, neighbors, weights


class CleanBaselineChecks(unittest.TestCase):
    def test_neighbor_hand_mapping(self):
        local = [dict(indices=np.array([1, 0]), weights=np.array([0.75, 0.25]))]
        mapped = map_neighbor_indices(local, [1, 4])
        self.assertEqual(mapped[0]["indices"].tolist(), [4, 1])
        np.testing.assert_array_equal(mapped[0]["weights"], local[0]["weights"])
        with self.assertRaises(ValueError):
            map_neighbor_indices([dict(indices=np.array([2]), weights=np.array([1.]))], [1, 4])

    def test_actual_neighbor_builder_and_getitem(self):
        features = np.array([[1., 0.], [.8, .2], [0., 1.], [-1., 0.], [.6, .4], [.1, .9]])
        concepts = [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1], [1, 1]]
        class ImageStub:
            def __init__(self, i): self.i = i
            def convert(self, mode): return self
        class FeatureStub(nn.Module):
            def forward(self, x): return x.flatten(1)
        def dataset(cls):
            obj = cls.__new__(cls)
            obj.data = [dict(img_path=f"/images/{i}.png", class_label=0, attribute_label=c)
                        for i, c in enumerate(concepts)]
            obj.l_choice = {i: i in (1, 4) for i in range(6)}
            obj.root_dir = "/unit_fixture"
            obj.clean_training = True
            obj.concept_transform = obj.label_transform = None
            obj.transform = lambda image: torch.zeros(3, 2, 2)
            return obj
        old, clean = dataset(legacy.CUBDataset), dataset(CleanCUBDataset)
        with patch.object(legacy, "resnet50", lambda **kw: FeatureStub()), \
             patch.object(legacy, "tqdm", lambda x: x), \
             patch.object(legacy.Image, "open", lambda path: ImageStub(int(Path(path).stem))), \
             patch.object(legacy.transforms, "Compose", lambda steps: lambda img: torch.tensor(features[img.i]).reshape(2, 1, 1)):
            old.neighbor = old.nearest_neighbors_resnet(k=1)
            clean.neighbor = clean.nearest_neighbors_resnet(k=1)
            old_item, clean_item = old[5], clean[5]
        self.assertEqual(old.neighbor[5]["indices"].tolist(), [1])
        self.assertEqual(clean.neighbor[5]["indices"].tolist(), [4])
        self.assertEqual(old_item[4].tolist(), [[1, 0]])
        self.assertEqual(clean_item[4].tolist(), [[0, 1]])
        self.assertEqual(clean_item[2].tolist(), [0., 0.])
        self.assertTrue(all(clean.l_choice[int(i)] for info in clean.neighbor for i in info["indices"]))
        OBSERVATIONS["neighbor"] = dict(reference_global=[1, 4], query=5,
                                         actual_local=[1], original_concepts=old_item[4].tolist(),
                                         corrected_global=[4], corrected_concepts=clean_item[4].tolist())

    def test_normalization_positive_negative_mixed(self):
        weights = torch.tensor([[1/6, 1/3, 1/2]])
        values = {}
        class RecordingBCE(nn.Module):
            def forward(self, prediction, target):
                self.target = target.detach().clone()
                return nn.functional.binary_cross_entropy(prediction, target)
        for name, concepts, expected in (
                ("positive", torch.ones(1, 3, 2), [1., 1.]),
                ("negative", torch.zeros(1, 3, 2), [0., 0.]),
                ("mixed", torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]]), [2/3, 5/6])):
            actual = normalized_pseudo_concepts(concepts, weights)
            torch.testing.assert_close(actual, torch.tensor([expected]))
            old, clean = model_pair()
            old.loss_concept_unlabeled = RecordingBCE()
            clean.loss_concept_unlabeled = RecordingBCE()
            data = list(batch()); data[4] = concepts.repeat(4, 1, 1); data[5] = weights.repeat(4, 1)
            old._run_step(tuple(data), 0, train=True)
            clean._run_step(tuple(data), 0, train=True)
            torch.testing.assert_close(old.loss_concept_unlabeled.target, (actual/3).repeat(2, 1))
            torch.testing.assert_close(clean.loss_concept_unlabeled.target, actual.repeat(2, 1))
            values[name] = dict(original=old.loss_concept_unlabeled.target[:1].tolist(),
                               corrected=clean.loss_concept_unlabeled.target[:1].tolist())
        OBSERVATIONS["normalization"] = values
        with self.assertRaises(ValueError):
            normalized_pseudo_concepts(torch.ones(1, 3, 2), torch.ones(1, 3))

    def test_training_intervention_permission_and_nan_poison(self):
        old, clean = model_pair(1)
        x, y, c, l, *_ = batch()
        old_out = old._forward(x, c=c, y=y, l=l, train=True, output_interventions=True)
        clean_out = clean._forward(x, c=c, y=y, l=l, train=True, output_interventions=True)
        self.assertTrue(old_out[4][~l].bool().all())
        self.assertFalse(clean_out[4][~l].bool().any())
        self.assertTrue(clean_out[4][l].bool().all())
        poisoned = c.clone(); poisoned[~l] = float("nan")
        out = clean._forward(x, c=poisoned, y=y, l=l, train=True)
        for a, b in zip(clean_out[:4], out): torch.testing.assert_close(a, b)
        native = clean._forward(x)
        torch.testing.assert_close(clean_out[1][~l], native[1][~l])
        self.assertFalse(torch.allclose(old_out[1][~l], native[1][~l]))
        OBSERVATIONS["permission_mask"] = dict(original=old_out[4].tolist(), corrected=clean_out[4].tolist())

    def test_run_step_unlabeled_gt_cannot_affect_loss_or_metrics(self):
        _, clean = model_pair(1)
        data = list(batch())
        loss1, result1 = clean._run_step(tuple(data), 0, train=True)
        data[2] = data[2].clone(); data[2][~data[3]] = float("nan")
        loss2, result2 = clean._run_step(tuple(data), 0, train=True)
        torch.testing.assert_close(loss1, loss2)
        self.assertEqual(result1["c_acc"], result2["c_acc"])
        self.assertEqual(result2["c_labeled_count"], 2)

    def test_eval_inference_gt_independent(self):
        _, clean = model_pair(1)
        clean.eval()
        x, y, c, l, *_ = batch()
        with torch.no_grad():
            plain = clean(x)
            changed = clean(x, c=torch.full_like(c, float("nan")), y=1-y, l=~l)
        for a, b in zip(plain, changed): torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            clean(x, c=c, intervention_idxs=[0])
        with self.assertRaises(ValueError):
            clean._forward(x, c=c, train=True)

    def test_backward_each_parameter_group(self):
        _, clean = model_pair(0.25)
        loss, _ = clean._run_step(batch(), 0, train=True)
        loss.backward()
        totals = {}
        for prefix in ("pre_concept_model", "concept_context_generators", "concept_prob_generators", "fc", "c2y_model"):
            gradients = [p.grad for name, p in clean.named_parameters() if name.startswith(prefix)]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients), prefix)
            total = sum(float(g.abs().sum()) for g in gradients)
            self.assertGreater(total, 0, prefix)
            totals[prefix] = total
        OBSERVATIONS["backward_abs_gradient_sums"] = totals

    def test_empty_subsets_are_finite(self):
        old, clean = model_pair()
        for mask in ((False,)*4, (True,)*4):
            data = list(batch(mask))
            if not any(mask): data[2].fill_(float("nan"))
            loss, result = clean._run_step(tuple(data), 0, train=True)
            self.assertTrue(torch.isfinite(loss))
            loss.backward(); clean.zero_grad()
            self.assertEqual(float(result["c_loss_labeled" if not any(mask) else "c_loss_unlabeled"]), 0.)
        old_loss, _ = old._run_step(batch((False,)*4), 0, train=True)
        self.assertTrue(torch.isnan(old_loss))
        OBSERVATIONS["empty_labeled_subset"] = dict(original="NaN", corrected="finite; labeled loss = 0")

    def test_difference_boundary_and_state_layout(self):
        old, clean = model_pair()
        self.assertEqual(list(old.state_dict()), list(clean.state_dict()))
        for name, value in old.state_dict().items(): torch.testing.assert_close(value, clean.state_dict()[name])
        x, *_ = batch()
        for a, b in zip(old(x), clean(x)): torch.testing.assert_close(a, b)
        for mask, k in (((True,)*4, 3), ((True, False, True, False), 1)):
            old_loss, _ = old._run_step(batch(mask, k), 0, train=True)
            clean_loss, _ = clean._run_step(batch(mask, k), 0, train=True)
            torch.testing.assert_close(old_loss, clean_loss)
        a, _ = old._run_step(batch(), 0, train=True)
        b, _ = clean._run_step(batch(), 0, train=True)
        self.assertNotEqual(float(a.detach()), float(b.detach()))
        OBSERVATIONS["mixed_k3_loss"] = dict(original=float(a.detach()), corrected=float(b.detach()))

    def test_constructor_optimizer_and_configuration_unchanged(self):
        from models.construction import construct_model
        config = dict(architecture="SemiSupervisedConceptEmbeddingModel", emb_size=2,
                      c_extractor_arch=lambda output_dim=None: TinyBackbone(), weight_loss=False,
                      concept_loss_weight_labeled=1, concept_loss_weight_unlabeled=.1,
                      learning_rate=.01, weight_decay=.000005, optimizer="sgd",
                      training_intervention_prob=.25)
        torch.manual_seed(1); old = construct_model(2, 2, config)
        torch.manual_seed(1); clean = construct_clean_model(2, 2, config)
        self.assertIsInstance(clean, CleanSSCBM)
        self.assertIs(type(old), SSCBM)
        for key, value in old.state_dict().items(): torch.testing.assert_close(value, clean.state_dict()[key])
        a, b = old.configure_optimizers(), clean.configure_optimizers()
        self.assertIs(type(a["optimizer"]), type(b["optimizer"]))
        self.assertEqual(a["optimizer"].defaults, b["optimizer"].defaults)
        self.assertEqual(a["monitor"], b["monitor"])

    def test_original_loss_routes_and_manual_objective(self):
        old, clean = model_pair()
        data = batch()
        x, y, c, l, neighbors, weights = data
        native = torch.tensor([[.8, .2], [.1, .9], [.3, .7], [.6, .4]], requires_grad=True)
        spatial = torch.tensor([[.2, .8], [.7, .4], [.9, .1], [.4, .6]], requires_grad=True)
        logits = torch.tensor([[2., -1.], [1., 2.], [.5, -.5], [-1., 3.]], requires_grad=True)
        outputs = native, torch.zeros(4, 4), spatial, logits
        with patch.object(old, "_forward", return_value=outputs), patch.object(clean, "_forward", return_value=outputs):
            old_loss, old_result = old._run_step(data, 0, train=True)
            clean_loss, clean_result = clean._run_step(data, 0, train=True)
        pseudo = (neighbors*weights[..., None]).sum(1)
        labeled = nn.functional.binary_cross_entropy(native[l], c[l])
        task = nn.functional.cross_entropy(logits, y)
        u_old = nn.functional.binary_cross_entropy(spatial[~l], pseudo[~l]/3)
        u_clean = nn.functional.binary_cross_entropy(spatial[~l], pseudo[~l])
        torch.testing.assert_close(old_loss, task+labeled+.1*u_old)
        torch.testing.assert_close(clean_loss, task+labeled+.1*u_clean)
        OBSERVATIONS["manual_objective"] = dict(task=float(task.detach()), labeled=float(labeled.detach()),
                                                original_unlabeled=float(u_old.detach()),
                                                corrected_unlabeled=float(u_clean.detach()),
                                                original_total=float(old_loss.detach()), corrected_total=float(clean_loss.detach()))

    def test_loader_permissions_transforms_and_no_test_route(self):
        from clean_baseline.cub import load_clean_train_validation, load_clean_data
        # Constructor stubs let us inspect the API without feature extraction.
        class DatasetStub:
            def __init__(self, **kwargs): self.options = kwargs
            def __len__(self): return 8
        with patch("clean_baseline.cub.CleanCUBDataset", DatasetStub):
            train = load_clean_data(["fixture/train.pkl"], 4, .1, True, num_workers=0)
            val = load_clean_data(["fixture/val.pkl"], 4, .1, False, num_workers=0)
        self.assertEqual([type(t).__name__ for t in train.dataset.options["transform"].transforms],
                         ["ColorJitter", "RandomResizedCrop", "RandomHorizontalFlip", "ToTensor", "Normalize"])
        self.assertEqual([type(t).__name__ for t in val.dataset.options["transform"].transforms],
                         ["CenterCrop", "ToTensor", "Normalize"])
        self.assertTrue(train.drop_last); self.assertFalse(val.drop_last)
        self.assertEqual(type(train.sampler).__name__, "RandomSampler")
        self.assertEqual(type(val.sampler).__name__, "SequentialSampler")
        config = dict(root_dir="fixture", batch_size=4, num_workers=0, weight_loss=False)
        with patch("clean_baseline.cub.load_clean_data", return_value=object()) as loader, \
             patch.object(legacy, "seed_everything"):
            result = load_clean_train_validation(config)
        self.assertEqual(len(result), 4)
        self.assertEqual([Path(c.args[0][0]).name for c in loader.call_args_list], ["train.pkl", "val.pkl"])
        with self.assertRaises(ValueError), patch.object(legacy.CUBDataset, "__init__") as parent:
            CleanCUBDataset(pkl_file_paths=["fixture/val.pkl"], image_dir="images",
                            labeled_ratio=.1, training=True)
        parent.assert_not_called()

    def test_bce_weights_permission(self):
        dataset = CleanCUBDataset.__new__(CleanCUBDataset)
        dataset.labeled_global_indices = [0, 2]
        dataset.data = [dict(attribute_label=c) for c in ([1, 0], [1, 1], [0, 1], [1, 1])]
        actual = labeled_concept_imbalance(dataset)
        self.assertEqual(actual, [1., 1.])
        for i in (1, 3): dataset.data[i]["attribute_label"] = [float("nan")]*2
        self.assertEqual(labeled_concept_imbalance(dataset), actual)
        OBSERVATIONS["bce_weights"] = dict(original_full_gt=[1/3, 1/3], corrected_labeled_only=actual)

    def test_quota_order_and_redaction_via_actual_constructor(self):
        import pickle
        rows = [dict(img_path=f"/images/{i}.png", class_label=label, attribute_label=[1., 0.])
                for label in range(200) for i in range(label*6, label*6+6)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"train.pkl"; path.write_bytes(pickle.dumps(rows))
            with patch.object(legacy.CUBDataset, "nearest_neighbors_resnet",
                              lambda self, k: [dict(indices=np.array([0]), weights=np.array([1.])) for _ in self.data]):
                datasets = [CleanCUBDataset(pkl_file_paths=[str(path)], image_dir="images",
                                             labeled_ratio=.1, training=True, seed=seed) for seed in (0, 4)]
        self.assertEqual(datasets[0].labeled_global_indices, list(range(0, 1200, 6)))
        self.assertEqual(datasets[0].labeled_global_indices, datasets[1].labeled_global_indices)
        self.assertEqual(datasets[0].data[1]["attribute_label"], [0., 0.])
        self.assertEqual(rows[1]["attribute_label"], [1., 0.])

    def test_data_and_source_provenance(self):
        manifest = json.loads((ROOT/"clean_baseline/evidence/input_provenance.json").read_text())
        self.assertFalse(any(Path(name).name == "test.pkl" for name in manifest["sha256"]))
        for name in ("models/sscbm.py", "data/cub_loader.py", "data/CUB_200_2011/class_attr_data_10/train.pkl", "data/CUB_200_2011/class_attr_data_10/val.pkl"):
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), manifest["sha256"][name])
        data = manifest["dataset"]
        self.assertEqual((data["train_count"], data["val_count"], data["labeled_count"]), (4796, 1198, 600))
        self.assertEqual(data["quota"], math.ceil(.1*data["train_count"]/200))
        self.assertEqual(data["local_global_mismatch_count"], 510)
        self.assertTrue(all(n == 1 for split in data["unique_vectors_per_class"].values() for n in split.values()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CleanBaselineChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    receipt = dict(status="PASS" if result.wasSuccessful() else "FAIL", checks=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors), device="cpu",
                   optimizer_steps=0, real_image_forwards=0, test_split_reads=0,
                   observations=OBSERVATIONS,
                   versions=dict(torch=torch.__version__, numpy=np.__version__))
    (ROOT/"clean_baseline/evidence/unit_check_results.json").write_text(json.dumps(receipt, indent=2)+"\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)

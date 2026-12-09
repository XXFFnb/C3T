"""Light CPU smoke: actual AwA2 SSCBM modules, synthetic pixels and a tiny frozen backbone.

No real image, pretrained tensor, CUDA operation, optimizer update or performance
evaluation. The owner must still run StageA GPU native checks on the real backbone.
"""
import argparse
import ast
import os
from pathlib import Path
import time

from .common import PACKAGE, ROOT, json_new, new_directory, require
from .stagea_runtime import CPU_REPORT, guard_for, source_pins, tensor_digest


def run_checks(out, guard):
    import numpy as np
    import torch
    from .preflight import no_model_io
    require(not torch.cuda.is_initialized(), "CUDA already initialized in CPU smoke")
    torch.set_num_threads(1)
    with no_model_io(torch):
        from .stagea_model import construct_core, knn_from_features, native_forward, permission_probe
        from .objective import analytical_context_gradient, evidence

        class TinyFrozenVisual(torch.nn.Module):
            """Matches only the native 512-pool/1000-fc and spatial interfaces."""
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 512, 1)
                self.bn1 = torch.nn.BatchNorm2d(512)
                self.relu = torch.nn.ReLU()
                self.maxpool = torch.nn.AdaptiveAvgPool2d(1)
                self.layer1 = torch.nn.Identity()
                self.layer2 = torch.nn.Identity()
                self.layer3 = torch.nn.Identity()
                self.layer4 = torch.nn.Identity()
                self.avgpool = torch.nn.AdaptiveAvgPool2d(1)
                self.fc = torch.nn.Linear(512, 1000)

            def forward(self, images):
                value = self.maxpool(self.relu(self.bn1(self.conv1(images))))
                return self.fc(self.avgpool(value).flatten(1))

        def factory(pretrained=True):
            require(pretrained is True, "Synthetic constructor flag changed")
            return TinyFrozenVisual()

        model = construct_core(factory, np.ones(85, np.float32))
        duplicate = construct_core(factory, np.ones(85, np.float32))
        require(tensor_digest(model.state_dict()) == tensor_digest(duplicate.state_dict()), "seed0 initialization not deterministic")
        del duplicate
        legal = np.array([True, False, True, False, False, True, True, False])
        features = np.random.default_rng(17).normal(size=(8, 6)).astype(np.float32)
        knn = knn_from_features(features, legal)
        np.testing.assert_array_equal(knn["global_indices"], np.flatnonzero(legal)[knn["local_indices"]])
        require(legal[knn["global_indices"]].all(), "Synthetic KNN mapped to unauthorized labels")
        tied = knn_from_features(np.ones_like(features), legal)
        np.testing.assert_array_equal(tied["global_indices"], np.tile(np.flatnonzero(legal)[:3], (8, 1)))
        targets = np.full((8, 85), np.nan, np.float32)
        targets[legal] = (np.flatnonzero(legal)[:, None] + np.arange(85)[None]) % 2
        batch = (torch.randn(4, 3, 8, 8), torch.arange(4), torch.from_numpy(targets[:4].copy()),
                 torch.from_numpy(legal[:4]), torch.from_numpy(targets[knn["global_indices"][:4]].copy()),
                 torch.from_numpy(knn["normalized_weights"][:4].copy()))
        permission = permission_probe(model, batch)
        from .stagea import optimizer_settings
        optimizer, scheduler = optimizer_settings(model)
        require(len(optimizer.state) == 0 and scheduler.factor == .1 and scheduler.patience == 10,
                "CPU optimizer settings changed or optimizer took an update")
        outputs = native_forward(model.eval(), batch[0])
        states = torch.randint(0, 2, (50, 85), dtype=torch.int64)
        attribute = dict(states=states, reliable=torch.ones_like(states, dtype=torch.bool))
        aux_targets = torch.full((4, 85), float("nan"))
        aux_targets[batch[3]] = states[batch[1][batch[3]]].float()
        route = {}
        for k in (1, 3):
            bundle = evidence(model.c2y_model[0], outputs, batch[1], aux_targets, batch[3], attribute, k)
            require(bundle["count"] > 0, "Synthetic C3T fixture has no legal supervision")
            actual = torch.autograd.grad(bundle["loss"], [outputs[name] for name in ("positive", "negative", "p", "z", "logits")]
                + [model.c2y_model[0].weight, model.concept_prob_generators[0].weight], retain_graph=True, allow_unused=True)
            expected = analytical_context_gradient(bundle)
            torch.testing.assert_close(actual[0], expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual[1], -expected, atol=1e-6, rtol=1e-5)
            require(all(g is None for g in actual[2:]), "Native auxiliary directly reached p/z/logits/head/probability")
            route[str(k)] = dict(valid_triples=bundle["count"], direct_head_probability_gradients_absent=True,
                                  analytical_context_max_abs=float((actual[0]-expected).abs().max()))
        # Exercise the same policy on a separate uninstalled guard. These are
        # simulated open events, not actual reads of any forbidden data.
        probe = guard_for(out, "simulated_policy_probes")
        probe.log.mkdir(parents=True, exist_ok=False)
        forbidden = [PACKAGE / "prepared/closedset_v2/VAL.csv", PACKAGE / "prepared/closedset_v2/TEST.csv",
                     ROOT / "data/AwA2/Animals_with_Attributes2/predicate-matrix-binary.txt",
                     ROOT / "checkpoints/awa2_seed0/SemiSupervisedConceptEmbeddingModel.pt"]
        for path in forbidden:
            try:
                probe.audit("open", (str(path), "r", 0))
            except PermissionError:
                pass
            else:
                raise AssertionError("Forbidden StageA input was allowed: " + str(path))
        require(len(probe.events) == len(forbidden) and not guard.events, "Unexpected real access violation")
    require(not torch.cuda.is_initialized(), "StageA CPU smoke initialized CUDA")
    return dict(permission_probe=permission, C3T_native_module_synthetic_routes=route,
                legal_visual_KNN_mapping_and_normalization=True, deterministic_KNN_ties=True,
                deterministic_seed0_initialization=True, SGD_and_TRAIN_scheduler_settings_checked=True,
                simulated_policy_denials=len(forbidden),
                actual_forbidden_data_reads=0, original_CleanSSCBM_losses_used=True,
                pretrained_tensors_loaded=False, real_images_opened=0, visual_backbone="TINY_SYNTHETIC_NOT_RESNET34",
                optimizer_updates=0, GPU_used=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CPU_REPORT.parent)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "StageA CPU smoke requires CUDA_VISIBLE_DEVICES=''")
    for name in ("stagea_runtime.py", "stagea_model.py", "stagea.py", "stagea_cpu.py"):
        ast.parse((PACKAGE / name).read_text(encoding="utf-8"), filename=name)
    out = new_directory(args.out).resolve()
    os.environ["MPLCONFIGDIR"] = str(out / "runtime_cache" / "matplotlib")
    temporary = out / "runtime_cache" / "tmp"
    temporary.mkdir(parents=True, exist_ok=False)
    os.environ["TMPDIR"] = str(temporary)
    try:
        guard = guard_for(out, "stagea_cpu")
        with guard:
            checks = run_checks(out, guard)
            json_new(out / "CPU_REPORT.json", dict(status="PASS_CPU_STAGEA_SYNTHETIC_ONLY", source_sha256=source_pins(),
                     checks=checks, optimizer_updates=0, GPU_used=False,
                     real_ResNet34_native_check="PENDING_OWNER_GPU", StageA_training="NOT_EXECUTED"))
    except BaseException as error:
        import traceback
        if not (out / "FAILED.json").exists():
            json_new(out / "FAILED.json", dict(status="FAIL_STOPPED", error=repr(error), traceback=traceback.format_exc()))
        raise
    print("AWA2_STAGEA_CPU_SYNTHETIC_PASS; owner GPU native still required", out, flush=True)


if __name__ == "__main__":
    main()

"""No new network: observe unchanged F0 Context outputs and call original Top1 C3T."""
import csv
import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .common import ROOT, require
from concept_consistent_reweight import native as f0_native
from concept_consistent_reweight import data as f0_data
from concept_consistent_reweight import run as f0_run
from concept_consistent_reweight.audit import tensor_sha, array_sha
from c3t.method import extra_loss, diagnostics, magnitude_probe, derivative_and_route_gate


class ContextCapture:
    """Forward hooks return None and leave the certified F0 forward completely unchanged."""
    def __init__(self, core):
        self.core, self.values, self.handles = core, {}, []
        for index, generator in enumerate(core.concept_context_generators):
            def observe(module, inputs, value, index=index):
                self.values[index] = value
                return None
            self.handles.append(generator.register_forward_hook(observe))

    def forward(self, images, original_forward):
        self.values.clear()
        p, z, logits = original_forward(self.core, images)
        require(set(self.values) == set(range(112)), "missing real native Context output")
        context = torch.cat([self.values[k].unsqueeze(1) for k in range(112)], dim=1)
        return dict(p=p, z=z, logits=logits, positive=context[:,:,:32], negative=context[:,:,32:])

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.values.clear()


def facade(core):
    # Plain namespace: no nn.Module registration, adapter, parameters or forward replacement.
    return SimpleNamespace(core=core)


def original_extra(arm, core, outputs, y, targets, legal, attribute):
    require(arm in ("B", "C"), "only B/C have auxiliary loss")
    return extra_loss("C" if arm == "B" else "D", facade(core), outputs, y, targets, legal, attribute)


class CheckedLoader:
    def __init__(self, loader, extension, epoch):
        self.loader, self.extension, self.epoch = loader, extension, epoch

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for step, batch in enumerate(self.loader, 1):
            indices = batch["index"].numpy()
            expected = next(self.extension.history_reader, None)
            require(expected is not None and int(expected["epoch"]) == self.epoch
                    and int(expected["step"]) == step, "historical F0 sample receipt length/order changed")
            require(json.loads(expected["indices"]) == indices.tolist()
                    and expected["view_seeds_sha256"] == array_sha(batch["view_seeds"].numpy())
                    and int(expected["L_images"]) == int(batch["L"].sum())
                    and int(expected["raw_weight2_images"]) == 0, "actual F0 TRAIN stream is not matched")
            record = dict(epoch=self.epoch, step=step, indices_sha256=array_sha(indices),
                view_seeds_sha256=array_sha(batch["view_seeds"].numpy()),
                primary_sha256=tensor_sha(batch["primary"]), secondary_sha256=tensor_sha(batch["secondary"]),
                L_images=int(batch["L"].sum()), images=len(indices))
            self.extension.current = record
            self.extension.input_rows.append(record)
            yield batch


class ArmExtension:
    """Scoped runtime dependency injection; never edit original source files."""
    def __init__(self, arm, p, out, attribute):
        self.arm, self.p, self.out, self.attribute = arm, p, out, attribute
        self.original_forward = f0_native.native_forward
        self.original_configure = f0_native.configure_student
        self.original_objective = f0_native.base_objective
        self.original_loader = f0_data.training_loader
        self.original_json_new = f0_run.json_new
        self.capture, self.core, self.outputs, self.named = None, None, None, None
        self.current, self.input_rows, self.extra_rows, self.probes = None, [], [], []
        self.route_checked = False
        self.stack = ExitStack()

    def configure(self, core):
        named = self.original_configure(core)
        self.core, self.named = core, [("core." + name, value) for name,value in named]
        self.capture = ContextCapture(core)
        return named

    def forward(self, model, images):
        if model is not self.core:
            return self.original_forward(model, images)  # The teacher is always frozen C0.
        self.outputs = self.capture.forward(images, self.original_forward)
        return self.outputs["p"], self.outputs["z"], self.outputs["logits"]

    def loss(self, p, logits, teacher_logits, y, targets, legal, raw, config):
        base, terms, normalized = self.original_objective(p, logits, teacher_logits, y, targets, legal, raw, config)
        # Original runner's no_grad unit-weight audit is diagnostic-only, never an optimizer objective.
        if not torch.is_grad_enabled():
            return base, terms, normalized
        require(self.outputs is not None and self.outputs["p"] is p and self.outputs["logits"] is logits,
                "auxiliary graph not bound to this unchanged F0 forward")
        extra, bundle = original_extra(self.arm, self.core, self.outputs, y, targets, legal, self.attribute)
        require(self.current is not None and torch.isfinite(extra), "invalid auxiliary training state")
        record = dict(epoch=self.current["epoch"], step=self.current["step"],
            eligible_slots=int(bundle["mask"].sum()), eligible_images=int(bundle["mask"].any(1).sum()),
            legal_L_images=int(legal.sum()), BCE_slots=int(legal.sum()) * 112,
            positive_t_slots=int((bundle["mask"] & (bundle["t"] == 1)).sum()),
            negative_t_slots=int((bundle["mask"] & (bundle["t"] == -1)).sum()),
            extra_unscaled=float(extra.detach()), extra_scaled=.1 * float(extra.detach()))
        if self.current["step"] == 1:
            probe = magnitude_probe("C" if self.arm == "B" else "D", base, extra, self.outputs, legal, self.named, .1)
            probe.update(epoch=self.current["epoch"], diagnostics=diagnostics(self.outputs, bundle, len(y)))
            self.probes.append(probe)
        if self.arm == "C" and bool(bundle["mask"].any()) and not self.route_checked:
            gate = derivative_and_route_gate(facade(self.core), self.outputs, y, bundle, self.named)
            require(gate["effective_nonzero_groups"]["context"], "C3T has no effective Context gradient")
            self.probes.append(dict(first_active_route_gate=gate))
            self.route_checked = True
        self.extra_rows.append(record)
        # autograd probes may populate retained intermediate gradients, but must
        # not contaminate the original runner's actual objective-gradient receipts.
        self.outputs["p"].grad = None
        self.outputs["z"].grad = None
        terms = dict(terms, NoDINO_auxiliary_unscaled=record["extra_unscaled"],
                     NoDINO_auxiliary_scaled=record["extra_scaled"], NoDINO_eligible_slots=record["eligible_slots"])
        return base + .1 * extra, terms, normalized

    def loader(self, dataset, order, epoch, config):
        return CheckedLoader(self.original_loader(dataset, order, epoch, config), self, epoch)

    def metadata(self, path, value):
        if path.name == "initialization_and_scope.json":
            value = dict(value, only_arm_difference="A F0; B extra0.1 ordinary L BCE; C extra0.1 original Top1 C3T",
                no_DINO=True, no_adapter=True, new_parameters=0,
                training_runner="unchanged concept_consistent_reweight.run.train_arm with declared scoped auxiliary extension")
        return self.original_json_new(path, value)

    def __enter__(self):
        stream = self.stack.enter_context((ROOT / self.p["historical_F0"]["run"] / "F0/batch_receipts.csv").open(
            newline="", encoding="utf-8"))
        self.history_reader = csv.DictReader(stream)
        self.stack.enter_context(patch.object(f0_data, "training_loader", self.loader))
        self.stack.enter_context(patch.object(f0_run, "json_new", self.metadata))
        # A retains the EXACT original forward, base_objective and configure_student.
        if self.arm != "A":
            self.stack.enter_context(patch.object(f0_native, "configure_student", self.configure))
            self.stack.enter_context(patch.object(f0_native, "native_forward", self.forward))
            self.stack.enter_context(patch.object(f0_native, "base_objective", self.loss))
        return self

    def __exit__(self, kind, value, tb):
        if self.capture is not None:
            self.capture.close()
        self.outputs = None
        self.stack.close()
        return False

    def finish(self):
        require(len(self.input_rows) == 1500 and next(self.history_reader, None) is None,
                "actual stream does not contain exactly1500 historical-matched batches")
        if self.arm != "A":
            require(len(self.extra_rows) == 1500, "not exactly one auxiliary objective per optimizer update")
        if self.arm == "C":
            require(self.route_checked, "no effective legal C3T supervision; stop without tuning")

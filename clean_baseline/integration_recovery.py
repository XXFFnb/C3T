"""Per-run integration probes. The active runner is injected, never reimported."""

from contextlib import ExitStack
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import torch

from clean_baseline.sscbm import CleanSSCBM


def check_knn(context, reference, mapped, permission, *, k):
    """Same strict consumer used by the real gate and the CPU module regression."""
    return context.validate_neighbors(reference, mapped, permission, k=k)


def check_transforms(train, val):
    tr, va = train.dataset.transform.transforms, val.dataset.transform.transforms
    assert tuple(tr[1].size) == (299,299) and tuple(va[0].size) == (299,299)
    assert tr[0].brightness == (1-32/255,1+32/255) and tr[0].saturation == (.5,1.5)
    assert tr[1].scale == (.08,1.) and tr[1].ratio == (.75,4/3) and tr[2].p == .5
    assert tr[-1].mean == va[-1].mean == [.5]*3 and tr[-1].std == va[-1].std == [2]*3
    assert train.batch_size == val.batch_size == 64 and train.num_workers == val.num_workers == 4
    assert train.drop_last and not val.drop_last
    assert type(train.sampler).__name__ == "RandomSampler" and type(val.sampler).__name__ == "SequentialSampler"
    return dict(train=repr(train.dataset.transform),validation=repr(val.dataset.transform),
                batch_size=64,num_workers=4,train_steps=74,train_drop_last=True,validation_drop_last=False)


class IntegrationAudit:
    def __init__(self, context, runner):
        self.context, self.runner = context, runner
        self.model = None
        self.initial_parameter_hash = None

    def audit(self, event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        events, runner = self.context.events, self.runner
        if path.name.lower() == "test.pkl":
            events["test_access_attempts"].append(str(path))
            raise RuntimeError("STOP: test.pkl access is forbidden")
        if ((path.suffix in (".pt", ".ckpt") and self.context.output not in path.parents)
                or runner.ROOT / "checkpoints" in path.parents):
            events["historical_checkpoint_access_attempts"].append(str(path))
            raise RuntimeError("STOP: historical checkpoint access is forbidden")
        mode, flags = args[1:3]
        writable = (isinstance(mode, str) and any(c in mode for c in "wa+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if path in self.context.protected_paths and writable:
            events["old_report_write_attempts"].append(str(path))
            raise RuntimeError("STOP: previous reports and evidence are immutable")
        if path.name in ("train.pkl", "val.pkl") and runner.ROOT / "data" in path.parents:
            key = str(path.relative_to(runner.ROOT))
            events["dataset_open_events"][key] = events["dataset_open_events"].get(key, 0) + 1

    def forbidden_optimizer_step(self, *args, **kwargs):
        self.context.events["optimizer_step_calls"] += 1
        raise RuntimeError("STOP: optimizer.step is forbidden before the integration gate passes")

    def forbidden_training(self, *args, **kwargs):
        self.context.events["formal_training_calls"] += 1
        raise RuntimeError("STOP: formal training is forbidden inside the integration gate")


def run_instrumented_checks(context, runner, train, val, config, imbalance, device):
    """No optimizer updates. All mutable instrumentation belongs to this run."""
    output = context.output / "checks/real_integration"
    output.mkdir(parents=True, exist_ok=True)
    if (output/"recovery_execution.json").exists():
        raise RuntimeError("Do not overwrite a previously executed gate")
    audit = IntegrationAudit(context, runner)
    events = context.events
    result = dict(status="RUNNING", optimizer_steps=0, formal_training_epochs=0,
                  run_id=context.run_id, active_runner_module=runner.__name__)
    original_fresh = runner.fresh_model
    original_run_step = CleanSSCBM._run_step
    original_forward = runner.ObservedSSCBM._forward
    original_spatial = runner.ObservedSSCBM.unlabeled_image_encoder
    original_backward, original_grad = torch.Tensor.backward, torch.autograd.grad

    def observed_run_step(self, batch, batch_idx, train=False, **kwargs):
        events["clean_run_step_calls"] += 1
        x,y,c,l,nc,nw = batch[:6]
        events["call_records"].append(dict(function="CleanSSCBM._run_step",
            file=original_run_step.__code__.co_filename, line=original_run_step.__code__.co_firstlineno,
            train=train, shapes=[list(t.shape) for t in batch[:6]], dtypes=[str(t.dtype) for t in batch[:6]],
            L=int(l.sum()), U=int((~l).sum()), GT_supervision_rows=int(l.sum()),
            pseudo_supervision_rows=int((~l).sum()), U_poison_input=bool(torch.isnan(c[~l]).any())))
        return original_run_step(self,batch,batch_idx,train=train,**kwargs)

    def observed_forward(self, x, *args, **kwargs):
        events["forward_calls"] += 1
        out = original_forward(self,x,*args,**kwargs)
        events["call_records"].append(dict(function="ObservedSSCBM._forward -> CleanSSCBM._forward -> SSCBM._forward",
            train=kwargs.get("train",False), outputs=[list(t.shape) if isinstance(t,torch.Tensor) else None for t in out]))
        return out

    def observed_spatial(self, x):
        output = original_spatial(self,x)
        events["spatial_shape_records"].append(dict(input=list(x.shape),output=list(output.shape)))
        return output

    def observed_backward(tensor, *args, **kwargs):
        events["backward_calls"] += 1
        return original_backward(tensor,*args,**kwargs)

    def observed_grad(*args, **kwargs):
        events["autograd_grad_calls"] += 1
        return original_grad(*args,**kwargs)

    def loss_hook(name):
        def record(module, args, value):
            target = args[1]
            events["loss_records"].append(dict(route=name, prediction_shape=list(args[0].shape),
                target_shape=list(target.shape), target_min=float(target.min()), target_max=float(target.max()),
                target_finite=bool(torch.isfinite(target).all()), loss=float(value.detach()),
                weight_shape=list(module.weight.shape) if getattr(module,"weight",None) is not None else None,
                finite=bool(torch.isfinite(value))))
        return record

    def observed_fresh(received_context, *args, **kwargs):
        assert received_context is context, "Fresh model received another run's context"
        model = original_fresh(received_context,*args,**kwargs)
        audit.model = model
        audit.initial_parameter_hash = runner.state_digest(dict(model.named_parameters()))
        for name,module in (("task_CE",model.loss_task),("native_L_BCE",model.loss_concept_labeled),
                            ("spatial_U_BCE",model.loss_concept_unlabeled)):
            module.register_forward_hook(loss_hook(name))
        return model

    try:
        result["transforms"] = check_transforms(train,val)
        with ExitStack() as stack:
            for cls in (torch.optim.SGD,torch.optim.Adam,torch.optim.Optimizer):
                stack.enter_context(patch.object(cls,"step",audit.forbidden_optimizer_step))
            stack.enter_context(patch.object(runner,"train_stage_a",audit.forbidden_training))
            stack.enter_context(patch.object(runner,"fresh_model",observed_fresh))
            stack.enter_context(patch.object(CleanSSCBM,"_run_step",observed_run_step))
            stack.enter_context(patch.object(runner.ObservedSSCBM,"_forward",observed_forward))
            stack.enter_context(patch.object(runner.ObservedSSCBM,"unlabeled_image_encoder",observed_spatial))
            stack.enter_context(patch.object(torch.Tensor,"backward",observed_backward))
            stack.enter_context(patch.object(torch.autograd,"grad",observed_grad))
            result["integration"] = runner.integration(context,train,val,config,imbalance,device)
            final_hash = runner.state_digest(dict(audit.model.named_parameters()))
            assert final_hash == audit.initial_parameter_hash
            result["parameter_integrity"] = dict(initial=audit.initial_parameter_hash,final=final_hash,unchanged=True)
            assert context.state["optimizer_steps"] == 0
            assert events["optimizer_step_calls"] == events["formal_training_calls"] == 0
            assert all(r["train"] for r in events["call_records"] if r["function"] == "CleanSSCBM._run_step")
            runner.assert_safe(context)
        result["status"] = "PASS"
    except BaseException as error:
        result.update(status="FAIL",error=f"{type(error).__name__}: {error}",partial_integration=context.state.get("integration"))
        (output/"failure_traceback.txt").write_text(traceback.format_exc())
        raise
    finally:
        result["events"] = events
        runner.save_json(output/"recovery_execution.json",result)
        audit.model = None
    torch.cuda.empty_cache()
    return result

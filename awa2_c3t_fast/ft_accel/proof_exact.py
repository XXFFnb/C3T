"""Validate consolidated finite checks without changing any model arithmetic."""


def verify(core, cache_dir, contract, device, original_features):
    import copy
    import time
    import numpy as np
    import torch
    from .. import models
    from ..common import require
    from ..models import Student, ft_optimizer, ft_loss

    require(models.from_features is original_features, 'formal FT must preserve original context arithmetic')
    # Recover the original gradient checker directly from its pinned source.
    # Executing this one function does not import or alter any model module.
    import ast
    source = __import__('pathlib').Path(models.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'checked_gradients')
    namespace = dict(torch=torch, require=require)
    exec(compile(ast.Module(body=[node], type_ignores=[]), models.__file__, 'exec'), namespace)
    original_check = namespace['checked_gradients']
    candidate_check = models.checked_gradients
    pooled = np.load(cache_dir/'pool.npy', mmap_mode='r', allow_pickle=False)
    cls = np.load(cache_dir/'dino.npy', mmap_mode='r', allow_pickle=False)
    labeled, unlabeled = np.flatnonzero(contract['legal']), np.flatnonzero(~contract['legal'])
    attribute = {k:torch.from_numpy(contract[k]).to(device) for k in ('states','reliable')}

    def batch(n, empty=False):
        ids = unlabeled[:n] if empty else np.r_[labeled[:2],unlabeled[:n-2]]
        return (torch.from_numpy(pooled[ids].copy()), torch.from_numpy(cls[ids].copy()),
                torch.from_numpy(contract['labels'][ids]),torch.from_numpy(contract['targets'][ids]),
                torch.from_numpy(contract['legal'][ids]),torch.from_numpy(ids),torch.ones(n,dtype=torch.int64))

    checks = {}
    for arm in 'BCDM':
        torch.manual_seed(0)
        reference = Student(copy.deepcopy(core)).to(device)
        candidate = copy.deepcopy(reference)
        optimizers = [ft_optimizer(m) for m in (reference,candidate)]
        for raw in (batch(64),batch(13),batch(13,empty=True)):
            losses = []
            for model, optimizer, check in zip((reference,candidate),optimizers,(original_check,candidate_check)):
                optimizer.zero_grad(set_to_none=True)
                loss, _, _ = ft_loss(model,core,raw,device,attribute,arm)
                loss.backward()
                check(model,False)
                optimizer.step()
                losses.append(loss.detach())
            require(torch.equal(*losses), 'finite-check consolidation changed objective')
            for (name,a),(other,b) in zip(reference.state_dict().items(),candidate.state_dict().items()):
                require(name == other and torch.equal(a,b), 'finite-check consolidation changed state: '+name)
        checks[arm] = dict(disposable_updates_per_path=3, all_parameter_and_buffer_values_bit_equal=True,
                          full_batch_and_last_partial_batch=True, empty_legal_batch=True)
        del reference,candidate,optimizers
    # Explicitly retain fail-closed behavior for NaN, Inf, missing and frozen gradients.
    model = torch.nn.Linear(2,1).to(device)
    model.weight.grad=torch.ones_like(model.weight)
    model.bias.grad=torch.ones_like(model.bias)
    candidate_check(model)
    rejected=[]
    for fault in ('nan','inf','missing','frozen'):
        model.weight.requires_grad_(True)
        model.weight.grad=torch.ones_like(model.weight)
        if fault in ('nan','inf'):
            model.weight.grad[0,0]=float(fault)
        elif fault=='missing':
            model.weight.grad=None
        else:
            model.weight.requires_grad_(False)
        try:
            candidate_check(model)
        except RuntimeError:
            rejected.append(fault)
        else:
            raise RuntimeError('optimized finite check accepted '+fault)
    checks['invalid_gradients_rejected']=rejected
    # Check-only measurement: no optimizer or model step; formal throughput is
    # reported separately from completed training epochs.
    model=Student(copy.deepcopy(core)).to(device)
    for p in model.parameters():
        if p.requires_grad:
            p.grad=torch.ones_like(p)
    timings={}
    for name,fn in (('original',original_check),('consolidated',candidate_check)):
        for _ in range(3):fn(model,False)
        torch.cuda.synchronize(device)
        start=time.perf_counter()
        for _ in range(24):fn(model,False)
        torch.cuda.synchronize(device)
        timings[name]=(time.perf_counter()-start)/24
    require(timings['consolidated'] < timings['original'], 'consolidation did not improve finite-check time')
    return dict(status='PASS_FT_ORIGINAL_ARITHMETIC_AND_CHECKS', checks=checks,
                original_context_forward_preserved=True, experimental_context_batching_enabled=False,
                gradient_check_seconds=timings, check_only_speed_ratio=timings['original']/timings['consolidated'],
                disposable_optimizer_updates=4*3*2,formal_optimizer_updates=0,
                VAL_opened=False,TEST_opened=False)

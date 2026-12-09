"""TRAIN-only disposable-copy numerical proof; never updates formal checkpoints."""


def verify(core, cache_dir, contract, device, original_features):
    import copy
    import time
    import numpy as np
    import torch
    from ..models import Student, ft_optimizer
    from ..common import require
    from awa2_c3t_generalization.objective import base_terms, extra_loss
    from .execution import from_features, supported

    supported(core)
    attribute = {k: torch.from_numpy(contract[k]).to(device) for k in ('states', 'reliable')}
    pool_cache = np.load(cache_dir / 'pool.npy', mmap_mode='r', allow_pickle=False)
    dino_cache = np.load(cache_dir / 'dino.npy', mmap_mode='r', allow_pickle=False)
    labeled = np.flatnonzero(contract['legal'])
    unlabeled = np.flatnonzero(~contract['legal'])
    require(len(labeled) == 150, 'wrong native proof label scope')

    def batch(n, offset):
        # Always includes L/U; test both canonical secondary choices.
        ids = np.r_[labeled[offset:offset+2], unlabeled[offset:offset+n-2]]
        pool = torch.from_numpy(pool_cache[ids].copy()).to(device)
        dino = torch.from_numpy(dino_cache[ids].copy()).to(device)
        pool = torch.cat((pool[:, 0], pool[:, 1]))
        dino = torch.cat((dino[:, 0], dino[:, 1]))
        y = torch.from_numpy(contract['labels'][ids]).to(device)
        targets = torch.from_numpy(contract['targets'][ids]).to(device)
        legal = torch.from_numpy(contract['legal'][ids]).to(device)
        return pool, dino, y, targets, legal

    def objective(student, data, feature_fn, arm):
        pool, dino, y, targets, legal = data
        outputs = feature_fn(student.core, student.core.pre_concept_model.fc(pool + student.adapter(dino)))
        with torch.no_grad():
            teacher = feature_fn(core, core.pre_concept_model.fc(pool))['logits']
        base = base_terms(outputs, teacher, y, targets, legal)
        aux, bundle = extra_loss(arm, student.core.c2y_model[0], outputs, y, targets, legal, attribute)
        return base['total'] + .1*aux, outputs, bundle

    tolerance = dict(atol=3e-6, rtol=3e-5)
    checks = {}
    for n in (64, 13):
        data = batch(n, 0)
        feature = core.pre_concept_model.fc(data[0])
        with torch.no_grad():
            a, b = original_features(core, feature), from_features(core, feature)
        for key in a:
            torch.testing.assert_close(a[key], b[key], **tolerance)
        checks['batch'+str(n)] = dict(max_output_absolute_error=max(
            float((a[k]-b[k]).abs().max()) for k in a), primary_then_secondary=True)

    for arm in 'BCDM':
        torch.manual_seed(0)
        reference = Student(copy.deepcopy(core)).to(device)
        candidate = copy.deepcopy(reference)
        optimizers = [ft_optimizer(m) for m in (reference, candidate)]
        maximum_loss_error, maximum_gradient_error = 0., 0.
        for step in range(16):
            data = batch(13 if step == 15 else 64, step * 2)
            values = []
            for model, optimizer, fn in zip((reference, candidate), optimizers, (original_features, from_features)):
                optimizer.zero_grad(set_to_none=True)
                loss, outputs, bundle = objective(model, data, fn, arm)
                loss.backward()
                values.append((loss.detach(), outputs, bundle))
            torch.testing.assert_close(values[0][0], values[1][0], **tolerance)
            maximum_loss_error = max(maximum_loss_error, float((values[0][0]-values[1][0]).abs()))
            if arm in 'DM':
                require(torch.equal(values[0][2]['rivals'], values[1][2]['rivals'])
                        and torch.equal(values[0][2]['mask'], values[1][2]['mask']),
                        'batching changed discrete rivals or legal supervision')
            for (name, a), (other_name, b) in zip(reference.named_parameters(), candidate.named_parameters()):
                require(name == other_name and a.requires_grad == b.requires_grad, 'parameter layout changed')
                if a.requires_grad:
                    torch.testing.assert_close(a.grad, b.grad, **tolerance)
                    maximum_gradient_error = max(maximum_gradient_error, float((a.grad-b.grad).abs().max()))
                else:
                    require(a.grad is None and b.grad is None, 'frozen probe parameter acquired gradient')
            for optimizer in optimizers:
                optimizer.step()
        maximum_parameter_error = 0.
        for (name, a), (_, b) in zip(reference.named_parameters(), candidate.named_parameters()):
            if a.requires_grad:
                torch.testing.assert_close(a, b, **tolerance)
                maximum_parameter_error = max(maximum_parameter_error, float((a-b).abs().max()))
            else:
                require(torch.equal(a, b), 'frozen parameter changed')
        for (name, a), (_, b) in zip(reference.named_buffers(), candidate.named_buffers()):
            require(torch.equal(a, b), 'BN/buffer changed')
        checks[arm] = dict(disposable_steps_per_path=16, maximum_loss_error=maximum_loss_error,
                           maximum_gradient_error=maximum_gradient_error,
                           maximum_parameter_error=maximum_parameter_error,
                           original_parameter_layout_and_adam_preserved=True)
        del reference, candidate, optimizers, values, outputs, bundle, loss
    # Measure the same full objective/backward/Adam work, excluding compile/startup.
    timings = {}
    data = batch(64, 0)
    for name, fn in (('original', original_features), ('batched', from_features)):
        model = Student(copy.deepcopy(core)).to(device)
        optimizer = ft_optimizer(model)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            objective(model, data, fn, 'M')[0].backward()
            optimizer.step()
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(24):
            optimizer.zero_grad(set_to_none=True)
            objective(model, data, fn, 'M')[0].backward()
            optimizer.step()
        torch.cuda.synchronize(device)
        timings[name] = (time.perf_counter()-started) / 24
        del model, optimizer
    require(timings['batched'] < timings['original'], 'batched FT did not improve measured throughput')
    return dict(status='PASS_FT_BATCHED_NUMERICAL_AND_TIMING', tolerance=tolerance,
                checks=checks, seconds_per_disposable_update=timings,
                measured_update_speed_ratio=timings['original']/timings['batched'],
                disposable_optimizer_updates=4*16*2 + 2*(3+24),
                formal_optimizer_updates=0, VAL_opened=False, TEST_opened=False)

"""TRAIN-only CPU readiness: fixed-state coverage, real graph and Adam audit."""
import argparse
from collections import Counter
import copy
from pathlib import Path

from ..common import atomic_json, configure_paths, read_json, require, sha
from .protocol import DEFAULT_RUN, MODULES, STAGEA, experiment_source, source_files


def batch_independence_check(model, dataset, contract, schedule, attributes):
    """Check full primary/secondary batch against just its primary L rows.

    Rowwise rival selection, eval-mode modules and L-only reductions permit the
    frozen-state coverage audit to group identical L multisets. Check an ordinary
    batch, the batch with most L rows, and the partial last batch explicitly.
    """
    import torch
    from awa2_c3t_generalization.objective import evidence, labeled_bce
    from .gradients import component, norm, parameters
    batches = [(epoch+1, values[start:start+64]) for epoch, values in enumerate(schedule)
               for start in range(0, len(values), 64)]
    maximum = max(batches, key=lambda row: int(contract['legal'][row[1]].sum()))
    _, params = parameters(model)
    results = []
    for epoch, indices in (batches[0], maximum, batches[-1]):
        raw = torch.utils.data.default_collate([dataset[(epoch, int(i))] for i in indices])
        legal, n = raw[4], len(indices)
        full = model(torch.cat([raw[0][:, 0], raw[0][:, 1]]),
                     torch.cat([raw[1][:, 0], raw[1][:, 1]]))
        small = model(raw[0][legal, 0], raw[1][legal, 0])
        full_t = evidence(model.core.c2y_model[0], full, raw[2], raw[3], legal, attributes, k=3)
        small_t = evidence(model.core.c2y_model[0], small, raw[2][legal], raw[3][legal],
                           torch.ones(int(legal.sum()), dtype=torch.bool), attributes, k=3)
        require(torch.equal(full_t['rivals'][legal], small_t['rivals'])
                and torch.equal(full_t['mask'][legal], small_t['mask'])
                and full_t['count'] == small_t['count'], 'L-only coverage changed rivals/mask')
        full_b = .20*labeled_bce(full['p'][:n], raw[3], legal)
        small_b = .20*labeled_bce(small['p'], raw[3][legal], torch.ones_like(legal[legal]))
        errors = {}
        for name, a, b in (('BCE', full_b, small_b),
                           ('C3T', .025*full_t['loss'], .025*small_t['loss'])):
            ga = component(a, params, retain_graph=True)
            gb = component(b, params, retain_graph=True)
            require(all((x is None) == (y is None) for x, y in zip(ga, gb)),
                    'L-only coverage changed gradient paths')
            delta = tuple(None if x is None else x-y for x, y in zip(ga, gb))
            relative = float(norm(delta))/max(float(norm(ga)), 1e-30)
            require(relative < 1e-4, 'full-batch versus L-only gradient mismatch: '+name)
            torch.testing.assert_close(a.detach(), b.detach(), rtol=1e-5, atol=1e-8)
            errors[name] = relative
        require(all(not layer.training for layer in model.modules()), 'batch-coupled training mode')
        results.append(dict(epoch=epoch, images=n, L_images=int(legal.sum()),
            valid_triples=full_t['count'], rivals_and_mask_exact=True,
            gradient_relative_L2_error=errors))
    return dict(PASS=True, checked_batches=results,
        row_independent_rival_selection=True, secondary_view_not_used_by_auxiliary=True)


def retention_audit(model, dataset, contract, schedule, attributes, out, label):
    """Aux losses depend only on primary-view L. Group identical L multisets.

    Exactly covers all 9320 sequence slots at THIS frozen model state, not the
    unknown future P/N trajectory. No U forward, teacher or optimizer is needed.
    """
    import torch
    from awa2_c3t_generalization.objective import evidence, labeled_bce
    from .gradients import component, parameters, transform
    legal = contract['legal']
    combinations = Counter(tuple(sorted(int(i) for i in ids[legal[ids]]))
        for epoch in schedule for start in range(0, len(epoch), 64)
        for ids in [epoch[start:start+64]])
    require(sum(combinations.values()) == 9320 and all(combinations), 'bad physical batch coverage')
    names, params = parameters(model)
    low = {m: 0 for m in MODULES}
    records = []
    for number, (ids, multiplicity) in enumerate(sorted(combinations.items()), 1):
        raw = torch.utils.data.default_collate([dataset[(1, i)] for i in ids])
        output = model(raw[0][:, 0], raw[1][:, 0])
        y, target, mask = raw[2:5]
        bce = .20*labeled_bce(output['p'], target, mask)
        c3t = evidence(model.core.c2y_model[0], output, y, target, mask, attributes, k=3)
        require(c3t['count'] > 0, 'empty C3T triple set')
        gb, gt = component(bce, params), component(.025*c3t['loss'], params, retain_graph=False)
        _, _, modules = transform(names, gb, gt)
        for module in MODULES:
            low[module] += multiplicity*modules[module]['low_retention']
        records.append(dict(L_indices=list(ids), sequence_updates=multiplicity,
            valid_triples=c3t['count'], modules=modules))
        if number % 100 == 0:
            print('CPU_RETENTION_COVERAGE', label, number, '/', len(combinations), flush=True)
    atomic_json(out/f'RETENTION_{label}.json', dict(snapshot=label, unique_L_multisets=len(records),
        covered_sequence_updates=9320, low_retention_updates=low, records=records,
        no_optimizer_updates=True, future_trajectory_measured=False))
    return dict(snapshot=label, combinations=len(records), covered_updates=9320,
        low_retention_updates=low, low_retention_fraction={m: low[m]/9320 for m in MODULES},
        PASS=all(low[m] <= 4660 for m in MODULES), future_trajectory_measured=False)


def real_graph_check(model, teacher, dataset, c, schedule, attrs, out, saved_optimizer=None):
    import torch
    from ..models import ft_optimizer
    from ..resampling.train import objective as original
    from .gradients import ReceiptHook, add, component, parameters, transform
    from .train import build_objective
    indices = schedule[0, :64]
    raw = torch.utils.data.default_collate([dataset[(1, int(i))] for i in indices])
    results = {}
    for arm in ('P', 'N'):
        optimizer = ft_optimizer(model)
        if saved_optimizer is not None:
            optimizer.load_state_dict(saved_optimizer)
        hook = ReceiptHook(optimizer, model)
        optimizer.zero_grad(set_to_none=True)
        loss, terms, bundle = build_objective(model, teacher, raw, torch.device('cpu'),
            attrs, arm, optimizer, dict(start_updates=0, calls=0,
                low_counts={m: 0 for m in MODULES}, directory=out), hook)
        params, expected = hook.expected
        loss.backward()
        hook.check(optimizer, (), {})  # inspect .grad without making a real-data step
        actual = tuple(p.grad.clone() for p in params)
        optimizer.zero_grad(set_to_none=True)
        reference, _, reference_bundle = original(model, teacher, raw, torch.device('cpu'), attrs,
            'S-E3', dict(start_updates=0, calls=0))
        torch.testing.assert_close(loss.detach(), reference.detach(), rtol=0, atol=0)
        reference_t = component(.1*reference_bundle['loss'], params, retain_graph=False)
        reference_base, _, _ = original(model, teacher, raw, torch.device('cpu'), attrs,
            'S-C', dict(start_updates=0, calls=0))
        reference_base_grad = component(reference_base, params, retain_graph=False)
        from awa2_c3t_generalization.objective import labeled_bce
        second = model(torch.cat([raw[0][:, 0], raw[0][:, 1]]),
                       torch.cat([raw[1][:, 0], raw[1][:, 1]]))
        reference_b = component(.20*labeled_bce(second['p'][:len(indices)], raw[3], raw[4]),
            params, retain_graph=False)
        names, _ = parameters(model)
        reference_p, reference_n, _ = transform(names, reference_b, reference_t)
        independent_final = add(reference_base_grad, reference_p if arm == 'P' else reference_n)
        for got, wanted in zip(actual, independent_final):
            torch.testing.assert_close(got, wanted, rtol=3e-6, atol=3e-8)
        result = bundle['projection_record']
        require(all(p.grad is None for p in teacher.parameters()), 'teacher acquired gradients')
        results[arm] = dict(exact_Adam_receipt_without_step=True,
            original_E3_forward_loss_exact=True, independent_base_plus_auxiliary_gradients_match=True,
            native_Adam_moments_loaded=saved_optimizer is not None,
            modules=result['modules'], adam=result['adam'])
        hook.handle.remove()
        del reference, loss, bundle, actual, optimizer
    model.zero_grad(set_to_none=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    configure_paths(out)
    from .prepare import validate_prepared
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    ready = validate_prepared(out, selected['sha256'])
    smoke = read_json(out/'CPU_SMOKE_PASS.json')
    require(smoke['experiment_source'] == experiment_source()
        and smoke['status'] == 'PASS_BCE_PROJECTION_SYNTHETIC_CPU', 'current synthetic CPU smoke required')
    source = Path(ready['source_run'])
    from ..guard import guard_for
    with guard_for(out, 'projection_cpu_preflight', extra=source_files(source), stagea_run=args.stagea_run) as guard:
        import numpy as np
        import torch
        torch.set_num_threads(4)
        require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
        from ..runtime import cpu_gate, ft_initialization, load_inputs
        from ..cache import cache_identity, check_cache, load_stagea
        from ..models import Student
        from ..data import CacheRows
        from awa2_c3t_generalization.stagea_runtime import tensor_digest
        cpu_gate()
        ft_initialization(args, out)
        p, _, c = load_inputs(guard)
        cache, _ = check_cache(out, cache_identity(out, p))
        teacher, stagea_sha = load_stagea(p, c, 'cpu', args.stagea_run)
        teacher.eval().requires_grad_(False)
        torch.manual_seed(0)
        model = Student(copy.deepcopy(teacher))
        require(tensor_digest(model.state_dict()) == ready['initial_model_sha256'], 'StageA0 FT0 init mismatch')
        dataset = CacheRows(cache, c, 0)
        schedule = np.load(out/'sampling/schedule_FT0.npy', allow_pickle=False)
        attrs = {k: torch.from_numpy(c[k]) for k in ('states', 'reliable')}
        paths_before = {str(p): sha(p) for p in source_files(source)}
        initial_digest = tensor_digest(model.state_dict())
        graph = real_graph_check(model, teacher, dataset, c, schedule, attrs, out)
        graph['batch_independence'] = batch_independence_check(model, dataset, c, schedule, attrs)
        require(tensor_digest(model.state_dict()) == initial_digest, 'CPU graph check changed real parameters')
        snapshots = [retention_audit(model, dataset, c, schedule, attrs, out, 'StageA0')]
        for arm in ('S-C', 'S-E3'):
            checkpoint = source/'finetune_seed0'/arm/'final_epoch20.pt'
            packed = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model.load_state_dict(packed['model'], strict=True)
            optimizer_state = packed['optimizer']
            del packed
            graph[arm+'_native_Adam'] = real_graph_check(model, teacher, dataset, c,
                schedule, attrs, out, optimizer_state)
            graph[arm+'_batch_independence'] = batch_independence_check(
                model, dataset, c, schedule, attrs)
            del optimizer_state
            snapshots.append(retention_audit(model, dataset, c, schedule, attrs, out, arm+'_epoch20'))
        require(all(sha(Path(p)) == expected for p, expected in paths_before.items()), 'old inputs changed')
        require(not torch.cuda.is_initialized(), 'CUDA was initialized')
        guard.clean()
        passed = all(row['PASS'] for row in snapshots)
        atomic_json(out/'CPU_PREFLIGHT.json', dict(status='PASS_BCE_PROJECTION_REAL_CPU' if passed else 'STOP_LOW_RETENTION',
            experiment_source=experiment_source(), StageA100_sha256=stagea_sha,
            real_graph=graph, frozen_state_retention=snapshots,
            future_trajectory_unknown=True, runtime_cumulative_retention_stop=True,
            old_input_hashes=paths_before, GPU_used=False, formal_optimizer_updates=0,
            guard_denied_requests=len(guard.events), VAL_opened=False, TEST_opened=False))
        require(passed, 'more than half of sequence slots retain <10% auxiliary norm; STOP before GPU')
        atomic_json(out/'PROJECTION_READY.json', dict(status='PASS_BCE_PROJECTION_FT0_READY',
            experiment_source=experiment_source(), prepared_sha256=sha(out/'PREPARED.json'),
            CPU_smoke_sha256=sha(out/'CPU_SMOKE_PASS.json'), CPU_preflight_sha256=sha(out/'CPU_PREFLIGHT.json'),
            GPU_used=False, formal_optimizer_updates=0, VAL_opened=False, TEST_opened=False))
        print('PASS_BCE_PROJECTION_FT0_READY', snapshots, flush=True)


if __name__ == '__main__':
    main()

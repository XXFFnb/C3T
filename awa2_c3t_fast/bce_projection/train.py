"""Owner-run P/N FT0: unchanged engine, explicit first-order gradient injection."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

from ..common import atomic_json, configure_paths, output_dir, read_json, require, sha
from ..resampling.train import STEPS, open_trace
from .protocol import (ARMS, DEFAULT_RUN, EPOCHS, EXPOSURES, MODULES, NAME,
                       STAGEA, UPDATES, experiment_source, objective_spec)


def build_objective(student, teacher, raw, device, attributes, arm, optimizer, state, hook):
    import torch
    from torch.nn import functional as F
    from awa2_c3t_generalization.objective import base_terms, evidence, labeled_bce
    from ..models import from_features
    from .gradients import (add, adam_metrics, component, cosine, norm,
                            parameters, surrogate, transform)
    pool, dino, y, target, legal = [v.to(device, non_blocking=True) for v in raw[:5]]
    require(bool(legal.any()), 'common resampling sequence produced an L-empty batch')
    n = len(y)
    pool, dino = torch.cat([pool[:, 0], pool[:, 1]]), torch.cat([dino[:, 0], dino[:, 1]])
    outputs = student(pool, dino)
    with torch.no_grad():
        teacher_logits = from_features(teacher, teacher.pre_concept_model.fc(pool))['logits']
    base = base_terms(outputs, teacher_logits, y, target, legal)
    extra = labeled_bce(outputs['p'][:n], target, legal)
    polarity = evidence(student.core.c2y_model[0], outputs, y, target, legal, attributes, k=3)
    require(polarity['count'] > 0, 'C3T has no valid TRAIN-L triples')
    # Preserve the original E3 arithmetic, reductions and duplicate BCE branches.
    weighted_bce = .10*base['bce']+.10*extra
    base_loss = base['total']+.10*extra
    raw_aux = .025*polarity['loss']
    names, params = parameters(student)
    gb, gt = component(weighted_bce, params), component(raw_aux, params)
    gp, gn, modules = transform(names, gb, gt)
    update = state['start_updates']+state['calls']+1
    recording = update == 1 or update % 100 == 0 or update % STEPS == 0
    components = None
    if recording:
        gce, gkl = component(base['ce'], params), component(.05*base['kl'], params)
        components = dict(CE=float(norm(gce)), weighted_KL=float(norm(gkl)),
            weighted_BCE=float(norm(gb)), raw_C3T=float(norm(gt)),
            raw_C3T_CE_cosine=cosine(gt, gce), raw_C3T_KL_cosine=cosine(gt, gkl))
    gbase = component(base_loss, params, retain_graph=False)
    auxiliary = gp if arm == 'P' else gn
    final = add(gbase, auxiliary)
    state['calls'] += 1
    for module in MODULES:
        state['low_counts'][module] += int(modules[module]['low_retention'])
    failed = [m for m in MODULES if state['low_counts'][m] > update/2]
    if failed:
        atomic_json(state['directory']/'PROJECTION_STOP.json', dict(
            reason='more than half of actual valid updates retain <10% C3T norm',
            attempted_update=update, modules=failed, low_counts=state['low_counts'],
            no_epoch20_result=True, resume_allowed=False, TEST_opened=False))
        raise RuntimeError('PROJECTION_RETENTION_STOP: '+','.join(failed))
    diagnostics = dict(update=update, arm=arm, modules=modules,
        actual_auxiliary='projected' if arm == 'P' else 'norm_matched_original_direction',
        raw_BCE_cosine=cosine(gt, gb), applied_BCE_cosine=cosine(auxiliary, gb),
        applied_auxiliary_norm=float(norm(auxiliary)), raw_auxiliary_norm=float(norm(gt)),
        component_norms=components, adam=None)
    if recording:
        diagnostics['adam'] = adam_metrics(optimizer, names, params, gbase, gb, gt, gp, gn)
    with torch.no_grad():
        ce = .5*(F.cross_entropy(outputs['logits'][:n], y, reduction='none')+
                  F.cross_entropy(outputs['logits'][n:], y, reduction='none'))
        kl = .5*sum(F.kl_div(a.log_softmax(-1), b.softmax(-1), reduction='none').sum(-1)
            for a, b in zip(outputs['logits'].split(n), teacher_logits.split(n)))
        labeled = int(legal.sum())
        descriptive_loss = base_loss.detach()+raw_aux.detach()
        values = torch.stack([base['ce'].detach(), base['kl'].detach(), base['bce'].detach(),
            polarity['loss'].detach(), raw_aux.detach(), ce[legal].sum(), ce[~legal].sum(),
            kl[legal].sum(), kl[~legal].sum(), base['bce'].detach()*labeled, descriptive_loss]).cpu().tolist()
        terms = torch.stack([descriptive_loss, base['ce'].detach(), base['kl'].detach(),
            base['bce'].detach(), extra.detach(), polarity['loss'].detach()])
    record = dict(update=update, epoch=(update-1)//STEPS+1, batch=(update-1) % STEPS+1,
        images=n, L_images=labeled, U_images=n-labeled, potential_valid_triples=polarity['count'],
        applied_valid_triples=polarity['count'], potential_active=1, C3T_applied=1,
        potential_unique_slots=polarity['unique_slots'], legal_L_slots=polarity['legal_L_concept_slots'])
    record.update(zip(('CE', 'KL', 'BCE_L', 'raw_C3T', 'weighted_C3T', 'L_CE_sum',
        'U_CE_sum', 'L_KL_sum', 'U_KL_sum', 'L_BCE_sum', 'total_loss'), values))
    require(all(p.grad is None for p in teacher.parameters()), 'teacher gradient path changed')
    # The original engine calls .backward once. The surrogate is a transport of
    # the already-computed first-order vector, NOT another C3T/BCE backward.
    loss = surrogate(params, final, descriptive_loss)
    injected_aux = surrogate(params, auxiliary, raw_aux)
    hook.expected = params, final
    bundle = dict(polarity, loss=10*injected_aux, trace_record=record,
        projection_record=diagnostics, component_gradient_audit=components)
    return loss, terms, bundle


def open_projection_trace(directory, updates):
    path = directory/'projection_trace.jsonl'
    if updates:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        kept = [r for r in records if r['update'] <= updates]
        require([r['update'] for r in kept] == list(range(1, updates+1)), 'projection trace is incomplete')
        if len(kept) != len(records):
            path.rename(directory/f'projection_trace_uncommitted_{time.time_ns()}.jsonl')
            path.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in kept))
    else:
        kept = []
    counts = {m: sum(r['modules'][m]['low_retention'] for r in kept) for m in MODULES}
    return path.open('a' if updates else 'x', encoding='utf-8'), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=(0,), default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--resume', action='store_true')
    parser.set_defaults(num_workers=0, persistent_workers=True, pin_memory=True,
        prefetch_factor=2, diagnostic_every=100, checkpoint_every=500)
    args = parser.parse_args()
    out = output_dir(args.run_dir)
    configure_paths(out)
    from ..lineage import completed_stagea
    from ..guard import guard_for
    from ..runtime import bind, cpu_gate, failure, ft_initialization, identity, load_inputs
    selected = completed_stagea(args.stagea_run)
    try:
        with guard_for(out, 'bce_projection_'+args.arm, stagea_run=args.stagea_run) as guard:
            from .prepare import validate_ready
            ready = validate_ready(out, selected['sha256'])
            cpu_gate()
            ft_initialization(args, out)
            from ..common import owner_device
            device = owner_device(args.device, out, stagea_run=args.stagea_run)
            from ..cache import cache_identity, check_cache, load_stagea
            from ..models import Student, ft_optimizer
            from ..data import CacheRows
            from ..engine import run
            from ..improvements.train import resume_updates
            from awa2_c3t_generalization.stagea_runtime import tensor_digest
            from .gradients import ReceiptHook
            import numpy as np
            import torch
            p, rows, c = load_inputs(guard)
            cache, cache_receipt = check_cache(out, cache_identity(out, p))
            teacher, selected_sha = load_stagea(p, c, device, args.stagea_run)
            teacher.eval().requires_grad_(False)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            student = Student(copy.deepcopy(teacher)).to(device)
            initial = tensor_digest(student.state_dict())
            require(initial == ready['initial_model_sha256'], 'FT0 initialization changed')
            ident = identity(args, out, 'finetune', epochs=EPOCHS, batch_size=64,
                drop_last=False, updates_per_model=UPDATES, seeds=[0], arms=list(ARMS),
                StageA100_sha256=selected_sha, cache_sha256=cache_receipt['sha256'])
            ident.update(seed=0, FT_seed=0, arm=args.arm, objective=objective_spec(args.arm),
                experiment_source=experiment_source(), sampling_protocol=NAME,
                sampling_schedule_sha256=ready['schedule_sha256'], initial_model_sha256=initial,
                initialization='original FT0 Student(StageA0); zero adapter',
                projection_ready_sha256=sha(out/'PROJECTION_READY.json'))
            directory = out/'finetune_seed0'/args.arm
            directory.mkdir(parents=True, exist_ok=True)
            bind(directory, ident)
            for arm in ARMS:
                other = out/'finetune_seed0'/arm/'IDENTITY.json'
                if other.exists():
                    require({k: v for k, v in read_json(other).items() if k not in ('arm', 'objective')} ==
                        {k: v for k, v in ident.items() if k not in ('arm', 'objective')}, 'P/N settings differ')
            if (directory/'PROJECTION_STOP.json').exists():
                raise RuntimeError('retention stopping condition reached; no automatic resume')
            if (directory/'TRAINING_COMPLETE.json').exists():
                from .summarize import seal_training
                seal_training(directory, ready)
                print('REUSE_COMPLETE_PROJECTION_ARM', args.arm, flush=True)
                return
            updates = resume_updates(directory, args.resume)
            optimizer = ft_optimizer(student)
            hook = ReceiptHook(optimizer, student)
            dataset = CacheRows(cache, c, 0)
            schedule = np.load(out/'sampling/schedule_FT0.npy', allow_pickle=False)
            attributes = {k: torch.from_numpy(c[k]).to(device) for k in ('states', 'reliable')}
            csv_stream, csv_writer = open_trace(directory, updates)
            projection_stream, counts = open_projection_trace(directory, updates)
            state = dict(start_updates=updates, calls=0, low_counts=counts, directory=directory)
            with csv_stream, projection_stream:
                def objective(raw):
                    loss, terms, bundle = build_objective(student, teacher, raw, device,
                        attributes, args.arm, optimizer, state, hook)
                    csv_writer.writerow(bundle['trace_record'])
                    csv_stream.flush()
                    projection_stream.write(json.dumps(bundle['projection_record'], allow_nan=False)+'\n')
                    projection_stream.flush()
                    return loss, terms, bundle
                receipt = run(student, optimizer, None, dataset, schedule, directory, ident,
                    objective, epochs=EPOCHS, drop_last=False, device=device, resume=args.resume,
                    diagnostic_extra=lambda raw, bundle: bundle['projection_record'])
            require(receipt['optimizer_updates'] == UPDATES and receipt['exposures'] == EXPOSURES
                    and hook.checked == UPDATES-updates, 'budget/Adam-receipt audit failed')
            hook.handle.remove()
            from .summarize import seal_training
            seal_training(directory, ready, write=True)
            print('PROJECTION_ARM_COMPLETE', args.arm, '9320 updates', flush=True)
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

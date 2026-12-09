"""Owner-only fixed-budget S-C/S-E3 FT0; TRAIN-only, frozen resampling protocol."""
import argparse
import copy
import csv
import random
import time
from pathlib import Path

from ..common import (atomic_json, configure_paths, output_dir, read_json,
                      require, sha)
from .protocol import (ARMS, DEFAULT_RUN, EPOCHS, EXPOSURES, NAME, STAGEA, UPDATES,
                       WEIGHTS, experiment_source, objective_spec)

TRACE_FIELDS = ('update', 'epoch', 'batch', 'images', 'L_images', 'U_images',
    'potential_valid_triples', 'applied_valid_triples', 'potential_active', 'C3T_applied',
    'potential_unique_slots', 'legal_L_slots', 'CE', 'KL', 'BCE_L', 'raw_C3T',
    'weighted_C3T', 'L_CE_sum', 'U_CE_sum', 'L_KL_sum', 'U_KL_sum',
    'L_BCE_sum', 'total_loss')
STEPS = (29773+63)//64


def group_norms(names, gradients):
    from ..improvements.train import norm
    groups = {}
    for name, grad in zip(names, gradients):
        group = ('head' if 'c2y_model.' in name else 'probability' if
            'concept_prob_generators.' in name else 'context' if
            'concept_context_generators.' in name else 'adapter')
        groups.setdefault(group, []).append(grad)
    return {key: norm(value) for key, value in groups.items()}


def objective(student, teacher, raw, device, attribute, arm, state):
    import torch
    from torch.nn import functional as F
    from awa2_c3t_generalization.objective import base_terms, evidence, labeled_bce
    from ..improvements.train import component_gradients, dot, norm
    from ..models import from_features

    pool, dino, y, targets, legal = [v.to(device, non_blocking=True) for v in raw[:5]]
    n = len(y)
    require(bool(legal.any()), 'fixed resampling protocol produced an L-empty batch')
    pool, dino = torch.cat([pool[:, 0], pool[:, 1]]), torch.cat([dino[:, 0], dino[:, 1]])
    outputs = student(pool, dino)
    with torch.no_grad():
        teacher_logits = from_features(teacher, teacher.pre_concept_model.fc(pool))['logits']
    base = base_terms(outputs, teacher_logits, y, targets, legal)
    extra_bce = labeled_bce(outputs['p'][:n], targets, legal)
    c3t = evidence(student.core.c2y_model[0], outputs, y, targets, legal, attribute, k=3)
    require(c3t['count'] > 0, 'valid C3T mask contradicts audited class-attribute lower bound')
    weight = WEIGHTS[arm]
    weighted_bce = 0.10*base['bce'] + 0.10*extra_bce
    weighted_c3t = weight*c3t['loss']
    # Exactly the old C or E3 formula; no new reweighting/normalization factor.
    loss = base['total'] + 0.10*extra_bce + weighted_c3t
    terms = torch.stack([loss.detach(), base['ce'].detach(), base['kl'].detach(),
        base['bce'].detach(), extra_bce.detach(), c3t['loss'].detach()])
    update = state['start_updates'] + state['calls'] + 1
    state['calls'] += 1
    recording = update % 100 == 0 or update % STEPS == 0
    audit = None
    if recording:
        named = [(name, p) for name, p in student.named_parameters() if p.requires_grad]
        names, params = zip(*named)
        components = dict(CE=base['ce'], weighted_KL=0.05*base['kl'],
            combined_weighted_BCE=weighted_bce, weighted_C3T=weighted_c3t)
        # S-C: hypothetical E3 C3T direction is diagnostic only, absent from loss.
        if weight == 0:
            components['potential_C3T_0025'] = 0.025*c3t['loss']
        gradients, norms = component_gradients(components, params)
        candidate = gradients['weighted_C3T' if weight else 'potential_C3T_0025']
        cnorm = norm(candidate)
        bnorm = norms['combined_weighted_BCE']
        cosine = dot(candidate, gradients['combined_weighted_BCE'])/(cnorm*bnorm) if cnorm and bnorm else None
        path = group_norms(names, candidate)
        require(path.get('head', 0.) == path.get('probability', 0.) == 0.,
                'C3T unexpectedly has a direct head/probability gradient')
        require(all(p.grad is None for p in teacher.parameters()), 'teacher received gradients')
        audit = dict(update=update, weighted_component_norms=norms,
            combined_weighted_BCE_norm=bnorm,
            applied_C3T_vs_BCE_cosine=cosine if weight else None,
            potential_C3T_0025_vs_BCE_cosine=cosine,
            potential_C3T_parameter_group_norms=path,
            C3T_head_and_probability_direct_gradients_zero=True,
            teacher_gradients_absent=True)
    with torch.no_grad():
        logits = outputs['logits'].detach()
        ce = .5*(F.cross_entropy(logits[:n], y, reduction='none')
                  + F.cross_entropy(logits[n:], y, reduction='none'))
        kl = .5*sum(F.kl_div(F.log_softmax(a, dim=-1), F.softmax(b, dim=-1),
                             reduction='none').sum(-1)
                     for a, b in zip(logits.split(n), teacher_logits.split(n)))
        labeled = int(legal.sum())
        values = torch.stack([base['ce'].detach(), base['kl'].detach(), base['bce'].detach(),
            c3t['loss'].detach(), weighted_c3t.detach(), ce[legal].sum(), ce[~legal].sum(),
            kl[legal].sum(), kl[~legal].sum(), base['bce'].detach()*labeled, loss.detach()])
        values = values.cpu().tolist()
    record = dict(update=update, epoch=(update-1)//STEPS+1, batch=(update-1) % STEPS+1,
        images=n, L_images=labeled, U_images=n-labeled,
        potential_valid_triples=c3t['count'], applied_valid_triples=c3t['count'] if weight else 0,
        potential_active=1, C3T_applied=int(weight > 0), potential_unique_slots=c3t['unique_slots'],
        legal_L_slots=c3t['legal_L_concept_slots'])
    record.update(zip(('CE', 'KL', 'BCE_L', 'raw_C3T', 'weighted_C3T', 'L_CE_sum',
                      'U_CE_sum', 'L_KL_sum', 'U_KL_sum', 'L_BCE_sum', 'total_loss'), values))
    # Core engine's count/norm fields mean APPLIED supervision, never hypothetical.
    bundle = dict(c3t, count=record['applied_valid_triples'],
        unique_slots=c3t['unique_slots'] if weight else 0,
        loss=c3t['loss']*(weight/0.10), component_gradient_audit=audit,
        trace_record=record, potential_valid_triples=c3t['count'])
    return loss, terms, bundle


def open_trace(directory, start_updates):
    path = directory/'supervision_trace.csv'
    if not start_updates:
        stream = path.open('x', newline='', encoding='utf-8')
        writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        return stream, writer
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    committed = [r for r in rows if int(r['update']) <= start_updates]
    require([int(r['update']) for r in committed] == list(range(1, start_updates+1)),
            'committed supervision trace is missing or duplicated')
    if len(rows) != len(committed):
        archive = directory/f'supervision_trace_uncommitted_{time.time_ns()}.csv'
        path.rename(archive)
        with path.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
            writer.writeheader()
            writer.writerows(committed)
    stream = path.open('a', newline='', encoding='utf-8')
    return stream, csv.DictWriter(stream, fieldnames=TRACE_FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=(0,), default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--resume', action='store_true')
    # Frozen settings are explicit in the identity; no CLI hyperparameter overrides.
    parser.set_defaults(num_workers=0, persistent_workers=True, pin_memory=True,
                        prefetch_factor=2, diagnostic_every=100, checkpoint_every=500)
    args = parser.parse_args()
    out = output_dir(args.run_dir)
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    configure_paths(out)
    from ..guard import guard_for
    from ..runtime import bind, cpu_gate, failure, ft_initialization, identity as make_identity, load_inputs
    try:
        with guard_for(out, 'resampling_'+args.arm, stagea_run=args.stagea_run) as guard:
            from .prepare import validate_ready
            ready = validate_ready(out, selected['sha256'])
            cpu_entry = read_json(out/'ENTRY_CPU_CHECK.json')
            require(cpu_entry['status'] == 'PASS_GUARDED_RESAMPLING_CPU_ENTRY'
                    and cpu_entry['experiment_source'] == experiment_source()
                    and cpu_entry['StageA100_sha256'] == selected['sha256']
                    and cpu_entry['optimizer_updates'] == 0 and not cpu_entry['GPU_used'],
                    'matching guarded CPU entry check must pass before formal execution')
            cpu_gate()
            ft_initialization(args, out)
            from ..common import owner_device
            device = owner_device(args.device, out, stagea_run=args.stagea_run)
            p, rows, c = load_inputs(guard)
            from ..cache import cache_identity, check_cache, load_stagea
            cache, cache_receipt = check_cache(out, cache_identity(out, p))
            teacher, stagea_sha = load_stagea(p, c, device, args.stagea_run)
            from ..data import CacheRows
            from ..models import Student, ft_optimizer
            from ..engine import run
            from ..improvements.train import resume_updates
            from awa2_c3t_generalization.stagea_runtime import tensor_digest
            import numpy as np
            import torch
            schedule = np.load(out/'sampling/schedule_FT0.npy', allow_pickle=False)
            require(stagea_sha == selected['sha256'] and schedule.shape == (EPOCHS, len(rows))
                    and sha(out/'sampling/schedule_FT0.npy') == ready['artifacts_sha256']['sampling/schedule_FT0.npy'],
                    'initialization or audited sample sequence changed')
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            teacher.eval().requires_grad_(False)
            student = Student(copy.deepcopy(teacher)).to(device)
            initial_sha = tensor_digest(student.state_dict())
            require(initial_sha == cpu_entry['initial_model_sha256'],
                    'GPU initialization differs from the checked original CPU FT0 initialization')
            ident = make_identity(args, out, 'finetune', epochs=EPOCHS, batch_size=64,
                drop_last=False, updates_per_model=UPDATES, seeds=[0], arms=list(ARMS),
                StageA100_sha256=stagea_sha, cache_sha256=cache_receipt['sha256'])
            ident.update(seed=0, FT_seed=0, arm=args.arm, objective=objective_spec(args.arm),
                experiment_source=experiment_source(), sampling_protocol=NAME,
                sampling_schedule_sha256=sha(out/'sampling/schedule_FT0.npy'),
                initial_model_sha256=initial_sha, initialization='original FT0 Student(StageA0); zero adapter',
                gradient_audit_every=100, partial_final_batch=13,
                sampling_ready_sha256=sha(out/'RESAMPLING_READY.json'))
            directory = out/'finetune_seed0'/args.arm
            directory.mkdir(parents=True, exist_ok=True)
            bind(directory, ident)
            for arm in ARMS:
                pair = out/'finetune_seed0'/arm/'IDENTITY.json'
                if pair.exists():
                    other = read_json(pair)
                    require({k: v for k, v in other.items() if k not in ('arm', 'objective')}
                            == {k: v for k, v in ident.items() if k not in ('arm', 'objective')},
                            'paired arms differ in initialization/sampling/settings')
            if (directory/'TRAINING_COMPLETE.json').exists():
                done = read_json(directory/'TRAINING_COMPLETE.json')
                require(done['identity'] == ident and done['optimizer_updates'] == UPDATES
                        and done['exposures'] == EXPOSURES
                        and sha(directory/'final_epoch20.pt') == done['checkpoint_sha256']
                        and (directory/'RESAMPLING_COMPLETE.json').exists(), 'completed run changed')
                print('REUSE_COMPLETE_RESAMPLING_ARM', args.arm, flush=True)
                return
            start_updates = resume_updates(directory, args.resume)
            optimizer = ft_optimizer(student)
            dataset = CacheRows(cache, c, 0)
            attributes = {k: torch.from_numpy(c[k]).to(device) for k in ('states', 'reliable')}
            state = dict(start_updates=start_updates, calls=0)
            stream, writer = open_trace(directory, start_updates)
            with stream:
                def loss_fn(raw):
                    loss, terms, bundle = objective(student, teacher, raw, device, attributes, args.arm, state)
                    writer.writerow(bundle['trace_record'])
                    stream.flush()
                    return loss, terms, bundle

                def diagnostics(raw, bundle):
                    return dict(potential_valid_triples=bundle['potential_valid_triples'],
                        applied_valid_triples=bundle['count'],
                        component_gradient_audit=bundle['component_gradient_audit'],
                        per_update_supervision=bundle['trace_record'])

                receipt = run(student, optimizer, None, dataset, schedule, directory, ident,
                    loss_fn, epochs=EPOCHS, drop_last=False, device=device, resume=args.resume,
                    diagnostic_extra=diagnostics)
            from .summarize import training_statistics
            stats = training_statistics(directory, c['legal'], schedule)
            require(receipt['optimizer_updates'] == UPDATES and receipt['exposures'] == EXPOSURES,
                    'fixed training budget changed')
            atomic_json(directory/'RESAMPLING_COMPLETE.json', dict(
                status='COMPLETE_FIXED_FT0_RESAMPLING_ARM', training_receipt_sha256=sha(directory/'TRAINING_COMPLETE.json'),
                trace_sha256=sha(directory/'supervision_trace.csv'),
                diagnostics_sha256=sha(directory/'diagnostics.csv'), **stats))
            print('RESAMPLING_ARM_COMPLETE', args.arm, 'updates=9320', flush=True)
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

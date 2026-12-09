"""Owner-run, full-budget FT0 E1/E2 candidate; no VAL/TEST access."""
import argparse
import copy
import random
from pathlib import Path

from ..common import (PACKAGE, atomic_json, output_dir, read_json, require, sha,
                      source_identity)
from ..runtime import (bind, cpu_gate, failure, ft_initialization,
                       identity as base_identity, load_inputs)


CANDIDATES = {
    'E1': dict(extra_bce_weight=0.10, c3t_weight=0.10),
    'E2_L005': dict(extra_bce_weight=0.0, c3t_weight=0.05),
    'E2_L0025': dict(extra_bce_weight=0.0, c3t_weight=0.025),
}
EPOCHS = 20
UPDATES = 9320
EXPOSURES = 595460
GRADIENT_AUDIT_EVERY = 100


def improvement_source():
    return {str(path.relative_to(PACKAGE.parent)): sha(path)
            for path in sorted(Path(__file__).parent.glob('*.py'))}


def norm(grads):
    import torch
    values = [g.detach().double().square().sum() for g in grads if g is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def dot(left, right):
    import torch
    values = [(a.detach().double()*b.detach().double()).sum()
              for a, b in zip(left, right) if a is not None and b is not None]
    return float(torch.stack(values).sum()) if values else 0.0


def component_gradients(components, params):
    import torch
    names = list(components)
    results = {}
    for i, name in enumerate(names):
        results[name] = torch.autograd.grad(
            components[name], params, retain_graph=True, allow_unused=True)
    norms = {name: norm(value) for name, value in results.items()}
    return results, norms


def compose_candidate_loss(base_total, raw_bce, raw_c3t, candidate):
    spec = CANDIDATES[candidate]
    extra_bce = raw_bce*spec['extra_bce_weight']
    weighted_c3t = raw_c3t*spec['c3t_weight']
    return base_total+extra_bce+weighted_c3t, extra_bce, weighted_c3t


def objective(student, teacher, raw, device, attribute, candidate, update_state):
    import torch
    from awa2_c3t_generalization.objective import base_terms, evidence, labeled_bce

    spec = CANDIDATES[candidate]
    pool, dino, y, targets, legal = [x.to(device, non_blocking=True) for x in raw[:5]]
    pool = torch.cat([pool[:, 0], pool[:, 1]])
    dino = torch.cat([dino[:, 0], dino[:, 1]])
    outputs = student(pool, dino)
    from ..models import from_features
    with torch.no_grad():
        teacher_logits = from_features(
            teacher, teacher.pre_concept_model.fc(pool))['logits']
    base = base_terms(outputs, teacher_logits, y, targets, legal)
    extra_bce = labeled_bce(outputs['p'][:len(y)], targets, legal)
    c3t = evidence(student.core.c2y_model[0], outputs, y, targets, legal, attribute, k=3)
    loss, weighted_extra_bce, weighted_c3t = compose_candidate_loss(
        base['total'], extra_bce, c3t['loss'], candidate)
    terms = torch.stack([loss.detach(), base['ce'].detach(), base['kl'].detach(),
                         base['bce'].detach(), extra_bce.detach(), c3t['loss'].detach()])

    next_update = update_state['start_updates'] + update_state['calls'] + 1
    update_state['calls'] += 1
    # Audit only on updates that the engine will persist and that contain
    # authorized TRAIN-L C3T/BCE supervision. L is sparse in AwA2 TRAIN.
    should_audit = (next_update % GRADIENT_AUDIT_EVERY == 0
                    and c3t['count'] > 0 and bool(legal.any()))
    if should_audit:
        params = [p for p in student.parameters() if p.requires_grad]
        components = {
            'CE': base['ce'],
            'weighted_KL': 0.05*base['kl'],
            'base_weighted_BCE': 0.10*base['bce'],
            'extra_weighted_BCE': weighted_extra_bce,
            'weighted_C3T': weighted_c3t,
        }
        gradients, norms = component_gradients(components, params)
        bce_grads = [a + b if a is not None and b is not None else
                     a if b is None else b
                     for a, b in zip(gradients['base_weighted_BCE'],
                                     gradients['extra_weighted_BCE'])]
        bce_norm = norm(bce_grads)
        c3t_norm = norms['weighted_C3T']
        cosine = None
        if bce_norm > 0 and c3t_norm > 0:
            cosine = dot(bce_grads, gradients['weighted_C3T'])/(bce_norm*c3t_norm)
        c3t['component_gradient_audit'] = dict(
            update=next_update, weighted_component_norms=norms,
            combined_weighted_BCE_norm=bce_norm,
            weighted_C3T_vs_weighted_BCE_cosine=cosine)

    c3t['loss_audit'] = dict(
        raw_CE=base['ce'].detach(), raw_KL=base['kl'].detach(),
        raw_base_BCE_L=base['bce'].detach(), raw_extra_BCE_L=extra_bce.detach(),
        raw_C3T=c3t['loss'].detach(), weighted_CE=base['ce'].detach(),
        weighted_KL=(0.05*base['kl']).detach(),
        weighted_base_BCE_L=(0.10*base['bce']).detach(),
        weighted_extra_BCE_L=weighted_extra_bce.detach(),
        weighted_C3T=weighted_c3t.detach(), total=loss.detach())

    # The existing engine measures 0.10 * bundle['loss']; rescale this diagnostic
    # view so its norm equals the actual candidate-weighted C3T gradient.
    c3t = dict(c3t)
    c3t['loss'] = c3t['loss']*(spec['c3t_weight']/0.10)
    return loss, terms, c3t


def resume_updates(directory, resume):
    latest = directory/'latest.pt'
    if not latest.exists():
        require(not resume, 'cannot resume: latest checkpoint is missing')
        return 0
    require(resume, 'partial candidate exists; rerun with --resume')
    pointer = read_json(latest)
    require(pointer['format'] == 'ATOMIC_CHECKPOINT_POINTER_V1'
            and Path(pointer['file']).name == pointer['file'], 'invalid resume pointer')
    target = directory/pointer['file']
    require(sha(target) == pointer['sha256'], 'resume checkpoint pointer hash mismatch')
    sidecar = read_json(target.with_suffix('.json'))
    require(sidecar['sha256'] == pointer['sha256'], 'resume checkpoint sidecar mismatch')
    return int(sidecar['optimizer_updates'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=tuple(CANDIDATES), required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-dir', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_improvements_ft0')
    parser.add_argument('--stagea-run', type=Path,
                        default=PACKAGE/'runs/stagea_crop_first_v10')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--persistent-workers', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--pin-memory', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--diagnostic-every', type=int, default=100)
    parser.add_argument('--checkpoint-every', type=int, default=500)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    require(args.num_workers == 0, 'feature-cache FT is fixed to num_workers=0')
    require(args.diagnostic_every == 100 and args.checkpoint_every == 500
            and args.pin_memory and args.persistent_workers and args.prefetch_factor == 2,
            'loader/checkpoint/diagnostic settings must match the original FT protocol')
    out = output_dir(args.run_dir)
    reuse = read_json(out/'IMPROVEMENT_CACHE_REUSE.json')
    require(reuse['status'] ==
            'PASS_VERIFIED_TRAIN_CACHE_REUSE', 'run must pass CPU cache preparation first')
    require(reuse['improvement_source'] == improvement_source(),
            'improvement scripts changed after cache preparation; prepare a fresh run directory')
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    from ..common import configure_paths
    configure_paths(out)
    from ..guard import guard_for
    try:
        with guard_for(out, 'improvement_'+args.candidate, stagea_run=args.stagea_run) as guard:
            cpu_gate()
            ft_initialization(args, out)
            from ..common import owner_device
            device = owner_device(args.device, out, stagea_run=args.stagea_run)
            p, rows, c = load_inputs(guard)
            from ..cache import cache_identity, check_cache, load_stagea
            cache_dir, cache_receipt = check_cache(out, cache_identity(out, p))
            core, stagea_sha = load_stagea(p, c, device, args.stagea_run)
            from ..data import CacheRows, ft_schedule
            from ..models import Student, ft_optimizer
            from ..engine import run
            import numpy as np
            import torch

            identity = base_identity(args, out, 'finetune', epochs=EPOCHS, batch_size=64,
                drop_last=False, updates_per_model=UPDATES, seeds=[0],
                arms=[args.candidate], StageA100_sha256=stagea_sha,
                cache_sha256=cache_receipt['sha256'])
            identity.update(seed=0, arm=args.candidate, candidate=args.candidate,
                arms=list(CANDIDATES),
                objective=dict(base='CE+0.05*KL+0.10*BCE_L',
                    extra_BCE_weight=CANDIDATES[args.candidate]['extra_bce_weight'],
                    C3T_k=3, C3T_weight=CANDIDATES[args.candidate]['c3t_weight'],
                    C3T_normalization='mean over valid TRAIN-L triples'),
                experiment_source=improvement_source(), FT_seed=0,
                schedule='ft_schedule(image_count=29773,epochs=20,seed=0)',
                gradient_audit_every=GRADIENT_AUDIT_EVERY)
            directory = out/'finetune_seed0'/args.candidate
            directory.mkdir(parents=True, exist_ok=True)
            bind(directory, identity)
            if (directory/'TRAINING_COMPLETE.json').exists():
                complete = read_json(directory/'TRAINING_COMPLETE.json')
                require(complete['identity'] == identity and complete['optimizer_updates'] == UPDATES
                        and sha(directory/'final_epoch20.pt') == complete['checkpoint_sha256'],
                        'completed candidate identity/checkpoint changed')
                print('REUSE_COMPLETE_CANDIDATE', args.candidate, flush=True)
                return
            start_updates = resume_updates(directory, args.resume)

            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            core.eval().requires_grad_(False)
            student = Student(copy.deepcopy(core)).to(device)
            optimizer = ft_optimizer(student)
            dataset = CacheRows(cache_dir, c, 0)
            schedule = ft_schedule(len(rows), EPOCHS, 0)
            attribute = {k: torch.from_numpy(c[k]).to(device) for k in ('states', 'reliable')}
            update_state = dict(start_updates=start_updates, calls=0)

            def loss_fn(raw):
                return objective(student, core, raw, device, attribute,
                                 args.candidate, update_state)

            def diagnostics(raw, bundle):
                return dict(valid_triples=bundle['count'],
                    unique_supervised_slots=bundle['unique_slots'],
                    legal_L_slots=bundle['legal_L_concept_slots'],
                    valid_triple_fraction=bundle['valid_triple_fraction'],
                    unique_slot_fraction=bundle['unique_slot_fraction'],
                    component_gradient_audit=bundle.get('component_gradient_audit'),
                    loss_audit={name: float(value) for name, value in
                                bundle['loss_audit'].items()})

            receipt = run(student, optimizer, None, dataset, schedule, directory,
                identity, loss_fn, epochs=EPOCHS, drop_last=False, device=device,
                resume=args.resume, diagnostic_extra=diagnostics)
            require(receipt['optimizer_updates'] == UPDATES and receipt['exposures'] == EXPOSURES,
                    'candidate budget changed')
            print('AWA2_IMPROVEMENT_COMPLETE', args.candidate,
                  'updates='+str(receipt['optimizer_updates']), flush=True)
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

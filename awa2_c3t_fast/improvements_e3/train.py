"""Owner-run full-budget E3: extra TRAIN-L BCE plus reduced Top-3 C3T."""
import argparse
import copy
import random
from pathlib import Path

from ..common import (PACKAGE, atomic_json, output_dir, read_json, require, sha,
                      source_identity)
from ..improvements.prepare import improvement_source as prepared_improvement_source
from ..runtime import (bind, cpu_gate, failure, ft_initialization,
                       identity as base_identity, load_inputs)


EPOCHS = 20
UPDATES = 9320
EXPOSURES = 595460
EXTRA_BCE_WEIGHT = 0.10
C3T_WEIGHT = 0.025
GRADIENT_AUDIT_EVERY = 100
DEFAULT_RUN = PACKAGE/'runs/awa2_c3t_e3_ft0'


def experiment_source():
    from ..improvements.train import __file__ as shared_train_file
    paths = sorted(Path(__file__).parent.glob('*.py'))
    paths.append(Path(shared_train_file).resolve())
    return {str(path.relative_to(PACKAGE.parent)): sha(path) for path in sorted(set(paths))}


def objective(student, teacher, raw, device, attribute, update_state):
    import torch
    from awa2_c3t_generalization.objective import (base_terms, evidence,
                                                   labeled_bce)
    from ..improvements.train import component_gradients, dot, norm
    from ..models import from_features

    pool, dino, labels, targets, legal = [x.to(device, non_blocking=True) for x in raw[:5]]
    n = len(labels)
    pool = torch.cat([pool[:, 0], pool[:, 1]])
    dino = torch.cat([dino[:, 0], dino[:, 1]])
    outputs = student(pool, dino)
    with torch.no_grad():
        teacher_logits = from_features(
            teacher, teacher.pre_concept_model.fc(pool))['logits']

    base = base_terms(outputs, teacher_logits, labels, targets, legal)
    extra_bce = labeled_bce(outputs['p'][:n], targets, legal)
    c3t = evidence(student.core.c2y_model[0], outputs, labels, targets,
                   legal, attribute, k=3)
    weighted_extra_bce = EXTRA_BCE_WEIGHT * extra_bce
    weighted_c3t = C3T_WEIGHT * c3t['loss']
    loss = base['total'] + weighted_extra_bce + weighted_c3t
    terms = torch.stack([loss.detach(), base['ce'].detach(), base['kl'].detach(),
                         base['bce'].detach(), extra_bce.detach(), c3t['loss'].detach()])

    next_update = update_state['start_updates'] + update_state['calls'] + 1
    update_state['calls'] += 1
    if (next_update % GRADIENT_AUDIT_EVERY == 0 and c3t['count'] > 0
            and bool(legal.any())):
        params = [parameter for parameter in student.parameters()
                  if parameter.requires_grad]
        components = {
            'CE': base['ce'],
            'weighted_KL': 0.05 * base['kl'],
            'weighted_base_BCE': 0.10 * base['bce'],
            'weighted_extra_BCE': weighted_extra_bce,
            'weighted_C3T': weighted_c3t,
        }
        gradients, norms = component_gradients(components, params)
        bce_gradients = [left + right if left is not None and right is not None
                         else left if right is None else right
                         for left, right in zip(gradients['weighted_base_BCE'],
                                                gradients['weighted_extra_BCE'])]
        bce_norm = norm(bce_gradients)
        c3t_norm = norms['weighted_C3T']
        cosine = None
        if bce_norm > 0 and c3t_norm > 0:
            cosine = dot(bce_gradients, gradients['weighted_C3T']) / (bce_norm*c3t_norm)
        c3t['component_gradient_audit'] = dict(
            update=next_update,
            weighted_component_norms=norms,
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

    # The shared engine reports 0.10 * bundle['loss'] as its auxiliary norm.
    c3t = dict(c3t, loss=c3t['loss'] * (C3T_WEIGHT / 0.10))
    return loss, terms, c3t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('train',), required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--stagea-run', type=Path,
                        default=PACKAGE/'runs/stagea_crop_first_v10')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--persistent-workers', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--pin-memory', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--diagnostic-every', type=int, default=100)
    parser.add_argument('--checkpoint-every', type=int, default=500)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    require(args.num_workers == 0 and args.diagnostic_every == 100
            and args.checkpoint_every == 500 and args.pin_memory
            and args.persistent_workers and args.prefetch_factor == 2,
            'E3 must use the verified cached-FT loader/checkpoint protocol')

    out = output_dir(args.run_dir)
    reuse = read_json(out/'IMPROVEMENT_CACHE_REUSE.json')
    require(reuse['status'] == 'PASS_VERIFIED_TRAIN_CACHE_REUSE'
            and reuse['improvement_source'] == prepared_improvement_source(),
            'run must have a verified TRAIN cache prepared from the current implementation')
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    from ..common import configure_paths
    configure_paths(out)
    from ..guard import guard_for

    try:
        with guard_for(out, 'improvement_E3', stagea_run=args.stagea_run) as guard:
            cpu_gate()
            ft_initialization(args, out)
            from ..common import owner_device
            device = owner_device(args.device, out, stagea_run=args.stagea_run)
            p, rows, contract = load_inputs(guard)
            from ..cache import cache_identity, check_cache, load_stagea
            cache_dir, cache_receipt = check_cache(out, cache_identity(out, p))
            teacher, stagea_sha = load_stagea(p, contract, device, args.stagea_run)
            require(stagea_sha == selected['sha256'],
                    'E3 initialization differs from the selected StageA100')
            from ..data import CacheRows, ft_schedule
            from ..engine import run
            from ..models import Student, ft_optimizer
            import numpy as np
            import torch

            identity = base_identity(args, out, 'finetune', epochs=EPOCHS,
                batch_size=64, drop_last=False, updates_per_model=UPDATES,
                seeds=[0], arms=['E3'], StageA100_sha256=stagea_sha,
                cache_sha256=cache_receipt['sha256'])
            identity.update(seed=0, arm='E3', candidate='E3', arms=['E3'],
                objective=dict(base='CE+0.05*KL+0.10*BCE_L',
                    extra_BCE_weight=EXTRA_BCE_WEIGHT, C3T_k=3,
                    C3T_weight=C3T_WEIGHT,
                    C3T_normalization='mean over valid TRAIN-L triples'),
                experiment_source=experiment_source(), FT_seed=0,
                schedule='ft_schedule(image_count=29773,epochs=20,seed=0)',
                gradient_audit_every=GRADIENT_AUDIT_EVERY)

            directory = out/'finetune_seed0/E3'
            directory.mkdir(parents=True, exist_ok=True)
            bind(directory, identity)
            if (directory/'TRAINING_COMPLETE.json').exists():
                receipt = read_json(directory/'TRAINING_COMPLETE.json')
                require(receipt['identity'] == identity
                        and receipt['optimizer_updates'] == UPDATES
                        and receipt['exposures'] == EXPOSURES
                        and sha(directory/'final_epoch20.pt') == receipt['checkpoint_sha256'],
                        'completed E3 identity/checkpoint changed')
                print('REUSE_COMPLETE_CANDIDATE E3', flush=True)
                return

            latest = directory/'latest.pt'
            if latest.exists():
                require(args.resume, 'partial E3 exists; use --resume to continue')
                from ..improvements.train import resume_updates
                start_updates = resume_updates(directory, True)
            else:
                require(not args.resume, 'cannot resume E3: latest checkpoint is missing')
                start_updates = 0

            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            teacher.eval().requires_grad_(False)
            student = Student(copy.deepcopy(teacher)).to(device)
            optimizer = ft_optimizer(student)
            dataset = CacheRows(cache_dir, contract, 0)
            schedule = ft_schedule(len(rows), EPOCHS, 0)
            attribute = {key: torch.from_numpy(contract[key]).to(device)
                         for key in ('states', 'reliable')}
            update_state = dict(start_updates=start_updates, calls=0)

            def loss_fn(raw):
                return objective(student, teacher, raw, device, attribute, update_state)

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
            require(receipt['optimizer_updates'] == UPDATES
                    and receipt['exposures'] == EXPOSURES,
                    'E3 training budget changed')
            print('AWA2_E3_COMPLETE updates='+str(receipt['optimizer_updates']),
                  flush=True)
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

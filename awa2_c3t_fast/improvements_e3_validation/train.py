"""Train only frozen-protocol E3 FT1-FT3; B/C controls are read-only."""
import argparse
import copy
import random
from pathlib import Path

from ..common import (PACKAGE, output_dir, read_json, require, sha,
                      source_identity)
from ..improvements.prepare import improvement_source as prepared_improvement_source
from ..improvements_e3.train import (C3T_WEIGHT, EPOCHS, EXPOSURES,
    EXTRA_BCE_WEIGHT, GRADIENT_AUDIT_EVERY, UPDATES, objective)
from ..runtime import (bind, cpu_gate, failure, ft_initialization,
                       identity as base_identity, load_inputs)
from .preflight import audit as audit_seed_mapping
from .source import training_source


SEEDS = (1, 2, 3)
DEFAULT_RUN = PACKAGE/'runs/awa2_c3t_e3_ft1_ft3'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('train',), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--baseline-run', type=Path,
                        default=PACKAGE/'runs/full_experiment_v14')
    parser.add_argument('--e3-ft0-run', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_e3_ft0')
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
    require(tuple(args.seeds) == SEEDS,
            'the frozen confirmation run must contain FT1, FT2, and FT3')
    require(args.num_workers == 0 and args.diagnostic_every == 100
            and args.checkpoint_every == 500 and args.pin_memory
            and args.persistent_workers and args.prefetch_factor == 2,
            'E3 must match the original cached-FT loader/diagnostic/checkpoint settings')

    baseline = args.baseline_run.resolve()
    e3_ft0 = args.e3_ft0_run.resolve()
    stagea_run = args.stagea_run.resolve()
    out = output_dir(args.run_dir)
    reuse = read_json(out/'IMPROVEMENT_CACHE_REUSE.json')
    require(reuse['status'] == 'PASS_VERIFIED_TRAIN_CACHE_REUSE'
            and reuse['improvement_source'] == prepared_improvement_source(),
            'new run must first pass the immutable CPU TRAIN-cache preparation')
    audit_seed_mapping(baseline, e3_ft0, stagea_run)

    from ..lineage import completed_stagea
    selected = completed_stagea(stagea_run)
    from ..common import configure_paths
    configure_paths(out)
    from ..guard import guard_for

    try:
        with guard_for(out, 'improvement_E3_FT1_FT3',
                       stagea_run=stagea_run) as guard:
            cpu_gate()
            ft_initialization(args, out)
            from ..common import owner_device
            device = owner_device(args.device, out, stagea_run=stagea_run)
            p, rows, contract = load_inputs(guard)
            require(len(rows) == 29773,
                    'TRAIN image count differs from the frozen AwA2 v2 schedule')
            from ..cache import cache_identity, check_cache, load_stagea
            cache_dir, cache_receipt = check_cache(out, cache_identity(out, p))
            teacher, stagea_sha = load_stagea(p, contract, device, stagea_run)
            require(stagea_sha == selected['sha256'],
                    'selected StageA checkpoint changed after static preflight')
            from ..data import CacheRows, ft_schedule
            from ..engine import run
            from ..models import Student, ft_optimizer
            import numpy as np
            import torch

            teacher.eval().requires_grad_(False)
            attribute = {key: torch.from_numpy(contract[key]).to(device)
                         for key in ('states', 'reliable')}
            for seed in SEEDS:
                identity = base_identity(args, out, 'finetune', epochs=EPOCHS,
                    batch_size=64, drop_last=False, updates_per_model=UPDATES,
                    seeds=[0, 1, 2, 3], arms=['E3'],
                    StageA100_sha256=stagea_sha,
                    cache_sha256=cache_receipt['sha256'])
                identity.update(seed=seed, arm='E3', candidate='E3',
                    objective=dict(base='CE+0.05*KL+0.10*BCE_L',
                        extra_BCE_weight=EXTRA_BCE_WEIGHT, C3T_k=3,
                        C3T_weight=C3T_WEIGHT,
                        C3T_normalization='mean over valid TRAIN-L triples'),
                    experiment_source=training_source(), FT_seed=seed,
                    initialization='fresh StageA100 copy; Python/NumPy/Torch seed equals FT seed',
                    schedule=f'ft_schedule(image_count=29773,epochs=20,seed={seed})',
                    gradient_audit_every=GRADIENT_AUDIT_EVERY)

                directory = out/f'finetune_seed{seed}/E3'
                directory.mkdir(parents=True, exist_ok=True)
                bind(directory, identity)
                complete_path = directory/'TRAINING_COMPLETE.json'
                if complete_path.exists():
                    receipt = read_json(complete_path)
                    require(receipt['identity'] == identity
                            and receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH'
                            and receipt['epoch'] == EPOCHS
                            and receipt['optimizer_updates'] == UPDATES
                            and receipt['exposures'] == EXPOSURES
                            and sha(directory/'final_epoch20.pt') ==
                                receipt['checkpoint_sha256'],
                            f'FT{seed} completed checkpoint/provenance changed')
                    print('REUSE_COMPLETE_E3_FT', seed, flush=True)
                    continue

                latest = directory/'latest.pt'
                if latest.exists():
                    require(args.resume,
                            f'FT{seed} is partial; rerun this fixed command with --resume')
                    from ..improvements.train import resume_updates
                    start_updates = resume_updates(directory, True)
                else:
                    # A resumed three-seed invocation may continue with later,
                    # not-yet-started seeds after recovering an earlier one.
                    start_updates = 0

                # Match the original per-seed fresh initialization rule.
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                student = Student(copy.deepcopy(teacher)).to(device)
                optimizer = ft_optimizer(student)
                dataset = CacheRows(cache_dir, contract, seed)
                schedule = ft_schedule(len(rows), EPOCHS, seed)
                update_state = dict(start_updates=start_updates, calls=0)

                def loss_fn(raw):
                    return objective(student, teacher, raw, device, attribute,
                                     update_state)

                def diagnostics(raw, bundle):
                    return dict(valid_triples=bundle['count'],
                        unique_supervised_slots=bundle['unique_slots'],
                        legal_L_slots=bundle['legal_L_concept_slots'],
                        valid_triple_fraction=bundle['valid_triple_fraction'],
                        unique_slot_fraction=bundle['unique_slot_fraction'],
                        component_gradient_audit=bundle.get(
                            'component_gradient_audit'),
                        loss_audit={name: float(value) for name, value in
                                    bundle['loss_audit'].items()})

                receipt = run(student, optimizer, None, dataset, schedule,
                    directory, identity, loss_fn, epochs=EPOCHS,
                    drop_last=False, device=device, resume=args.resume,
                    diagnostic_extra=diagnostics)
                require(receipt['optimizer_updates'] == UPDATES
                        and receipt['exposures'] == EXPOSURES,
                        f'FT{seed} budget changed')
                print('AWA2_E3_SEED_COMPLETE', seed,
                      'updates='+str(receipt['optimizer_updates']), flush=True)
                del student, optimizer, dataset
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

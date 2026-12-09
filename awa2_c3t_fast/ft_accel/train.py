"""Native proof or one predetermined seed's four arms; no performance pruning."""
import argparse


def main():
    import sys
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--seed-worker', type=int, choices=range(4))
    selected, remainder = selector.parse_known_args()
    sys.argv = [sys.argv[0]] + remainder
    from .resources import install as resources
    resources()
    # Numeric imports occur only inside the established TRAIN guard.
    from .. import train
    original_native = train.native

    def native(core, cache_dir, rows, c, p, device):
        from .execution import install, supported
        original_features = install()
        supported(core)
        base = original_native(core, cache_dir, rows, c, p, device)
        from .proof_exact import verify
        base['execution_equivalence'] = verify(core, cache_dir, c, device, original_features)
        return base

    if '--stage' in sys.argv and sys.argv[sys.argv.index('--stage')+1] == 'native':
        # Install the identity wrapper before original main binds its native receipt;
        # defer torch/model imports until guard.__enter__ has executed.
        from .. import runtime
        from .execution import extension_identity
        original_identity = runtime.identity
        def identity(args, out, stage, **extra):
            value = original_identity(args, out, stage, **extra)
            value['execution_extension'] = extension_identity()
            return value
        train.identity = identity
        train.native = native
        train.main()
        return
    if selected.seed_worker is None:
        raise SystemExit('train requires --seed-worker 0..3; workflow schedules all four')
    worker_main(selected.seed_worker)


def worker_main(seed):
    from ..common import output_dir, configure_paths, atomic_json, read_json, require, sha
    from ..runtime import arguments, cpu_gate, ft_initialization, load_inputs, bind, native_gate
    args = arguments(__doc__, ('train',)).parse_args()
    require(args.num_workers == 0, 'feature-cache FT uses no image decode/worker IPC')
    out = output_dir(args.run_dir)
    # Original configure_paths atomically writes one shared IPC receipt. Serialize
    # only that short setup operation; numerical seed workers remain concurrent.
    import fcntl
    (out/'runtime').mkdir(exist_ok=True)
    with (out/'runtime/WORKER_SETUP.lock').open('a') as setup_lock:
        fcntl.flock(setup_lock.fileno(), fcntl.LOCK_EX)
        configure_paths(out)
        fcntl.flock(setup_lock.fileno(), fcntl.LOCK_UN)
    from ..guard import guard_for
    with guard_for(out, 'ft_seed'+str(seed), stagea_run=args.stagea_run) as guard:
        from .execution import install, supported
        install()
        cpu_gate()
        ft_initialization(args, out)
        from ..common import owner_device
        device = owner_device(args.device, out, stagea_run=args.stagea_run)
        p, rows, c = load_inputs(guard)
        from ..cache import load_stagea, check_cache, cache_identity
        cache_dir, audit = check_cache(out, cache_identity(out, p))
        core, stagea_sha = load_stagea(p, c, device, args.stagea_run)
        supported(core)
        from ..runtime import identity
        ident = identity(args, out, 'finetune', epochs=20, batch_size=64, drop_last=False,
                         updates_per_model=9320, seeds=[0,1,2,3], arms=['B','C','D','M'],
                         StageA100_sha256=stagea_sha, cache_sha256=audit['sha256'])
        native_gate(out/'FT_NATIVE_PASS.json', ident)
        proof = read_json(out/'FT_NATIVE_PASS.json')['checks']['execution_equivalence']
        require(proof['status'] == 'PASS_FT_ORIGINAL_ARITHMETIC_AND_CHECKS', 'exact arithmetic proof required')
        import copy
        import os
        import random
        import numpy as np
        import torch
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) >= 8:
            os.sched_setaffinity(0, set(allowed[seed*2:seed*2+2]))
        from ..data import CacheRows, ft_schedule
        from ..models import Student, ft_optimizer, ft_loss
        from ..engine import run
        schedule = ft_schedule(len(rows), 20, seed)
        attribute = {k: torch.from_numpy(c[k]).to(device) for k in ('states','reliable')}
        core.eval().requires_grad_(False)
        for arm in 'BCDM':
            directory = out/f'finetune_seed{seed}'/arm
            directory.mkdir(parents=True, exist_ok=True)
            arm_identity = dict(ident, seed=seed, arm=arm)
            bind(directory, arm_identity)
            if (directory/'TRAINING_COMPLETE.json').exists():
                complete = read_json(directory/'TRAINING_COMPLETE.json')
                require(complete['identity'] == arm_identity and complete['optimizer_updates'] == 9320
                        and sha(directory/'final_epoch20.pt') == complete['checkpoint_sha256'],
                        'completed arm identity changed')
                continue
            partial = (directory/'latest.pt').exists()
            require(not partial or args.resume, 'partial arm requires explicit --resume')
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            student = Student(copy.deepcopy(core)).to(device)
            optimizer = ft_optimizer(student)
            dataset = CacheRows(cache_dir, c, seed)
            def objective(raw):
                return ft_loss(student, core, raw, device, attribute, arm)
            run(student, optimizer, None, dataset, schedule, directory, arm_identity, objective,
                epochs=20, drop_last=False, device=device, resume=partial and args.resume)
            del student, optimizer, dataset
        atomic_json(out/f'SEED{seed}_COMPLETE.json', dict(seed=seed, arms=list('BCDM'),
                    updates=4*9320, status='COMPLETE_FIXED_FOUR_ARMS', VAL_opened=False, TEST_opened=False))


if __name__ == '__main__':
    main()

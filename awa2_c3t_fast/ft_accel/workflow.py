"""Durable all16 workflow: native proof, four seed workers, sealed VAL, audit ZIP."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..common import ROOT, PACKAGE, atomic_json, read_json, require, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--stagea-run', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.run_dir.resolve()
    require(out.is_relative_to(PACKAGE/'runs') and out.is_dir(), 'prepare the isolated FT run first')
    lock = out/'WORKFLOW_OWNER.lock'
    if lock.exists():
        old = read_json(lock)
        try:
            os.kill(old['pid'], 0)
        except ProcessLookupError:
            require(args.resume, 'stale workflow owner requires --resume')
        else:
            raise RuntimeError('workflow already running: '+str(old['pid']))
    atomic_json(lock, dict(pid=os.getpid(), started_unix=time.time()))
    from .execution import extension_identity
    extension = extension_identity()
    atomic_json(out/'EXECUTION_EXTENSION.json', extension)
    snapshot = out/'execution_source'
    snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):
        target = snapshot/p.name
        if target.exists():
            require(target.read_bytes() == p.read_bytes(), 'execution source snapshot changed')
        else:
            target.write_bytes(p.read_bytes())
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1')
    shared = ['--device', args.device, '--num-workers', '0', '--run-dir', str(out),
              '--stagea-run', str(args.stagea_run.resolve())]
    children, streams = [], []

    def status(stage, **extra):
        atomic_json(out/'PIPELINE_STATUS.json', dict(stage=stage, owner_pid=os.getpid(),
            updated_unix=time.time(), execution_extension=extension, **extra))
        print('AWA2_PIPELINE', stage, extra, flush=True)

    def one(module, arguments, name):
        with (out/name).open('a' if args.resume else 'x') as stream:
            code = subprocess.call([sys.executable, '-B', '-m', module]+arguments,
                                   cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        require(code == 0, module+' failed; see '+name)

    try:
        status('WAIT_TRAIN_CACHE')
        while not (out/'cache/COMPLETE.json').exists():
            require(not (out/'BLOCKED.json').exists(), 'cache failed; preserve diagnostic artifacts')
            time.sleep(5)
        require(extension_identity() == extension, 'execution extension changed before native proof')
        status('NATIVE_NUMERICAL_AND_TIMING_PROOF')
        one('awa2_c3t_fast.ft_accel.train', ['--stage','native']+shared, 'native_console.log')
        proof = read_json(out/'FT_NATIVE_PASS.json')
        require(proof['checks']['execution_equivalence']['formal_optimizer_updates'] == 0,
                'native proof touched formal optimizer')
        for seed in range(4):
            stream = (out/f'FT{seed}_console.log').open('a' if args.resume else 'x')
            streams.append(stream)
            cmd = [sys.executable,'-B','-m','awa2_c3t_fast.ft_accel.train','--stage','train',
                   '--seed-worker',str(seed)] + shared + (['--resume'] if args.resume else [])
            children.append(subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT))
        status('TRAIN_ALL16', workers=[dict(seed=s,pid=p.pid) for s,p in enumerate(children)],
               planned_models=16, planned_updates=149120)
        last_status = 0.
        while any(p.poll() is None for p in children):
            require(all(p.poll() in (None,0) for p in children), 'seed worker failed; stopping cohort')
            if time.time()-last_status >= 30:
                complete = sum((out/f'finetune_seed{s}'/arm/'TRAINING_COMPLETE.json').exists()
                               for s in range(4) for arm in 'BCDM')
                status('TRAIN_ALL16', workers=[dict(seed=s,pid=p.pid,exit_code=p.poll())
                                              for s,p in enumerate(children)], completed_models=complete,
                       planned_models=16, planned_updates=149120)
                last_status = time.time()
            time.sleep(5)
        require(all(p.returncode == 0 for p in children), 'incomplete FT worker')
        require(extension_identity() == extension, 'execution extension changed during training')
        status('EVALUATE_ALL16_FIXED_FINAL_VAL')
        one('awa2_c3t_fast.ft_accel.evaluate', ['--stage','final-val']+shared, 'evaluation_console.log')
        status('PACKAGE_AUDIT')
        one('awa2_c3t_fast.audit', ['--stage','zip','--run-dir',str(out)], 'package_console.log')
        status('COMPLETE_ALL16_AND_FIXED_FINAL_VAL', completed_models=16,
               metrics=str(out/'evaluation/metrics_mean_sample_std.csv'), TEST_opened=False)
    except BaseException as error:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            if child.poll() is None:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
        status('STOPPED_REVIEW_FAILURE', error=repr(error), automatic_resume=False)
        raise
    finally:
        for stream in streams:
            stream.close()
        if lock.exists() and read_json(lock)['pid'] == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    main()

"""Fresh isolated cache/protocol copy; old experiment artifacts are read-only."""
import argparse
import shutil
from pathlib import Path

from ..common import (PACKAGE, PREPARED, atomic_json, configure_paths, read_json,
                      require, sha, source_identity)
from .protocol import DEFAULT_RUN, SOURCE_RUN, STAGEA, experiment_source, source_files


def validate_prepared(out, stagea_sha):
    ready = read_json(out/'PREPARED.json')
    require(ready['status'] == 'PREPARED_BCE_PROJECTION_FT0'
            and ready['experiment_source'] == experiment_source()
            and ready['StageA100_sha256'] == stagea_sha, 'projection source/StageA changed')
    for name, expected in ready['artifacts_sha256'].items():
        require(sha(out/name) == expected, 'prepared artifact changed: '+name)
    require(ready['TRAIN_sha256'] == sha(PREPARED/'TRAIN.csv') and
        ready['TRAIN_L_sha256'] == sha(PREPARED/'TRAIN_L_concepts.csv'), 'TRAIN permissions changed')
    return ready


def validate_ready(out, stagea_sha):
    ready = validate_prepared(out, stagea_sha)
    passed = read_json(out/'PROJECTION_READY.json')
    require(passed['status'] == 'PASS_BCE_PROJECTION_FT0_READY'
            and passed['experiment_source'] == experiment_source()
            and passed['prepared_sha256'] == sha(out/'PREPARED.json')
            and passed['CPU_smoke_sha256'] == sha(out/'CPU_SMOKE_PASS.json')
            and passed['CPU_preflight_sha256'] == sha(out/'CPU_PREFLIGHT.json')
            and passed['formal_optimizer_updates'] == 0 and not passed['GPU_used'],
            'matching projection CPU preparation PASS required')
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=SOURCE_RUN)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    source, out = args.source_run.resolve(), args.run_dir.resolve()
    require(source.is_relative_to(PACKAGE/'runs') and out.is_relative_to(PACKAGE/'runs')
            and out != source, 'separate isolated AwA2 source and destination required')
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    if (out/'PREPARED.json').exists():
        validate_prepared(out, selected['sha256'])
        print('REUSE_BCE_PROJECTION_PREPARATION', flush=True)
        return
    require(not out.exists(), 'preparation requires a fresh destination; preserve all old artifacts')
    configure_paths(out)
    from ..guard import guard_for
    with guard_for(out, 'projection_prepare', extra=source_files(source), stagea_run=args.stagea_run) as guard:
        from ..resampling.prepare import validate_ready as validate_source
        # Source validator needs exactly its own already-sealed sampling receipts.
        for path in (source/'sampling').iterdir():
            if path.is_file():
                guard.allowed.add(path.resolve())
        old = validate_source(source, selected['sha256'])
        entry = read_json(source/'ENTRY_CPU_CHECK.json')
        require(entry['status'] == 'PASS_GUARDED_RESAMPLING_CPU_ENTRY'
                and entry['optimizer_updates'] == 0, 'source FT0 initialization audit missing')
        control_hashes = {}
        for path in source_files(source):
            control_hashes[str(path.relative_to(source))] = sha(path)
        for arm in ('S-C', 'S-E3'):
            d = source/'finetune_seed0'/arm
            receipt = read_json(d/'TRAINING_COMPLETE.json')
            require(receipt['epoch'] == 20 and receipt['optimizer_updates'] == 9320
                and receipt['exposures'] == 595460 and not receipt['TEST_opened']
                and receipt['identity']['initial_model_sha256'] == entry['initial_model_sha256']
                and receipt['identity']['source'] == source_identity()
                and receipt['identity']['settings'] == dict(num_workers=0,
                    persistent_workers=True, pin_memory=True, prefetch_factor=2,
                    diagnostic_every=100, checkpoint_every=500)
                and sha(d/'final_epoch20.pt') == receipt['checkpoint_sha256'], 'old fixed control changed')
        paths = ['INPUTS_READY.json', 'TRAIN_file_stats.json', 'environment.json',
            'sampling/schedule_FT0.npy', 'cache/COMPLETE.json',
            'cache/pool.npy', 'cache/dino.npy', 'cache/view_receipts.json']
        for name in paths:
            target = out/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/name, target)
            require(sha(target) == control_hashes[name], 'copied cache/config differs')
        guard.clean()
        atomic_json(out/'PREPARED.json', dict(status='PREPARED_BCE_PROJECTION_FT0',
            experiment_source=experiment_source(), source_run=str(source),
            StageA100_sha256=selected['sha256'], initial_model_sha256=entry['initial_model_sha256'],
            schedule_sha256=sha(out/'sampling/schedule_FT0.npy'),
            artifacts_sha256={name: sha(out/name) for name in paths},
            control_sha256=control_hashes, TRAIN_sha256=sha(PREPARED/'TRAIN.csv'),
            TRAIN_L_sha256=sha(PREPARED/'TRAIN_L_concepts.csv'),
            allowed_seeds=[0], arms=['P', 'N'], GPU_used=False, formal_optimizer_updates=0,
            VAL_opened=False, TEST_opened=False))
        print('PREPARED_BCE_PROJECTION_FT0', out, flush=True)


if __name__ == '__main__':
    main()

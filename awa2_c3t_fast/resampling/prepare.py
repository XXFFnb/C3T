"""CPU-only immutable preparation of the paired FT0 resampling run."""
import argparse
import shutil
from pathlib import Path

from ..common import PACKAGE, PREPARED, atomic_json, read_json, require, sha
from .protocol import (ARMS, AUDIT_DIR, BASELINE, DEFAULT_RUN, NAME, STAGEA,
                       experiment_source)


def validate_ready(out, stagea_sha):
    ready = read_json(out/'RESAMPLING_READY.json')
    require(ready['status'] == 'PASS_PAIRED_FT0_RESAMPLING_READY'
            and ready['experiment_source'] == experiment_source()
            and ready['StageA100_sha256'] == stagea_sha
            and ready['allowed_seeds'] == [0] and ready['arms'] == list(ARMS),
            'resampling preparation/source/StageA mismatch')
    for name, expected in ready['artifacts_sha256'].items():
        require(sha(out/name) == expected, 'prepared resampling artifact changed: '+name)
    require(ready['train_sha256'] == sha(PREPARED/'TRAIN.csv')
            and ready['train_l_sha256'] == sha(PREPARED/'TRAIN_L_concepts.csv'),
            'TRAIN/L150 identities changed')
    audit = read_json(out/'sampling/FEASIBILITY_COMPLETE.json')
    require(audit['status'] == 'PASS_CPU_TRAIN_L_RESAMPLING_FEASIBILITY'
            and audit['protocol'] == NAME and audit['stagea_sha256'] == stagea_sha,
            'CPU feasibility PASS is required')
    smoke = read_json(out/'sampling/CPU_SMOKE_PASS.json')
    require(smoke['status'] == 'PASS_RESAMPLING_CPU_SMOKE'
            and smoke['experiment_source'] == experiment_source()
            and not smoke['GPU_used'] and not smoke['formal_training_run'],
            'matching synthetic CPU smoke PASS is required')
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=BASELINE)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    source, out = args.source_run.resolve(), args.run_dir.resolve()
    require(source.is_relative_to(PACKAGE/'runs') and out.is_relative_to(PACKAGE/'runs')
            and source != out, 'source and destination must be separate AwA2 runs')
    from ..lineage import completed_stagea
    from ..runtime import prepared_identity
    selected = completed_stagea(args.stagea_run)
    if (out/'RESAMPLING_READY.json').exists():
        validate_ready(out, selected['sha256'])
        print('REUSE_COMPLETE_RESAMPLING_PREPARATION', out, flush=True)
        return
    require(not out.exists(), 'prepare requires a fresh directory; existing runs are preserved')
    audit = read_json(AUDIT_DIR/'FEASIBILITY_COMPLETE.json')
    require(audit['status'] == 'PASS_CPU_TRAIN_L_RESAMPLING_FEASIBILITY'
            and audit['protocol'] == NAME and audit['stagea_sha256'] == selected['sha256'],
            'CPU feasibility must pass before preparation')
    for name, expected in audit['analysis_source_sha256'].items():
        require(sha(Path(__file__).with_name(name)) == expected, 'feasibility analysis code changed')
    for name, expected in audit['per_seed'][0]['artifacts_sha256'].items():
        require(sha(AUDIT_DIR/'FT0'/name) == expected, 'audited FT0 sampling artifact changed')
    smoke = read_json(AUDIT_DIR/'CPU_SMOKE_PASS.json')
    require(smoke['status'] == 'PASS_RESAMPLING_CPU_SMOKE'
            and smoke['experiment_source'] == experiment_source(), 'current CPU smoke must pass')
    prepared_identity(source)
    require(read_json(source/'INPUTS_READY.json')['selected_StageA']['sha256'] == selected['sha256'],
            'source TRAIN cache belongs to a different StageA')
    from ..common import source_identity
    cache = source/'cache'
    receipt = read_json(cache/'COMPLETE.json')
    require(receipt['status'] == 'COMPLETE_TWO_ACTUAL_FT_VIEWS'
            and receipt['identity']['source'] == source_identity()
            and receipt['identity']['input_sha256'] == sha(source/'INPUTS_READY.json')
            and receipt['identity']['precision'] == 'FP32_no_AMP_no_TF32'
            and receipt['image_count'] == 29773 and receipt['views_per_image'] == 2
            and receipt['optimizer_updates'] == 0
            and not receipt['VAL_opened'] and not receipt['TEST_opened'], 'invalid TRAIN cache')
    for name, expected in receipt['sha256'].items():
        require(sha(cache/name) == expected, 'source TRAIN cache changed: '+name)
    out.mkdir(parents=True)
    (out/'cache').mkdir()
    (out/'sampling').mkdir()
    for name in ('INPUTS_READY.json', 'TRAIN_file_stats.json', 'environment.json'):
        shutil.copyfile(source/name, out/name)
    for name in ('COMPLETE.json', *receipt['sha256']):
        shutil.copyfile(cache/name, out/'cache'/name)
        require(sha(cache/name) == sha(out/'cache'/name), 'copied TRAIN cache differs')
    for source_path, name in (
        (AUDIT_DIR/'FEASIBILITY_COMPLETE.json', 'FEASIBILITY_COMPLETE.json'),
        (AUDIT_DIR/'CPU_SMOKE_PASS.json', 'CPU_SMOKE_PASS.json'),
        (AUDIT_DIR/'FT0/schedule.npy', 'schedule_FT0.npy'),
        (AUDIT_DIR/'FT0/replacements.csv', 'replacements_FT0.csv'),
        (AUDIT_DIR/'FT0/image_exposures.csv', 'image_exposures_FT0.csv')):
        shutil.copyfile(source_path, out/'sampling'/name)
    prepared_identity(out)
    from awa2_c3t_generalization.prepare_v2 import approved_protocol
    from ..cache import cache_identity, check_cache
    check_cache(out, cache_identity(out, approved_protocol()))
    files = ['sampling/'+p.name for p in sorted((out/'sampling').iterdir())]
    atomic_json(out/'RESAMPLING_READY.json', dict(status='PASS_PAIRED_FT0_RESAMPLING_READY',
        source_run=str(source), StageA100_sha256=selected['sha256'], arms=list(ARMS),
        protocol=NAME, allowed_seeds=[0], train_sha256=audit['train_sha256'],
        train_l_sha256=audit['train_l_sha256'], experiment_source=experiment_source(),
        artifacts_sha256={name: sha(out/name) for name in files},
        cache_sha256=receipt['sha256'], GPU_used=False, optimizer_updates=0,
        VAL_opened=False, TEST_opened=False, old_results_modified=False))
    validate_ready(out, selected['sha256'])
    print('PAIRED_FT0_RESAMPLING_READY', out, 'optimizer_updates=0', flush=True)


if __name__ == '__main__':
    main()

"""CPU-only verified reuse of the completed AwA2 TRAIN feature cache."""
import argparse
import shutil
from pathlib import Path

from ..common import PACKAGE, atomic_json, read_json, require, sha
from ..runtime import prepared_identity, source_identity
from ..lineage import completed_stagea


def improvement_source():
    return {str(path.relative_to(PACKAGE.parent)) : sha(path)
            for path in sorted(Path(__file__).parent.glob('*.py'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path,
                        default=PACKAGE/'runs/full_experiment_v14')
    parser.add_argument('--run-dir', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_improvements_ft0')
    parser.add_argument('--stagea-run', type=Path,
                        default=PACKAGE/'runs/stagea_crop_first_v10')
    args = parser.parse_args()
    source, out = args.source_run.resolve(), args.run_dir.resolve()
    require(source.is_relative_to(PACKAGE/'runs') and out.is_relative_to(PACKAGE/'runs')
            and source != out, 'source and destination must be isolated AwA2 runs')
    require(not out.exists(), 'destination must be new; existing runs are never overwritten')

    selected = completed_stagea(args.stagea_run)
    source_ready = read_json(source/'INPUTS_READY.json')
    require(source_ready['selected_StageA']['sha256'] == selected['sha256']
            and Path(source_ready['selected_StageA']['run']).resolve() == Path(selected['run']).resolve(),
            'source run uses a different StageA checkpoint')
    prepared_identity(source)

    cache = source/'cache'
    receipt = read_json(cache/'COMPLETE.json')
    require(receipt['status'] == 'COMPLETE_TWO_ACTUAL_FT_VIEWS'
            and receipt['identity']['source'] == source_identity()
            and receipt['identity']['input_sha256'] == sha(source/'INPUTS_READY.json')
            and receipt['identity']['precision'] == 'FP32_no_AMP_no_TF32'
            and receipt['image_count'] == 29773 and receipt['views_per_image'] == 2
            and receipt['optimizer_updates'] == 0
            and not receipt['VAL_opened'] and not receipt['TEST_opened'],
            'only the complete, fixed-protocol TRAIN cache may be reused')
    for name, expected in receipt['sha256'].items():
        require(sha(cache/name) == expected, 'source TRAIN cache hash changed: '+name)

    out.mkdir(parents=True)
    (out/'cache').mkdir()
    for name in ('INPUTS_READY.json', 'TRAIN_file_stats.json', 'environment.json'):
        shutil.copyfile(source/name, out/name)
    for name in ('COMPLETE.json', *receipt['sha256']):
        shutil.copyfile(cache/name, out/'cache'/name)
        require(sha(cache/name) == sha(out/'cache'/name), 'copied cache bytes differ: '+name)

    prepared_identity(out)
    from awa2_c3t_generalization.prepare_v2 import approved_protocol
    from ..cache import cache_identity, check_cache
    expected_identity = cache_identity(out, approved_protocol())
    verified_path, verified_receipt = check_cache(out, expected_identity)
    atomic_json(out/'IMPROVEMENT_CACHE_REUSE.json', dict(
        status='PASS_VERIFIED_TRAIN_CACHE_REUSE', source_run=str(source),
        selected_StageA_sha256=selected['sha256'],
        input_sha256=sha(out/'INPUTS_READY.json'), cache_sha256=verified_receipt['sha256'],
        copied_files=['INPUTS_READY.json', 'TRAIN_file_stats.json', 'environment.json',
                      'cache/COMPLETE.json', 'cache/pool.npy', 'cache/dino.npy',
                      'cache/view_receipts.json'],
        source_formal_results_modified=False, VAL_opened=False, TEST_opened=False,
        optimizer_updates=0, improvement_source=improvement_source()))
    print('AWA2_IMPROVEMENT_CACHE_READY', verified_path, 'optimizer_updates=0', flush=True)


if __name__ == '__main__':
    main()

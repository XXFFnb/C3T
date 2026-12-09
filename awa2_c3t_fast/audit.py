"""Read small receipts, inspect atomic checkpoint metadata, package owner artifacts; no inference."""
import argparse
import time
import zipfile
from .common import *


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('status','checkpoint','zip'),required=True)
    parser.add_argument('--run-dir',type=Path,default=PACKAGE/'runs/fp32_v1')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--include-checkpoints',action='store_true')
    args = parser.parse_args()
    protected = protected_identity()
    if args.stage == 'status':
        result = dict(original_pinned_sources_unchanged=True,original_GPU_job_attached=False,
                      original_StageA_complete=(LIVE/'stagea/TRAINING_COMPLETE.json').exists(),
                      CPU_report_current=False, formal_GPU_checks='PENDING_OWNER')
        report = PACKAGE/'checks/CPU_REPORT.json'
        if report.exists():
            value = read_json(report)
            result['CPU_report_current'] = value.get('source') == source_identity()
            result['CPU_status'] = value.get('status')
        result['completed_FT_arms'] = sum((args.run_dir/f'finetune_seed{s}'/a/'TRAINING_COMPLETE.json').exists()
                                        for s in range(4) for a in ('B','C','D','M'))
        print(json.dumps(result,indent=2))
        return
    if args.stage == 'checkpoint':
        require(args.checkpoint is not None,'specify --checkpoint')
        path = args.checkpoint.resolve()
        require(path.is_relative_to(PACKAGE/'runs'),'inspect new-package checkpoints only')
        if path.name == 'latest.pt':
            pointer = read_json(path)
            require(Path(pointer['file']).name == pointer['file'],'invalid pointer path')
            path = path.parent/pointer['file']
            require(sha(path) == pointer['sha256'],'pointer target hash mismatch')
        meta = read_json(path.with_suffix('.json'))
        require(sha(path) == meta['sha256'],'checkpoint hash mismatch')
        print(json.dumps(dict(path=str(path),verified_sha256=meta['sha256'],sampler=meta['sampler'],
                             optimizer_updates=meta['optimizer_updates']),indent=2))
        return
    out = output_dir(args.run_dir)
    artifacts = out/'artifacts'
    artifacts.mkdir(exist_ok=True)
    target = artifacts/('awa2_fast_audit_'+str(time.time_ns())+'.zip')
    files = [*PACKAGE.glob('*.py'),*PACKAGE.glob('*.md'),PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json',
             PACKAGE/'ORIGINAL_PROTECTION_AFTER.json']
    files.extend([PACKAGE/'checks/CPU_REPORT.json',PACKAGE/'checks/STATIC_AND_LIVE_PROTECTION.json'])
    for path in out.rglob('*'):
        if not path.is_file() or 'runtime' in path.relative_to(out).parts or artifacts in path.parents:
            continue
        if path.suffix in ('.json','.csv','.jsonl') or (args.include_checkpoints and path.suffix == '.pt'):
            files.append(path)
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if path.is_file():
                archive.write(path,path.relative_to(ROOT).as_posix())
    atomic_json(target.with_suffix('.json'),dict(zip_sha256=sha(target),
        includes_checkpoints=args.include_checkpoints,includes_feature_tensors=False,
        source=source_identity(),protected=protected,
        metrics_generated=(out/'evaluation/COMPLETE.json').exists(),performance_results='only owner-created receipts if present'))
    print('AWA2_FAST_AUDIT_ZIP',target)


if __name__ == '__main__':
    main()

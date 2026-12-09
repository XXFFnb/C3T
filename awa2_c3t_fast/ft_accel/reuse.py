"""Reuse a complete verified TRAIN cache after a disposable FT proof rejection."""
import argparse
import shutil
from pathlib import Path
from ..common import PACKAGE, read_json, require, sha, source_identity, atomic_json
from ..runtime import prepared_identity
from ..lineage import completed_stagea


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--stagea-run',type=Path,required=True)
    args=parser.parse_args()
    source,out=args.source_run.resolve(),args.run_dir.resolve()
    require(source.is_relative_to(PACKAGE/'runs') and out.is_relative_to(PACKAGE/'runs') and source!=out,
            'reuse only isolated runs')
    require(not out.exists(),'new destination required; retain failed run intact')
    selected=completed_stagea(args.stagea_run)
    prepared_identity(source)
    inputs=read_json(source/'INPUTS_READY.json')
    require(inputs['selected_StageA']['sha256']==selected['sha256'],'StageA source mismatch')
    receipt=read_json(source/'cache/COMPLETE.json')
    require(receipt['status']=='COMPLETE_TWO_ACTUAL_FT_VIEWS'
            and receipt['identity']['source']==source_identity()
            and receipt['identity']['input_sha256']==sha(source/'INPUTS_READY.json')
            and receipt['optimizer_updates']==0 and receipt['image_count']==29773
            and receipt['views_per_image']==2 and not receipt['VAL_opened'] and not receipt['TEST_opened'],
            'only a complete unchanged TRAIN feature cache may be reused')
    require(not any(source.glob('finetune_seed*/*/latest.pt')),'source already has formal FT progress')
    for name,pin in receipt['sha256'].items():
        require(sha(source/'cache'/name)==pin,'cached bytes changed: '+name)
    out.mkdir()
    (out/'cache').mkdir()
    for name in ('INPUTS_READY.json','TRAIN_file_stats.json','environment.json'):
        shutil.copyfile(source/name,out/name)
    for name in ('COMPLETE.json',*receipt['sha256']):
        shutil.copyfile(source/'cache'/name,out/'cache'/name)
        require(sha(source/'cache'/name)==sha(out/'cache'/name),'cache copy differs')
    prepared_identity(out)
    atomic_json(out/'INPUT_REUSE_AUDIT.json',dict(source=str(source),selected_StageA=selected['sha256'],
        input_sha256=sha(out/'INPUTS_READY.json'),cache_sha256=receipt['sha256'],
        reason='complete original-arithmetic cache retained; reject disposable FT batching proof, preserve source run',
        formal_source_FT_updates=0,images_rehashed=False,all_copied_bytes_verified=True,
        VAL_opened=False,TEST_opened=False))
    print('REUSE_VERIFIED_COMPLETE_TRAIN_CACHE',out,flush=True)


if __name__=='__main__':main()

"""Owner CPU only: hash TRAIN once; fresh StageA has no historical checkpoint dependency."""
import argparse
from .common import *


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default=PACKAGE/'runs/fp32_v1')
    parser.add_argument('--fresh-stagea',action='store_true',help='Audit only TRAIN/KNN for a new StageA100')
    parser.add_argument('--stagea-run',type=Path,help='Completed fast StageA100 for the FT pipeline')
    args = parser.parse_args()
    from .lineage import completed_stagea
    if not args.fresh_stagea:
        completed_stagea(args.stagea_run)
    require(not (args.fresh_stagea and args.stagea_run), 'choose fresh StageA or a completed FT initialization')
    out = output_dir(args.run_dir)
    configure_paths(out)
    from .guard import guard_for
    with guard_for(out, 'prepare',stagea_run=args.stagea_run) as guard:
        from .runtime import load_inputs, prepared_identity
        p, rows, c = load_inputs(guard)
        if (out/'INPUTS_READY.json').exists():
            prepared_identity(out)
            require(read_json(out/'INPUTS_READY.json').get('scope') == (
                'FRESH_STAGEA_TRAIN_ONLY' if args.fresh_stagea else 'COMPLETED_STAGEA_FT_PIPELINE'), 'input scope mismatch')
            print('REUSE_ONCE_TRAIN_HASH_PASS no image rehash; immutable data required')
            return
        stats = []
        for i, row in enumerate(rows, 1):
            path = Path(row['path'])
            before = path.stat()
            require(sha(path) == row['file_sha256'], 'TRAIN raw hash mismatch: '+row['image_id'])
            after = path.stat()
            require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns), 'image changed during audit')
            stats.append(dict(path=str(path), stat=[after.st_size,after.st_mtime_ns]))
            if i % 2000 == 0:
                print('ONCE_TRAIN_HASH', i, '/', len(rows), flush=True)
        from awa2_c3t_generalization.stagea import load_knn
        _, knn = load_knn(LIVE, c)
        selected = None if args.fresh_stagea else completed_stagea(args.stagea_run)
        atomic_json(out/'TRAIN_file_stats.json', stats)
        atomic_json(out/'INPUTS_READY.json', dict(status='PASS_ONCE_TRAIN_IDENTITIES', protected=protected_identity(),
            TRAIN_stats_sha256=sha(out/'TRAIN_file_stats.json'), KNN_sha256=knn['cache_sha256'],
            scope='FRESH_STAGEA_TRAIN_ONLY' if args.fresh_stagea else 'COMPLETED_STAGEA_FT_PIPELINE',
            selected_StageA=selected, TRAIN_count=len(rows), L_count=int(c['legal'].sum()),
            split_duplicate_audit='existing v2 all-raw file and decoded-pixel audit, bound by protected data_PASS',
            read_VAL_TEST_images=False, read_VAL_TEST_attributes=False, optimizer_updates=0))
        print('AWA2_FAST_INPUTS_READY hash once; existing duplicate audit preserved; immutable data required')


if __name__ == '__main__':
    main()

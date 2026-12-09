"""CPU plan now; owner-only migrate after the source has stopped. No GPU use."""
import argparse
import shutil
import time
from .common import *


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('plan','migrate','verify-complete','zip'),required=True)
    parser.add_argument('--source-run',type=Path,default=SOURCE)
    parser.add_argument('--run-dir',type=Path,default=TARGET)
    parser.add_argument('--num-workers',type=int,choices=(4,),default=4)
    parser.add_argument('--owner-source-stopped',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU migration requires CUDA_VISIBLE_DEVICES empty')
    source=args.source_run.resolve();out=output_dir(args.run_dir)
    require(source!=out, 'new independent destination required')
    cpu_gate()
    if args.stage=='verify-complete':
        ident=target_identity(out)
        from ..lineage import completed_stagea
        completed_stagea(out)
        print('LOADER_SWITCH_STAGEA100_COMPLETE_VERIFIED; all16 FT may use --stagea-run',out)
        return
    if args.stage=='zip':
        import zipfile
        archive=out/('loader_transition_audit_'+str(time.time_ns())+'.zip')
        files=list(PACKAGE.glob('*.py'))+list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[CPU_REPORT]
        for base in set((out,TARGET)):
            if base.exists():
                files.extend(p for p in base.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.jsonl')
                    and 'runtime' not in p.relative_to(base).parts)
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(set(files)): z.write(path,path.relative_to(ROOT))
        print('LOADER_SWITCH_AUDIT_ZIP',archive)
        return
    old=source_identity_checked(source)
    if args.stage=='plan':
        require(not (out/'PLAN.json').exists(), 'plan already exists; do not overwrite')
        pointer=read_json(source/'stagea/latest.pt')
        meta=read_json(source/'stagea'/Path(pointer['file']).with_suffix('.json'))
        value=dict(status='PLAN_ONLY_NOT_NATIVE_OR_TRAINING_READY',source_run=str(source),
            source_identity=old,execution_source=code_identity(),workers=args.num_workers,
            durable_updates_at_plan=meta['optimizer_updates'],source_remains_running=True,
            optimizer_updates=0,TEST_opened=False,VAL_opened=False)
        atomic_json(out/'PLAN.json',value)
        print('LOADER_SWITCH_PLAN_ONLY',out/'PLAN.json','saved_updates',meta['optimizer_updates'])
        return
    plan=read_json(out/'PLAN.json')
    require(plan['source_run']==str(source) and plan['source_identity']==old
            and plan['execution_source']==code_identity() and plan['workers']==args.num_workers,'plan changed')
    source_pid=source_stopped(source,args.owner_source_stopped)
    require(not (out/'stagea').exists(), 'migration already started; preserve it, do not overwrite')
    pointer=read_json(source/'stagea/latest.pt')
    require(Path(pointer['file']).name==pointer['file'], 'invalid source pointer')
    binary=source/'stagea'/pointer['file'];sidecar=binary.with_suffix('.json')
    require(sha(binary)==pointer['sha256']==read_json(sidecar)['sha256'], 'source checkpoint hash mismatch')
    configure_paths(out)
    from ..guard import guard_for
    extras=[CPU_REPORT,source/'INPUTS_READY.json',source/'TRAIN_file_stats.json',
        source/'stagea/schedule.npy',binary,sidecar,source/'stagea/latest.pt']
    with guard_for(out,'loader_checkpoint_migration',extra=extras):
        import torch
        import numpy as np
        require(not torch.cuda.is_initialized(), 'migration initialized CUDA')
        original=out/'SOURCE_CHECKPOINT_UNCHANGED.pt'
        shutil.copyfile(binary,original)
        require(sha(original)==pointer['sha256'], 'copied source checkpoint changed')
        payload=torch.load(original,map_location='cpu',weights_only=True)
        require(payload['identity']==old and payload['format']=='AWA2_FAST_FULL_STATE_V1'
                and payload['precision']=='FP32' and payload['AMP'] is False,'source payload protocol changed')
        progress=payload['progress'];sampler=payload['sampler'];updates=progress['updates']
        require(0<updates<46500 and int(progress['exposure'].sum())==updates*64,'source update/exposure budget invalid')
        require(updates==(sampler['epoch']-1)*465+sampler['next_batch'],'source cursor/update mismatch')
        schedule=np.load(source/'stagea/schedule.npy',allow_pickle=False)
        import hashlib
        require(hashlib.sha256(schedule.tobytes()).hexdigest()==sampler['schedule_sha256'],'source schedule changed')
        for name in ('INPUTS_READY.json','TRAIN_file_stats.json'):
            shutil.copyfile(source/name,out/name)
            require(sha(source/name)==sha(out/name),'source input receipt changed')
        from ..runtime import prepared_identity
        require(prepared_identity(out)==old['input_sha256'],'migrated TRAIN identity changed')
        lineage=dict(source_run=str(source),source_identity_sha256=digest(old),
            source_checkpoint_sha256=pointer['sha256'],source_optimizer_updates=updates,
            source_sampler=sampler,source_pid_confirmed_absent=source_pid,
            execution_source=code_identity(),CPU_report_sha256=sha(CPU_REPORT),
            only_runtime_change='num_workers:2 -> '+str(args.num_workers),
            all_model_optimizer_scheduler_RNG_exposure_and_cursor_values_preserved=True)
        ident=transitioned_identity(old,args.num_workers,lineage)
        directory=out/'stagea';directory.mkdir()
        atomic_json(directory/'IDENTITY.json',ident)
        np.save(directory/'schedule.npy',schedule,allow_pickle=False)
        destination=directory/f'committed_{updates:08d}.pt'
        write_rebound_checkpoint(destination,payload,ident)
        restored=torch.load(destination,map_location='cpu',weights_only=True)
        from ..preflight import assert_tree_equal
        for key in payload:
            if key!='identity': assert_tree_equal(payload[key],restored[key])
        atomic_json(directory/'epoch_curves.json',progress['epoch_rows'])
        import csv
        with (directory/'diagnostics.csv').open('x',newline='') as stream:
            csv.writer(stream).writerow(['epoch','batch','updates','loss_terms','gradient_norms','extra'])
        atomic_json(directory/'LOG_LINEAGE.json',dict(previous_diagnostics=str(source/'stagea/diagnostics.csv'),
            previous_log_valid_through_update=updates,new_log_contains_only_post_migration_updates=True))
        atomic_json(out/'MIGRATION_COMPLETE.json',dict(status='PASS_FULL_STATE_LOADER_MIGRATION_NOT_GPU_NATIVE',
            identity=ident,source_checkpoint_sha256=pointer['sha256'],target_checkpoint_sha256=sha(destination),
            preserved_updates=updates,optimizer_updates_executed=0,CUDA_initialized=False,
            fresh_owner_native_required=True,source_run_untouched=True,created_at_unix=time.time()))
        require(read_json(source/'stagea/latest.pt')==pointer,'source resumed during migration; STOP')
    print('LOADER_CHECKPOINT_MIGRATION_PASS saved_updates',updates,'target_workers',args.num_workers,'GPU_NATIVE_PENDING_OWNER')


if __name__=='__main__':
    main()

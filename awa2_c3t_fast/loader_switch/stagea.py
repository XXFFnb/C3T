"""Owner GPU native/timing gate and full-budget resume after loader-only migration."""
import statistics
from .common import *


def main():
    from ..runtime import arguments,settings,load_inputs,native_gate,failure
    parser=arguments(__doc__,('native','train'))
    parser.set_defaults(num_workers=4)
    parser.add_argument('--owner-confirm-exclusive',action='store_true')
    args=parser.parse_args()
    require(args.stagea_run is None, 'this entry only resumes the migrated StageA')
    out=output_dir(args.run_dir);configure_paths(out)
    from ..guard import guard_for,worker_spec
    try:
        with guard_for(out,'loader_switch_'+args.stage,extra=[CPU_REPORT]) as guard:
            ident=target_identity(out)
            require(settings(args)==ident['settings'], 'target actual loader settings differ from migration identity')
            require(read_json(out/'MIGRATION_COMPLETE.json')['identity']==ident,'full-state migration required')
            from awa2_c3t_generalization.stagea_runtime import owner_device,tensor_digest,array_digest
            device=owner_device(args.device,out)
            require(read_json(out/'environment.json')==ident['environment'],'GPU/software/FP32 environment changed')
            p,rows,c=load_inputs(guard)
            from awa2_c3t_generalization.stagea import load_knn,optimizer_settings
            from awa2_c3t_generalization.stagea_model import fresh_model
            from ..models import use_single_pass,stagea_loss
            from ..data import StageAImages,CommittedSampler,loader_for,schedule_for,to_device
            from .. import checkpoint
            import torch
            import numpy as np
            model,initial=fresh_model(p,c['stagea_concept_weights'],device)
            require(initial==ident['initial_state_sha256'],'original StageA0 initialization changed')
            arrays,_=load_knn(LIVE,c)
            dataset=StageAImages(rows,c,arrays);dataset.guard_spec=worker_spec(guard)
            directory=out/'stagea'
            if args.stage=='native':
                require(args.owner_confirm_exclusive,'owner must confirm source stopped and GPU exclusive for timing')
                import copy
                from torch.utils.data import default_collate
                pointer=read_json(directory/'latest.pt')
                path=directory/pointer['file']
                require(sha(path)==pointer['sha256'],'migrated checkpoint changed')
                payload=torch.load(path,map_location='cpu',weights_only=True)
                require(payload['identity']==ident,'migrated identity changed')
                model.load_state_dict(payload['model'],strict=True)
                checkpoint.restore_rng(payload['rng'])
                before=tensor_digest(model.state_dict())
                fast=use_single_pass(copy.deepcopy(model))
                chosen=np.r_[np.flatnonzero(c['legal'])[:32],np.flatnonzero(~c['legal'])[:32]]
                raw=default_collate([dataset[(1,int(i))] for i in chosen])
                from ..stagea import compare
                checks=compare(model,fast,to_device(raw,device))
                del model,raw
                # Same actual TRAIN views, current checkpoint state and forward/
                # backward/finite checks for both worker counts; no optimizer.step.
                from ..benchmark_only import run_e2e
                schedule=schedule_for(len(rows),1,0)[:,:23*64]
                rng=checkpoint.rng_state();results={}
                for workers in (2,args.num_workers):
                    checkpoint.restore_rng(rng)
                    sampler=CommittedSampler(schedule)
                    options=dict(ident['settings'],num_workers=workers)
                    loader=loader_for(dataset,sampler,options,torch.Generator().manual_seed(1))
                    results[str(workers)]=run_e2e(fast,loader,sampler,device,warmup=3,batches=20,
                        max_seconds=180,diagnostic_every=ident['settings']['diagnostic_every'])
                    del loader
                    require(results[str(workers)]['completed_measured_batches']==20,'incomplete timing probe')
                old,new=results['2'],results[str(args.num_workers)]
                require(old['consumed_TRAIN_indices']==new['consumed_TRAIN_indices'],'timing input order changed')
                old_mean=statistics.mean(old['measured_batch_seconds'])
                new_mean=statistics.mean(new['measured_batch_seconds'])
                saving=(46500-payload['progress']['updates'])*(old_mean-new_mean)
                enough=new_mean<=.9*old_mean and saving>=600
                atomic_json(out/'LOADER_TIMING.json',dict(results=results,baseline_mean=old_mean,target_mean=new_mean,
                    remaining_updates=46500-payload['progress']['updates'],estimated_compute_saving_seconds=saving,
                    owner_declared_exclusive=True,exclusivity_independently_verified=False,
                    require_at_least_10_percent_and_600_seconds_saving=True,approve_workers=enough,
                    optimizer_updates=0,VAL_opened=False,TEST_opened=False))
                require(tensor_digest(fast.state_dict())==before,'zero-update native modified model/BN')
                require(enough,'worker increase did not save enough time; keep target stopped and resume original2-worker run')
                receipt=dict(status='PASS_FAST_STAGEA_NATIVE',identity=ident,optimizer_updates=0,
                    checks=dict(checks,loader_timing_sha256=sha(out/'LOADER_TIMING.json')),
                    VAL_opened=False,TEST_opened=False)
            else:
                require(args.resume,'loader switch must explicitly resume, never initialize a fresh StageA')
                native_gate(out/'STAGEA_NATIVE_PASS.json',ident)
                require(not (directory/'TRAINING_COMPLETE.json').exists(),'StageA100 already complete')
                model=use_single_pass(model)
                optimizer,scheduler=optimizer_settings(model)
                schedule=schedule_for(len(rows),100,0)
                def objective(raw):
                    loss,terms=stagea_loss(model,to_device(raw,device))
                    return loss,terms,None
                def diagnostics(raw,bundle):
                    return dict(augmented_pixels_sha256=array_digest(raw[0].numpy()),view_seed_sha256=array_digest(raw[7].numpy()))
                from ..engine import run
                run(model,optimizer,scheduler,dataset,schedule,directory,ident,objective,epochs=100,
                    drop_last=True,device=device,resume=True,diagnostic_extra=diagnostics)
            require(protected_identity()==read_json(PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json'),'original files changed')
        if args.stage=='native':
            atomic_json(out/'STAGEA_NATIVE_PASS.json',receipt)
            print('LOADER_SWITCH_NATIVE_AND_TIMING_PASS optimizer_updates=0; actual_workers',args.num_workers)
    except BaseException as error:
        failure(out,error)
        raise


if __name__=='__main__':
    main()

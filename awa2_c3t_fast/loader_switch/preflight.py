"""CPU synthetic pixel/state parity and real production-engine loader migration."""
import copy
import time
from .common import *


class ToyRows:
    def __len__(self): return 128
    def __getitem__(self,key):
        import torch
        epoch,i=key
        x=torch.tensor([i/128,epoch/10,.25]).repeat(2,1)
        return x,x,i%2,torch.zeros(85),True,i,0


def check_views_and_state(case,guard):
    import numpy as np
    import torch
    from ..preflight import fixture,assert_tree_equal
    from ..data import StageAImages,CommittedSampler,loader_for,schedule_for
    from ..guard import worker_spec
    from .. import checkpoint
    rows,c,knn=fixture(case)
    data=StageAImages(rows,c,knn);data.guard_spec=worker_spec(guard)
    schedule=schedule_for(len(rows),2,17)
    base=dict(persistent_workers=True,pin_memory=False,prefetch_factor=2)
    def experiment(name,workers,cut=None,resume_from=None):
        torch.manual_seed(123)
        model=torch.nn.Sequential(torch.nn.Linear(3,7),torch.nn.Dropout(.25),torch.nn.Linear(7,2))
        optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.1,patience=10)
        sampler=CommittedSampler(schedule,4,True);gen=torch.Generator().manual_seed(1)
        identity=dict(fixture=True,settings=dict(base,num_workers=workers))
        progress=dict(updates=0,trace=[],losses=[],last_loss=0.)
        mid=False;first=resume_from is not None
        if resume_from:
            payload=torch.load(resume_from,map_location='cpu',weights_only=True)
            rebound=write_rebound_checkpoint(case/(name+'.pt'),payload,identity)
            reread=torch.load(rebound,map_location='cpu',weights_only=True)
            for key in payload:
                if key!='identity': assert_tree_equal(payload[key],reread[key])
            progress=checkpoint.load(rebound,model,optimizer,scheduler,sampler,gen,identity)
            mid=sampler.batch>0
        loader=loader_for(data,sampler,dict(base,num_workers=workers),gen)
        def drain(iterator):
            rng,state=checkpoint.rng_state(),gen.get_state()
            for unused in iterator: pass
            checkpoint.restore_rng(rng);gen.set_state(state)
        while sampler.epoch<=2:
            if not mid: gen.manual_seed(sampler.epoch)
            reset=first and sampler.epoch>1
            iterator=checkpoint.resumed_iterator(loader,gen) if mid or reset else iter(loader)
            first=False;mid=False
            while sampler.batch<sampler.steps:
                raw=next(iterator)
                optimizer.zero_grad(set_to_none=True)
                loss=model(raw[0].mean((2,3))).square().mean()
                loss.backward();optimizer.step();sampler.commit()
                progress['updates']+=1;progress['last_loss']=float(loss.detach())
                progress['losses'].append(progress['last_loss'])
                progress['trace'].append((raw[6].tolist(),raw[7].tolist(),sha_tensor(raw[0])))
                boundary=sampler.batch==sampler.steps
                if boundary:
                    scheduler.step(progress['last_loss']);sampler.next_epoch()
                if progress['updates']==cut:
                    path=case/(name+'.pt')
                    checkpoint.save(path,model,optimizer,scheduler,sampler,gen,identity,progress)
                    drain(iterator);del iterator,loader
                    return path
                if boundary: break
        result=(copy.deepcopy(model.state_dict()),copy.deepcopy(optimizer.state_dict()),
            scheduler.state_dict(),checkpoint.rng_state(),gen.get_state(),sampler.state_dict(),progress)
        drain(iterator);del iterator,loader
        return result
    full=experiment('full2',2)
    assert_tree_equal(full,experiment('full4',4))
    for cut in (1,3,4):
        saved=experiment('cut'+str(cut),2,cut=cut)
        assert_tree_equal(full,experiment('migrated4_'+str(cut),4,resume_from=saved))
    return dict(worker2_to4_exact_CPU_pixels_view_seeds_model_optimizer_scheduler_RNG_loader_RNG_cursor_and_losses=True,
        tested_cuts=[1,3,4],full_two_epoch_views_identical=True)


def sha_tensor(tensor):
    import hashlib
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def check_engine_boundary(case):
    import torch
    from .. import checkpoint
    from ..data import schedule_for
    from ..engine import run
    from ..preflight import assert_tree_equal
    schedule=schedule_for(128,2,9)
    base=dict(num_workers=2,persistent_workers=True,pin_memory=False,prefetch_factor=2,
        diagnostic_every=100,checkpoint_every=100)
    class Pause(Exception): pass
    save=checkpoint.save
    def execute(name,workers=2,cut=False,resume=False):
        directory=case/name;directory.mkdir(exist_ok=True)
        torch.manual_seed(83)
        model=torch.nn.Sequential(torch.nn.Linear(3,7),torch.nn.Dropout(.2),torch.nn.Linear(7,2))
        optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.1,patience=10)
        ident=dict(stage='finetune',fixture=True,settings=dict(base,num_workers=workers))
        def objective(raw):
            loss=model(raw[0][:,0]).square().mean()
            return loss,torch.stack([loss.detach()]*5),None
        def saving(*args,**kwargs):
            save(*args,**kwargs)
            if cut and args[-1]['updates']==2 and Path(args[0]).name=='latest.pt': raise Pause()
        if resume:
            pointer=read_json(directory/'latest.pt')
            payload=torch.load(directory/pointer['file'],map_location='cpu',weights_only=True)
            write_rebound_checkpoint(directory/'migrated_resume.pt',payload,ident)
        checkpoint.save=saving
        try:
            run(model,optimizer,scheduler,ToyRows(),schedule,directory,ident,objective,epochs=2,
                drop_last=False,device=torch.device('cpu'),resume=resume)
        except Pause: return None
        finally: checkpoint.save=save
        return torch.load(directory/'final_epoch2.pt',map_location='cpu',weights_only=True)
    full=execute('engine_full2')
    execute('engine_migrate4',cut=True)
    other=execute('engine_migrate4',workers=4,resume=True)
    for key in ('model','optimizer','scheduler','rng','sampler','loader_generator'):
        assert_tree_equal(full[key],other[key])
    for key in ('updates','exposure','epoch_sums','epoch_batches','epoch_L','last_loss'):
        assert_tree_equal(full['progress'][key],other['progress'][key])
    return dict(actual_production_engine_worker2_to4_epoch_boundary_resume_exact=True)


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU smoke requires hidden CUDA')
    out=HERE/'checks';out.mkdir(parents=True,exist_ok=True);configure_paths(out)
    before=source_identity();protected=protected_identity()
    from ..guard import guard_for
    with guard_for(out,'cpu_loader_transition') as guard:
        import torch
        torch.set_num_threads(1)
        require(not torch.cuda.is_initialized(),'CPU smoke initialized CUDA')
        case=out/('fixture_'+str(time.time_ns()));case.mkdir()
        checks=check_views_and_state(case,guard)
        checks.update(check_engine_boundary(case))
        # Migration cannot proceed while the source process exists, even with
        # an owner flag. This test queries our own disposable CPU test PID only.
        fake=case/'running_source';(fake/'runtime').mkdir(parents=True)
        atomic_json(fake/'runtime/IPC_PATH.json',dict(owner_pid=os.getpid()))
        for confirmed in (False,True):
            try: source_stopped(fake,confirmed)
            except RuntimeError: pass
            else: raise AssertionError('migration accepted a running source')
        checks['owner_flag_and_absent_source_PID_required']=True
        # Only actual runtime worker count and explicit provenance may change.
        original=dict(settings=dict(num_workers=2,pin_memory=True),epochs=100,batch_size=64,
            loss='unchanged',init='unchanged',sampler='unchanged')
        new=transitioned_identity(original,4,dict(fixture=True))
        require(new['settings']==dict(original['settings'],num_workers=4)
                and all(new[k]==v for k,v in original.items() if k!='settings'),'scientific settings changed')
        require(source_identity()==before and protected_identity()==protected and not torch.cuda.is_initialized(),
                'live core/source changed or GPU initialized')
        atomic_json(CPU_REPORT,dict(status='PASS_CPU_LOADER_TRANSITION',source=code_identity(),core_source=before,
            checks=checks,real_images_read=0,pretrained_tensors_read=0,formal_optimizer_updates=0,
            synthetic_updates_only=True,CUDA_initialized=False,live_root_files_unchanged=True,
            GPU_bitwise_equivalence='NOT_CLAIMED',GPU_native='PENDING_OWNER',validated_target_workers=[4]))
    print('LOADER_SWITCH_CPU_PASS; same CPU views/state and production resume; live core unchanged; GPU_PENDING_OWNER')


if __name__=='__main__':
    main()

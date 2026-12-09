"""Fixed FT0 five-epoch B/C/D/M comparison; no best-epoch/model selection."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from ..common import ROOT, PACKAGE, atomic_json, read_json, require, sha, source_identity

EPOCHS=5
UPDATES=2330


def own_sources():
    return {str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}


def worker(args):
    from ..runtime import load_inputs, prepared_identity, cpu_gate, bind
    from ..common import output_dir, configure_paths, owner_device
    out=output_dir(args.run_dir)
    import fcntl
    (out/'runtime').mkdir(exist_ok=True)
    with (out/'runtime/WORKER_SETUP.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        configure_paths(out)
        fcntl.flock(lock,fcntl.LOCK_UN)
    from ..ft_accel.resources import install
    install()
    from ..guard import guard_for
    with guard_for(out,'deadline_'+args.arm,stagea_run=args.stagea_run) as guard:
        from ..ft_accel.execution import install as execution
        execution()
        cpu_gate()
        device=owner_device(args.device,out,stagea_run=args.stagea_run)
        p,rows,c=load_inputs(guard)
        from ..cache import check_cache,cache_identity,load_stagea
        cache,audit=check_cache(out,cache_identity(out,p))
        core,stagea_sha=load_stagea(p,c,device,args.stagea_run)
        prior=read_json(out/'ORIGINAL_FT_NATIVE_PASS.json')
        require(prior['identity']['source']==source_identity()
                and prior['identity']['StageA100_sha256']==stagea_sha
                and prior['identity']['cache_sha256']==audit['sha256']
                and prior['checks']['execution_equivalence']['status']=='PASS_FT_ORIGINAL_ARITHMETIC_AND_CHECKS',
                'unchanged FT graph/cache/native proof required')
        import copy
        import random
        import numpy as np
        import torch
        allowed=sorted(os.sched_getaffinity(0))
        rank='BCDM'.index(args.arm)
        if len(allowed)>=8:os.sched_setaffinity(0,set(allowed[rank*2:rank*2+2]))
        from ..data import CacheRows,ft_schedule
        from ..models import Student,ft_optimizer,ft_loss
        from ..engine import run
        from ..runtime import identity
        random.seed(0);np.random.seed(0);torch.manual_seed(0)
        student=Student(copy.deepcopy(core)).to(device)
        optimizer=ft_optimizer(student)
        data=CacheRows(cache,c,0)
        schedule=ft_schedule(len(rows),EPOCHS,0)
        ident=identity(args,out,'finetune',epochs=EPOCHS,batch_size=64,drop_last=False,
            updates_per_model=UPDATES,seeds=[0],arms=list('BCDM'),seed=0,arm=args.arm,
            StageA100_sha256=stagea_sha,cache_sha256=audit['sha256'],
            provisional_protocol_sha256=sha(out/'PROVISIONAL_PROTOCOL.json'),deadline_source=own_sources(),
            original_FT_native_sha256=sha(out/'ORIGINAL_FT_NATIVE_PASS.json'))
        folder=out/'finetune_seed0'/args.arm
        folder.mkdir(parents=True)
        bind(folder,ident)
        attribute={k:torch.from_numpy(c[k]).to(device) for k in ('states','reliable')}
        core.eval().requires_grad_(False)
        def objective(raw):return ft_loss(student,core,raw,device,attribute,args.arm)
        run(student,optimizer,None,data,schedule,folder,ident,objective,
            epochs=EPOCHS,drop_last=False,device=device)


def evaluate(args):
    from ..common import output_dir,configure_paths,owner_device
    out=output_dir(args.run_dir)
    # Lock all four shortened endpoints before any VAL manifest/image is read.
    models=[]
    for arm in 'BCDM':
        folder=out/'finetune_seed0'/arm
        r=read_json(folder/'TRAINING_COMPLETE.json')
        require(r['epoch']==EPOCHS and r['optimizer_updates']==UPDATES
                and r['exposures']==EPOCHS*29773 and not r['VALIDATION_opened'] and not r['TEST_opened'],
                'complete fixed-five-epoch paired endpoints first')
        checkpoint=folder/'final_epoch5.pt'
        require(sha(checkpoint)==r['checkpoint_sha256'],'provisional checkpoint changed')
        require(r['identity']['deadline_source']==own_sources(),'provisional source changed')
        models.append((arm,checkpoint,r))
    atomic_json(out/'PROVISIONAL_ALL_FOUR_SEALED.json',dict(epochs=EPOCHS,seed=0,updates_each=UPDATES,
        endpoints={a:r['checkpoint_sha256'] for a,_,r in models},no_performance_selection=True))
    configure_paths(out)
    from ..ft_accel.resources import install
    install()
    from ..evaluate import evaluation_guard,val_inputs,val_cache,write_csv
    from ..runtime import load_inputs
    guard=evaluation_guard(out,args.stagea_run)
    with guard:
        guard.all16_sealed=True  # Owner exception is four sealed FT0 epoch5 endpoints; explicit receipt above.
        guard.phase='EVALUATION_ONLY'
        device=owner_device(args.device,out,stagea_run=args.stagea_run)
        p,_,contract=load_inputs(guard)
        rows,labels,concepts=val_inputs(guard,contract)
        pool,cls=val_cache(out,guard,p,rows,contract,device,args.stagea_run,
                           sha(out/'PROVISIONAL_ALL_FOUR_SEALED.json'))
        import copy
        import numpy as np
        import torch
        from ..cache import load_stagea
        from ..models import Student
        from ..metrics import compute_metrics
        core,_=load_stagea(p,contract,'cpu',args.stagea_run)
        scores=[]
        with torch.inference_mode():
            for arm,checkpoint,receipt in models:
                packed=torch.load(checkpoint,map_location='cpu',weights_only=True)
                model=Student(copy.deepcopy(core))
                model.load_state_dict(packed['model'],strict=True)
                model.eval().requires_grad_(False).to(device)
                predictions=[]; cp=[]
                for start in range(0,len(rows),128):
                    hp=torch.from_numpy(pool[start:start+128].copy()).to(device)
                    hd=torch.from_numpy(cls[start:start+128].copy()).to(device)
                    output=model(hp,hd)
                    require(torch.isfinite(output['p']).all() and torch.isfinite(output['logits']).all(),'nonfinite provisional evaluation')
                    predictions.extend(output['logits'].argmax(1).cpu().tolist())
                    cp.append((output['p']>=.5).cpu().numpy())
                metrics=compute_metrics(labels,np.asarray(predictions),concepts,np.concatenate(cp))
                result=dict(dataset='AwA2_closedset_v2',seed=0,arm=arm,epoch=EPOCHS,
                    optimizer_updates=UPDATES,images=3700,status='PROVISIONAL_SINGLE_SEED_FIXED_EPOCH5',
                    checkpoint=str(checkpoint),checkpoint_sha256=receipt['checkpoint_sha256'],**metrics)
                scores.append(result)
                write_csv(out/'evaluation/PROVISIONAL_metrics_per_method.csv',scores) if len(scores)==4 else None
                print('PROVISIONAL_RESULT',json.dumps(result),flush=True)
                del model,packed
        atomic_json(out/'evaluation/PROVISIONAL_RESULTS.json',dict(status='COMPLETE_PROVISIONAL_FOUR_METHOD_COMPARISON',
            seed=0,epochs=EPOCHS,original_target_epochs=20,VAL_images=3700,TEST_opened=False,
            mean_sample_sd='NA: one seed; do not claim four-seed stability',results=scores))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('workflow','train','evaluate'),required=True)
    parser.add_argument('--arm',choices=list('BCDM'))
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--stagea-run',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--num-workers',type=int,default=0)
    parser.add_argument('--persistent-workers',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--pin-memory',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--prefetch-factor',type=int,default=2)
    parser.add_argument('--diagnostic-every',type=int,default=100)
    parser.add_argument('--checkpoint-every',type=int,default=500)
    args=parser.parse_args()
    if args.stage=='train':return worker(args)
    if args.stage=='evaluate':return evaluate(args)
    out=args.run_dir.resolve()
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    shared=['--run-dir',str(out),'--stagea-run',str(args.stagea_run.resolve()),'--device',args.device]
    children=[];streams=[]
    try:
        for arm in 'BCDM':
            stream=(out/(arm+'_console.log')).open('x');streams.append(stream)
            children.append(subprocess.Popen([sys.executable,'-B','-m','awa2_c3t_fast.deadline.run',
                '--stage','train','--arm',arm]+shared,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,env=env))
        atomic_json(out/'DEADLINE_PROGRESS.json',dict(stage='TRAIN_FOUR_MATCHED_FIVE_EPOCH_MODELS',
            pids=[p.pid for p in children],started_unix=time.time(),owner_pid=os.getpid()))
        while any(p.poll() is None for p in children):
            require(all(p.poll() in (None,0) for p in children),'provisional training failed')
            time.sleep(2)
        require(all(p.returncode==0 for p in children),'provisional worker failed')
        atomic_json(out/'DEADLINE_PROGRESS.json',dict(stage='EVALUATE_FIXED_PROVISIONAL_ENDPOINTS',updated_unix=time.time()))
        code=subprocess.call([sys.executable,'-B','-m','awa2_c3t_fast.deadline.run','--stage','evaluate']+shared,
                             stdout=sys.stdout,stderr=sys.stderr,cwd=ROOT,env=env)
        require(code==0,'provisional evaluation failed')
        atomic_json(out/'DEADLINE_PROGRESS.json',dict(stage='COMPLETE_PROVISIONAL_RESULTS',updated_unix=time.time()))
    except BaseException:
        for child in children:
            if child.poll() is None:child.terminate()
        raise
    finally:
        for stream in streams:stream.close()


if __name__=='__main__':main()

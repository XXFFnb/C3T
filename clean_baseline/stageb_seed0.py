"""Seed0 C1/C2 only; immutable C0, fixed protocol, train/validation only."""

from collections import Counter
import copy
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import unittest
from unittest.mock import patch

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader,Subset

from clean_baseline import stagea_seed0 as stage
from clean_baseline.cub import load_clean_train_validation,labeled_concept_imbalance
from clean_baseline.run_context import IntegrationContext,array_digest
from clean_baseline.verified_knn_cache import certified_cache_loader
from clean_baseline.stagea_metrics import TaskCounts,ConceptCounts
from clean_baseline.stageb_sampling import build_schedule,EpochBatches
from clean_baseline.stageb_analysis import freeze_d,analyze_pairs
from clean_baseline.stageb_checks import StageBChecks
from clean_baseline.sscbm import CleanSSCBM,normalized_pseudo_concepts

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'clean_baseline/runs/stageb_seed0_selected_class_replay'
PROV=ROOT/'SSCBM_CLEAN_STAGEB_SEED0_PROVENANCE.json'
REPORT=ROOT/'SSCBM_CLEAN_STAGEB_SEED0_RESULTS.md'
CURVES=ROOT/'SSCBM_CLEAN_STAGEB_SEED0_CURVES.csv'
C0=ROOT/'clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt'
C0_SHA='84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c'
ORIGINAL_LOAD=torch.load


class AccessAudit:
    def __init__(self,context):self.context=context
    def open_audit(self,event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();events=self.context.events
        if path.name.lower()=='test.pkl':
            events['test_access_attempts'].append(str(path));raise RuntimeError('STOP: test access')
        if path.suffix in ('.pt','.ckpt','.pth') and path not in {C0,*stage.WEIGHTS.values()} and OUT not in path.parents:
            events['historical_checkpoint_access_attempts'].append(str(path));raise RuntimeError('STOP: historical/unapproved checkpoint access')
        mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wa+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing and path in self.context.protected_paths:
            events['old_report_write_attempts'].append(str(path));raise RuntimeError('STOP: immutable old artifact write')
        if path.name in ('train.pkl','val.pkl'):
            key=str(path.relative_to(ROOT));events['dataset_open_events'][key]=events['dataset_open_events'].get(key,0)+1
    def load(self,file,*args,**kwargs):
        path=Path(file).resolve() if isinstance(file,(str,os.PathLike)) else None
        if path not in {C0,*stage.WEIGHTS.values()}:
            self.context.trace['historical_load_attempts'].append(str(file));raise RuntimeError('STOP: unapproved initialization')
        if path==C0:assert stage.sha256(path)==C0_SHA
        self.context.trace['torch_loads'].append(str(path));return ORIGINAL_LOAD(file,*args,**kwargs)
    def forbidden_step(self,*args,**kwargs):
        self.context.events['optimizer_step_calls']+=1;raise RuntimeError('STOP: optimizer.step before gates')


def assert_equal_state(left,right):
    assert set(left)==set(right),'Full model state keys differ'
    for key in left:
        a,b=left[key].detach().cpu(),right[key].detach().cpu()
        assert a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b),f'Full state differs: {key}'
    return len(left)


def restored_model(context,config,imbalance,expected,device):
    model=stage.fresh_model(context,config,imbalance,'cpu')
    result=model.load_state_dict(expected,strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert_equal_state(model.state_dict(),expected)
    assert torch.equal(model.loss_concept_labeled.weight,torch.tensor(imbalance,dtype=model.loss_concept_labeled.weight.dtype))
    return model.to(device)


def optimizers(model):
    configured=model.configure_optimizers();optimizer=configured['optimizer'];scheduler=configured['lr_scheduler']
    assert type(optimizer) is torch.optim.SGD and len(optimizer.state)==0
    assert (optimizer.defaults['lr'],optimizer.defaults['momentum'],optimizer.defaults['weight_decay'])==(.01,.9,5e-6)
    assert type(scheduler) is torch.optim.lr_scheduler.ReduceLROnPlateau
    assert configured['monitor']=='loss' and scheduler.last_epoch==0 and math_isinf(scheduler.best)
    assert scheduler.factor==.1 and scheduler.patience==10
    return optimizer,scheduler


def math_isinf(value):return value==float('inf')


def evaluation(model,loader,device,arm,epoch,domain,definitions):
    model.eval();bn_before=stage.bn_state(model);task=TaskCounts();native=ConceptCounts();spatial=ConceptCounts()
    values={key:[] for key in ('logits','native','spatial','labels','concepts','image_ids')};losses=Counter();n=0
    with torch.no_grad():
        for raw in loader:
            x,y,c,l,nc,nw=stage.device_batch(raw,device)
            p,_,q,logits=model(x)[:4]
            assert all(torch.isfinite(v).all() for v in (p,q,logits))
            task.update(logits,y);native.update(p,c);spatial.update(q,c)
            losses['task_loss']+=float(model.loss_task(logits,y))*len(x)
            losses['native_BCE_report_only']+=float(model.loss_concept_labeled(p,c))*len(x);n+=len(x)
            batch_values=dict(logits=logits,native=p,spatial=q,labels=y,concepts=c)
            for key,v in batch_values.items():values[key].append(v.detach().cpu().numpy())
            indices=raw[6].numpy()
            # IndexedDataset wraps either actual validation or a legal L Subset.
            source=loader.dataset.source
            ds=source.dataset if isinstance(source,Subset) else source
            global_indices=np.asarray(source.indices)[indices] if isinstance(source,Subset) else indices
            values['image_ids'].append(np.array([ds.data[int(i)]['id'] for i in global_indices]))
    assert stage.bn_state(model)['hash']==bn_before['hash']
    arrays={k:np.concatenate(v) for k,v in values.items()}
    task_result,class_rows=task.result();native_result,native_rows=native.result();spatial_result,spatial_rows=spatial.result()
    stage.append_csv(OUT/'class_accuracy.csv',[dict(arm=arm,epoch=epoch,domain=domain,**r) for r in class_rows])
    stage.append_csv(OUT/'concept_metrics.csv',[dict(arm=arm,epoch=epoch,domain=domain,route=route,**r)
        for route,rows in (('native',native_rows),('spatial',spatial_rows)) for r in rows])
    result=dict(task=task_result,native=native_result,spatial=spatial_result,losses={k:v/n for k,v in losses.items()},images=n,BN_eval_hash=bn_before['hash'])
    if domain=='validation':
        pair_result,image_rows,d_rows=analyze_pairs(**arrays,frozen=definitions)
        result['selected_pairs']=pair_result
        stage.append_csv(OUT/'selected_image_metrics.csv',[dict(arm=arm,epoch=epoch,**r) for r in image_rows])
        stage.append_csv(OUT/'D_concept_metrics.csv',[dict(arm=arm,epoch=epoch,**r) for r in d_rows])
        np.savez_compressed(OUT/f'{arm}_validation_epoch{epoch:02d}.npz',**arrays)
    return result,dict(classes=class_rows,concepts={'native':native_rows,'spatial':spatial_rows})


def gates(context,models,expected,train,val,imbalance,schedules,device):
    report=dict(status='RUNNING',optimizer_steps=0)
    context.state['integration']=report
    count=assert_equal_state(models['C1'].state_dict(),models['C2'].state_dict())
    assert_equal_state(models['C1'].state_dict(),expected)
    initial=stage.state_digest(expected);report['initial_full_state']=dict(tensors=count,hash=initial,BN_buffers_included=True)
    from clean_baseline.integration_recovery import check_transforms
    report['transforms']=check_transforms(train,val)
    options={arm:optimizers(model) for arm,model in models.items()}
    states={arm:stage.json_metadata(dict(optimizer=o.defaults,scheduler=s.state_dict())) for arm,(o,s) in options.items()}
    assert states['C1']==states['C2'];report['fresh_optimizers_identical']=states
    assert np.array_equal(train.dataset.labeled_global_indices,context.state['StageA_L_membership'])
    assert np.array_equal(imbalance,context.state['StageA_BCE_weights'])
    report['L_membership_and_BCE_weights_unchanged']=True
    clone=copy.deepcopy(models['C1']);original_parameters=stage.state_digest(dict(clone.named_parameters()))
    report['batch_probes']=[]
    for arm in ('C1','C2'):
        loader=DataLoader(stage.IndexedDataset(Subset(train.dataset,schedules[arm][0,0].tolist())),batch_size=64,num_workers=0)
        raw=next(iter(loader));batch=stage.device_batch(raw,device);x,y,c,l,nc,nw=batch
        assert not torch.count_nonzero(c[~l])
        clone.train();clone.zero_grad(set_to_none=True)
        rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all()
        loss,pieces=clone._run_step(batch,0,train=True)
        assert torch.isfinite(loss)
        torch.testing.assert_close(loss.detach(),pieces['task_loss']+pieces['c_loss_labeled']+.1*pieces['c_loss_unlabeled'])
        loss.backward();norm,groups=stage.finite_gradients(clone)
        gradients={name:p.grad.detach().cpu().clone() for name,p in clone.named_parameters()}
        mask=clone.effective_intervention_mask.clone();baseline=loss.detach().clone();baseline_outputs=tuple(v.clone() for v in clone.observed)
        clone.zero_grad(set_to_none=True);del loss
        torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng)
        poisoned=list(batch);poisoned[2]=c.clone();poisoned[2][~l]=float('nan');poisoned[2].requires_grad_(True)
        poison_loss,_=clone._run_step(tuple(poisoned),0,train=True)
        torch.testing.assert_close(poison_loss.detach(),baseline)
        for a,b in zip(baseline_outputs,clone.observed):torch.testing.assert_close(a,b)
        torch.testing.assert_close(mask,clone.effective_intervention_mask)
        input_grad,=torch.autograd.grad(poison_loss,poisoned[2],retain_graph=True)
        # GT-L values are constants in actual training. Only the prohibited
        # GT-U dependency is tested here; saturated BCE can have an infinite
        # derivative w.r.t. a hypothetical learnable GT-L target, which is not
        # a model parameter or an actual training gradient.
        assert torch.isfinite(input_grad[~l]).all() and not torch.count_nonzero(input_grad[~l])
        poison_loss.backward();stage.finite_gradients(clone)
        max_diff=0.
        for name,p in clone.named_parameters():
            actual=p.grad.detach().cpu();torch.testing.assert_close(actual,gradients[name],rtol=1e-5,atol=1e-7)
            max_diff=max(max_diff,float((actual-gradients[name]).abs().max()))
        report['batch_probes'].append(dict(arm=arm,shapes=[list(v.shape) for v in batch],L=int(l.sum()),U=int((~l).sum()),
            losses={k:float(pieces[k]) for k in ('task_loss','c_loss_labeled','c_loss_unlabeled','loss')},
            full_gradient_norm=norm,gradient_groups=groups,U_GT_input_gradient_zero=True,
            model_gradients_poison_invariant=True,max_abs_gradient_difference=max_diff,
            U_interventions_zero=True,pseudo_numeric=clone.last_pseudo_numeric,call_path=clone.last_call_path))
        del poison_loss,poisoned,input_grad,gradients,baseline_outputs
    clone.eval();v=stage.device_batch(next(iter(val)),device);bn=stage.bn_state(clone)
    with torch.no_grad():
        a=clone(v[0]);b=clone(v[0],c=torch.full_like(v[2],float('nan')),y=(v[1]+1)%200,l=~v[3])
    for av,bv in zip(a,b):torch.testing.assert_close(av,bv)
    assert stage.bn_state(clone)['hash']==bn['hash']
    assert stage.state_digest(dict(clone.named_parameters()))==original_parameters
    report['validation_GT_independent_and_BN_unchanged']=True
    report['probe_parameters_unchanged']=True
    del clone;torch.cuda.empty_cache()
    assert_equal_state(models['C1'].state_dict(),models['C2'].state_dict());assert_equal_state(models['C1'].state_dict(),expected)
    report['before_first_optimizer_step_full_state_identical']=True
    assert context.events['optimizer_step_calls']==0;report['status']='PASS'
    stage.save_json(OUT/'integration_checks.json',report)
    return options


def train_arm(context,arm,model,optimizer,scheduler,schedule,train,val_loader,L_loader,definitions,device):
    pl.seed_everything(0,workers=True)
    batches=EpochBatches(schedule)
    loader=DataLoader(stage.IndexedDataset(train.dataset),batch_sampler=batches,num_workers=4,
        generator=torch.Generator().manual_seed(0))
    arm_out=OUT/arm;arm_out.mkdir();counts=np.zeros(4796,dtype=np.int64);uniform_counts=counts.copy();replay_counts=counts.copy()
    status=context.state['arms'][arm];status.update(status='TRAINING',initial_state_hash=stage.state_digest(model.state_dict()),
        initial_BN=stage.bn_state(model),optimizer_initial=optimizer.defaults,scheduler_initial=scheduler.state_dict())
    totals=Counter();native_eval=None
    for epoch in range(1,21):
        start=time.monotonic();batches.epoch=epoch-1;model.train();before=stage.bn_state(model)
        losses=Counter();norms=[];epoch_L=epoch_U=0;task=TaskCounts();native=ConceptCounts();spatial=ConceptCounts()
        lr=optimizer.param_groups[0]['lr']
        for step,raw in enumerate(loader):
            stage.assert_safe(context);x,y,c,l,nc,nw=batch=stage.device_batch(raw,device)
            indices=raw[6].numpy();np.testing.assert_array_equal(indices,schedule[epoch-1,step])
            assert np.array_equal(l.detach().cpu().numpy(),np.array([train.dataset.l_choice[int(i)] for i in indices]))
            assert not torch.count_nonzero(c[~l]);optimizer.zero_grad(set_to_none=True)
            loss,result=model._run_step(batch,step,train=True)
            assert 'CleanSSCBM._run_step' in model.last_call_path and torch.isfinite(loss)
            assert all(torch.isfinite(result[k]) for k in ('task_loss','c_loss_labeled','c_loss_unlabeled'))
            loss.backward();norm,groups=stage.finite_gradients(model)
            optimizer.step();status['optimizer_steps']+=1;status['training_exposures']+=64
            assert all(torch.isfinite(p).all() for p in model.parameters())
            np.add.at(counts,indices,1);width=64 if arm=='C1' else 48
            np.add.at(uniform_counts,indices[:width],1);np.add.at(replay_counts,indices[width:],1)
            nL,nU=int(l.sum()),int((~l).sum());epoch_L+=nL;epoch_U+=nU
            totals.update(L=nL,U=nU,uniform_L=int(l[:width].sum()),uniform_U=int((~l[:width]).sum()),
                replay_L=int(l[width:].sum()),replay_U=int((~l[width:]).sum()),duplicate_slots=64-len(np.unique(indices)))
            for k in ('task_loss','c_loss_labeled','c_loss_unlabeled','loss'):losses[k]+=float(result[k])
            p,q,logits=model.observed;task.update(logits,y);native.update(p[l],c[l]);spatial.update(q[l],c[l]);norms.append(norm)
            last_loss=float(loss.detach())
            stage.append_csv(arm_out/'batch_receipts.csv',[dict(arm=arm,epoch=epoch,step=step+1,global_step=status['optimizer_steps'],
                L=nL,U=nU,uniform_width=width,replay_width=64-width,uniform_L=int(l[:width].sum()),replay_L=int(l[width:].sum()),
                physical_indices=json.dumps(indices.tolist()),task_loss=float(result['task_loss']),native_L_loss=float(result['c_loss_labeled']),
                spatial_U_loss=float(result['c_loss_unlabeled']),loss=last_loss,gradient_norm=norm,gradient_group_norms=json.dumps(groups),
                U_intervention_slots=int(torch.count_nonzero(model.effective_intervention_mask[~l])),
                clean_call_path=model.last_call_path,pseudo_numeric=json.dumps(model.last_pseudo_numeric))])
            if (step+1)%20==0:print(f'{arm} epoch={epoch} step={step+1}/74 loss={last_loss:.6f}',flush=True)
        assert step+1==74 and status['optimizer_steps']==74*epoch and status['training_exposures']==4736*epoch
        after=stage.bn_state(model);assert all(after['counters'][k]-v==148 for k,v in before['counters'].items())
        scheduler.step(last_loss)
        validation,_=evaluation(model,val_loader,device,arm,epoch,'validation',definitions)
        labeled,_=evaluation(model,L_loader,device,arm,epoch,'train_L_matched_eval',definitions)
        online,classes=task.result();nmetrics,_=native.result();smetrics,_=spatial.result()
        stage.append_csv(OUT/'class_accuracy.csv',[dict(arm=arm,epoch=epoch,domain='train_online',**r) for r in classes])
        summary=dict(arm=arm,epoch=epoch,train_online=dict(task=online,native_L=nmetrics,spatial_L=smetrics,losses={k:v/74 for k,v in losses.items()}),
            validation=validation,train_L_matched_eval=labeled,native_accuracy_gap=labeled['native']['accuracy']-validation['native']['accuracy'],
            spatial_accuracy_gap=labeled['spatial']['accuracy']-validation['spatial']['accuracy'],L_exposures=epoch_L,U_exposures=epoch_U,
            gradient_norm_mean=float(np.mean(norms)),gradient_norm_max=float(np.max(norms)),lr=lr,next_lr=optimizer.param_groups[0]['lr'],
            scheduler_train_monitor=last_loss,BN_before=before,BN_after=after,elapsed_seconds=time.monotonic()-start)
        stage.save_json(arm_out/f'epoch_{epoch:02d}.json',summary)
        flat=dict(arm=arm,epoch=epoch,optimizer_steps=status['optimizer_steps'],training_exposures=status['training_exposures'],
            L_exposures=epoch_L,U_exposures=epoch_U,lr=lr,next_lr=summary['next_lr'],gradient_norm_mean=summary['gradient_norm_mean'],
            gradient_norm_max=summary['gradient_norm_max'],native_accuracy_gap=summary['native_accuracy_gap'],spatial_accuracy_gap=summary['spatial_accuracy_gap'])
        for prefix,metrics in (('train',online),('validation',validation['task']),('native',validation['native']),('spatial',validation['spatial'])):
            flat.update({prefix+'_'+k:v for k,v in metrics.items()})
        flat.update({'train_'+k:v/74 for k,v in losses.items()})
        flat.update(dict(target_micro_acc=validation['selected_pairs']['aggregate']['target']['micro_accuracy'],
            base_micro_acc=validation['selected_pairs']['aggregate']['base']['micro_accuracy'],pair_macro_acc=validation['selected_pairs']['aggregate']['pair_macro_accuracy'],
            T_to_B_count=validation['selected_pairs']['aggregate']['target_to_selected_base_count'],
            native_D_pair_macro_AUC=validation['selected_pairs']['aggregate']['native_D']['pair_macro_auc'],
            native_D_probability_separation=validation['selected_pairs']['aggregate']['native_D']['pair_macro_probability_separation'],
            target_true_vs_best199_margin=validation['selected_pairs']['aggregate']['target']['true_vs_best199_margin_pair_macro']))
        stage.append_csv(CURVES,[flat]);status.update(completed_epochs=epoch,last_epoch=summary)
        np.savez_compressed(arm_out/'exposure_counts.npz',all=counts,uniform=uniform_counts,replay=replay_counts)
        status['actual_exposures']=dict(totals);publish(context)
        print(f'{arm} EPOCH_COMPLETE {epoch}/20 steps={status["optimizer_steps"]} val_acc={validation["task"]["overall_acc"]:.6f}',flush=True)
    assert status['optimizer_steps']==1480 and counts.sum()==94720
    assert all(stage.bn_state(model)['counters'][k]-v==2960 for k,v in status['initial_BN']['counters'].items())
    checkpoint=arm_out/f'clean_sscbm_seed0_{arm}_final_epoch20.pt'
    torch.save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        epoch=20,global_step=1480,initial_checkpoint_sha256=C0_SHA,protocol='clean-sscbm-stageb-seed0-v1',arm=arm),checkpoint)
    status.update(status='COMPLETE',final_checkpoint=dict(path=str(checkpoint),sha256=stage.sha256(checkpoint)),
        unique_physical_images=int((counts>0).sum()),repeat_exposures=int(counts.sum()-(counts>0).sum()),
        per_image_exposure_min=int(counts.min()),per_image_exposure_max=int(counts.max()),final_BN=stage.bn_state(model))
    return summary


def publish(context):
    context.state['access_audit']=context.events;context.state['torch_load_trace']=context.trace['torch_loads']
    stage.save_json(PROV,context.state)


def write_report(context):
    state=context.state
    lines=['# Clean SSCBM Stage B Seed0 Results','',f"状态：**{state['status']}**。",'',
        '仅seed0 C1/C2；C0为固定Stage A epoch100。验证集不决定训练配置、selector、scheduler或checkpoint。','']
    if 'error' in state:lines += [f"停止原因：{state['error']}",'','完整traceback见独立目录`failure_traceback.txt`。','']
    lines += ['| arm | completed epochs | optimizer steps | exposures |','| --- | ---: | ---: | ---: |']
    for arm,info in state['arms'].items():lines.append(f"| {arm} | {info['completed_epochs']} | {info['optimizer_steps']} | {info['training_exposures']} |")
    lines += ['','详细逐轮、200类、D概念、selected image margins与confusion保存在`clean_baseline/runs/stageb_seed0_selected_class_replay/`；完整provenance和曲线见同名前缀JSON/CSV。','']
    for arm,info in state['arms'].items():
        if 'final_checkpoint' in info:lines += [f"{arm} checkpoint：`{info['final_checkpoint']['path']}`；SHA256 `{info['final_checkpoint']['sha256']}`。",'']
    REPORT.write_text('\n'.join(lines))


def main():
    assert not (OUT/'execution_started.json').exists() and not any(p.exists() for p in (PROV,REPORT,CURVES)),'Refuse overwrite/resume'
    context=IntegrationContext(OUT);context.state.update(status='PREPARING',protocol='clean-sscbm-stageb-seed0-v1',seed=0,
        optimizer_steps=0,arms={arm:dict(status='NOT_STARTED',completed_epochs=0,optimizer_steps=0,training_exposures=0) for arm in ('C1','C2')})
    stage.save_json(OUT/'execution_started.json',dict(seed=0,arms=['C1','C2']))
    before=json.loads((OUT/'before_attempt.json').read_text())['sha256'];context.protected_paths.update(ROOT/name for name in before)
    context.state['protected_old_hashes']=before;context.state['source_hashes']={str(p.relative_to(ROOT)):stage.sha256(p) for p in sorted((ROOT/'clean_baseline').glob('*.py'))}
    audit=AccessAudit(context);sys.addaudithook(audit.open_audit)
    with patch('torch.load',audit.load):
        try:
            assert stage.sha256(C0)==C0_SHA
            baseline=json.loads((ROOT/'SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json').read_text())
            assert baseline['status']=='COMPLETE' and baseline['optimizer_steps']==7400
            for name,expected in baseline['source_hashes'].items():assert stage.sha256(ROOT/name)==expected,name
            for name,expected in baseline['input_hashes'].items():assert stage.sha256(ROOT/name)==expected,name
            context.state['input_hashes']=baseline['input_hashes'];context.state['pretrained_weights']=baseline['pretrained_weights']
            context.sources.update(input_sha256={k:v for k,v in baseline['input_hashes'].items() if k.startswith('data/')})
            context.state.update(StageA_L_membership=baseline['L_membership'],StageA_BCE_weights=baseline['BCE_element_weights'],
                initial_checkpoint=dict(path=str(C0),sha256=C0_SHA),initialization='full model incl BN; optimizer/scheduler reset, no inherited Stage A optimization state')
            historical=stage.inventory();torch.set_num_threads(4)
            with (OUT/'checks/cpu_checks.log').open('w') as log:
                result=unittest.TextTestRunner(stream=log,verbosity=2,failfast=True).run(unittest.defaultTestLoader.loadTestsFromTestCase(StageBChecks))
            context.state['CPU_checks']=dict(pass_=result.wasSuccessful(),checks=result.testsRun,errors=len(result.errors),failures=len(result.failures))
            assert result.wasSuccessful() and result.testsRun==8
            assert torch.cuda.is_available();device='cuda:0';torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
            context.state['device']=torch.cuda.get_device_name(0);context.state['versions']=baseline['versions']
            config=copy.deepcopy(baseline['config']);config['max_epochs']=20
            context.state['config']=config;context.state['dataset_config']=baseline['dataset_config']
            with patch.object(torch.optim.SGD,'step',audit.forbidden_step),patch.object(torch.optim.Adam,'step',audit.forbidden_step),patch.object(torch.optim.Optimizer,'step',audit.forbidden_step):
                cached=certified_cache_loader(context,ROOT,stage.WEIGHTS)
                with patch.object(stage.legacy.CUBDataset,'nearest_neighbors_resnet',cached):
                    train,val,imbalance,_=load_clean_train_validation(baseline['dataset_config'],labeled_ratio=.1,seed=0)
                pairs=copy.deepcopy(baseline['overlap_diagnosis']['pairs'])
                assert [(p['target'],p['base']) for p in pairs]==[(117,84),(102,101),(120,126),(173,42),(38,154)]
                definitions=freeze_d(train.dataset,pairs);stage.save_json(OUT/'frozen_D_train_L_only.json',definitions)
                schedules={};sampler_protocol={}
                labels=[row['class_label'] for row in train.dataset.data]
                for arm in ('C1','C2'):schedules[arm],sampler_protocol[arm]=build_schedule(labels,pairs,arm)
                np.savez_compressed(OUT/'frozen_sampling_schedules.npz',**schedules)
                context.state['frozen_D']=definitions;context.state['frozen_pairs']=pairs
                context.state['sampler_protocol']=sampler_protocol
                context.state['sampling_schedule_hashes']={arm:array_digest(schedule) for arm,schedule in schedules.items()}
                context.state['protocol_frozen_before_validation_analysis']=True
                checkpoint=torch.load(C0,map_location='cpu',weights_only=True)
                assert checkpoint['epoch']==100 and checkpoint['global_step']==7400
                expected=checkpoint['state_dict'];del checkpoint
                models={arm:restored_model(context,config,imbalance,expected,device) for arm in ('C1','C2')}
                options=gates(context,models,expected,train,val,imbalance,schedules,device)
                eval_val=DataLoader(stage.IndexedDataset(val.dataset),batch_size=64,shuffle=False,num_workers=4)
                eval_train=copy.copy(train.dataset);eval_train.transform=val.dataset.transform
                eval_L=DataLoader(stage.IndexedDataset(Subset(eval_train,train.dataset.labeled_global_indices)),batch_size=64,shuffle=False,num_workers=4)
                c0_validation,c0_rows=evaluation(models['C1'],eval_val,device,'C0',0,'validation',definitions)
                c0_L,_=evaluation(models['C1'],eval_L,device,'C0',0,'train_L_matched_eval',definitions)
                with (ROOT/'clean_baseline/runs/stagea_seed0_numeric_repair/class_accuracy.csv').open(newline='') as stream:
                    old=[r for r in csv.DictReader(stream) if r['epoch']=='100' and r['domain']=='validation']
                assert len(old)==200
                for oldrow,new in zip(old,c0_rows['classes']):
                    assert int(oldrow['class_id'])==new['class_id'] and int(oldrow['support'])==new['support'] and int(oldrow['correct'])==new['correct']
                with (ROOT/'clean_baseline/runs/stagea_seed0_numeric_repair/concept_metrics.csv').open(newline='') as stream:
                    old_concept=[r for r in csv.DictReader(stream) if r['epoch']=='100' and r['domain']=='validation']
                for row in old_concept:
                    new=c0_rows['concepts'][row['route']][int(row['concept_id'])]
                    assert all(int(row[key])==new[key] for key in ('tp','fn','fp','tn'))
                context.state['C0']=dict(validation=c0_validation,train_L_matched_eval=c0_L,
                    native_accuracy_gap=c0_L['native']['accuracy']-c0_validation['native']['accuracy'],
                    spatial_accuracy_gap=c0_L['spatial']['accuracy']-c0_validation['spatial']['accuracy'],
                    StageA_class_and_concept_receipts_exactly_reproduced=True)
                stage.save_json(OUT/'C0_baseline_read_only.json',context.state['C0'])
                assert_equal_state(models['C1'].state_dict(),models['C2'].state_dict());assert_equal_state(models['C1'].state_dict(),expected)
                context.state['gates_PASS_before_first_optimizer_step']=True
            context.state['status']='TRAINING';publish(context);write_report(context)
            for arm in ('C1','C2'):
                assert_equal_state(models[arm].state_dict(),expected)
                assert len(options[arm][0].state)==0
                context.state['current_arm']=arm
                train_arm(context,arm,models[arm],*options[arm],schedules[arm],train,eval_val,eval_L,definitions,device)
                publish(context);write_report(context)
            assert stage.inventory()==historical
            for name,expected_hash in before.items():assert stage.sha256(ROOT/name)==expected_hash,name
            for name,expected_hash in context.state['input_hashes'].items():assert stage.sha256(ROOT/name)==expected_hash,name
            for name,expected_hash in context.state['source_hashes'].items():assert stage.sha256(ROOT/name)==expected_hash,name
            context.state.update(status='COMPLETE',historical_and_inputs_unchanged=True,total_optimizer_steps=2960,total_training_exposures=189440)
        except BaseException as error:
            context.state.update(status='STOPPED',error=f'{type(error).__name__}: {error}')
            (OUT/'failure_traceback.txt').write_text(traceback.format_exc());raise
        finally:
            if not CURVES.exists():CURVES.write_text('arm,epoch,optimizer_steps,training_exposures\n')
            publish(context);write_report(context)


if __name__=='__main__':main()

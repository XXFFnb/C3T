"""CPU-only VAL1196 sensitivity from saved task logits and sealed P0 geometry."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=Path(__file__).resolve().parent
OUT_DEFAULT=PACKAGE/'runs/sensitivity_v1'
MAIN=ROOT/'c3t_finetune_seeds/runs/stagea0_ft123'
TOP3=ROOT/'multi_competitor_c3t/runs/stagea0_ft0123'
POL=ROOT/'cub_heldout_polarity/runs/stagea0_ft0123'
INTEGRITY=ROOT/'cub_data_integrity/runs/audit_v1'
METHODS=('B','C','D','M')
LABELS={'B':'B','C':'C','D':'C3T Top-1','M':'C3T Top-3'}
TASK_PAIRS=(('D','B'),('M','B'),('D','C'),('M','C'))
DROP_IDS=('3310','10474')
TASK_METRICS=('overall_accuracy_percent','task_macro_f1_percent','balanced_accuracy_percent')
POL_METRICS=('R_sign','R_align','context_delta_norm_valid_mean','context_delta_norm_all_images_mean')


def require(condition,message):
    if not condition:raise RuntimeError('CUB_VAL1196_STOP: '+message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows,fields=None):
    rows=list(rows);fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    require(fields,'CSV fields required')
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def audit_inputs(p0_complete):
    static=[
        MAIN/'FINAL_VAL_COMPLETE.json',MAIN/'evaluation/VAL_predictions.npz',
        MAIN/'evaluation/checkpoint_identities.json',
        MAIN/'evaluation/metrics.csv',MAIN/'evaluation/VAL1197_duplicate_sensitivity.csv',
        TOP3/'VAL_COMPLETE.json',TOP3/'evaluation/predictions_and_geometry.npz',
        TOP3/'evaluation/checkpoint_identities.json',
        TOP3/'evaluation/image_manifest.csv',TOP3/'summary/VAL_metrics.csv',
        TOP3/'summary/VAL1197_duplicate_sensitivity.csv',
        POL/'COMPLETE.json',POL/'PROTOCOL.json',POL/'SUMMARY_COMPLETE.json',POL/'per_seed.csv',
        POL/'CUB_HELDOUT_POLARITY_REPORT.md',POL/'INPUT_SHA256.json',
        INTEGRITY/'REPORT_COMPLETE.json',INTEGRITY/'MANUAL_REVIEW_AUDIT.json',
        INTEGRITY/'reviewed_duplicate_pairs.csv',INTEGRITY/'image_index.csv',
        INTEGRITY/'val_per_seed.csv',INTEGRITY/'val_paired_per_seed.csv',
        INTEGRITY/'FROZEN_POLARITY_PROTECTION.json',
        ROOT/'clean_baseline/reference/official/README.md',
        ROOT/'data/CUB_200_2011/README',ROOT/'data/CUB_200_2011/README.md',
        ROOT/'cem/cem/data/CUB200/data_processing.py',ROOT/'data/cub_loader.py',
        ROOT/'clean_baseline/cub.py',ROOT/'clean_baseline/audit_inputs.py',
        ROOT/'paper_submission/D-CGFS_Code_and_Data_Supplement/eval/local_parts.py',
        ROOT/'prepare_imbalance_splits.py']
    static.extend(POL/name for name in p0_complete['artifact_sha256'])
    static.extend(PACKAGE.glob('*.py'))
    paths=list(dict.fromkeys(p.resolve() for p in static))
    for p in paths:require(p.is_file(),'required audit source absent: '+str(p.relative_to(ROOT)))
    return paths


class ReadOnlyGuard:
    """Constrain this CLI to the declared evidence and its own isolated outputs."""
    def __init__(self,out,allowed):
        self.out=out.resolve();self.allowed={Path(x).resolve() for x in allowed}
        self.root_report=(ROOT/'CUB_VAL1196_SENSITIVITY.md').resolve()
    def hook(self,event,args):
        if event in {'subprocess.Popen','os.system','socket.connect','socket.getaddrinfo','urllib.Request'}:
            raise PermissionError('CUB_VAL1196_STOP: subprocess/network forbidden')
        if event=='import' and args and str(args[0]).split('.')[0] in {'torch','torchvision','pytorch_lightning','tensorflow'}:
            raise PermissionError('CUB_VAL1196_STOP: model libraries forbidden')
        if event in {'os.remove','os.rmdir','os.mkdir','os.rename','os.link','os.symlink','os.chmod','os.utime'}:
            targets=args[:2] if event in {'os.rename','os.link','os.symlink'} else args[:1]
            for target in targets:
                if isinstance(target,(str,bytes,os.PathLike)):
                    p=Path(os.fsdecode(target)).resolve()
                    if not p.is_relative_to(self.out):
                        raise PermissionError('CUB_VAL1196_STOP: mutation outside new output: '+str(p))
        if event!='open' or not args or isinstance(args[0],int):return
        p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (
            isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if writing:
            if p==self.root_report or p.is_relative_to(self.out):return
            raise PermissionError('CUB_VAL1196_STOP: write outside new audit output: '+str(p))
        if p.is_relative_to(self.out) or p in self.allowed:return
        if p.is_relative_to(ROOT) and (p.suffix in {'.py','.pyc','.pyi','.so'} or p.is_relative_to(ROOT/'.venv')):return
        if p.is_relative_to(ROOT):
            raise PermissionError('CUB_VAL1196_STOP: unregistered project read: '+str(p))


def confusion_metrics(y,pred,classes=200):
    import numpy as np
    y=np.asarray(y,dtype=np.int64);pred=np.asarray(pred,dtype=np.int64)
    require(y.shape==pred.shape and y.ndim==1 and len(y)>0,'task prediction shape')
    require((y>=0).all() and (y<classes).all() and (pred>=0).all() and (pred<classes).all(),'task class index')
    conf=np.bincount(y*classes+pred,minlength=classes*classes).reshape(classes,classes)
    support=conf.sum(1);predicted=conf.sum(0);tp=np.diag(conf)
    require((support>0).all(),'each of 200 classes must retain VAL support; fixed denominator')
    f1=np.divide(2*tp,support+predicted,out=np.zeros(classes,dtype=np.float64),where=(support+predicted)>0)
    return dict(images=len(y),correct=int(tp.sum()),class_support_min=int(support.min()),class_support_max=int(support.max()),
        overall_accuracy=float(tp.sum()/len(y)),task_macro_f1=float(f1.mean()),balanced_accuracy=float((tp/support).mean()))


def task_saved(out):
    import numpy as np
    roots=[(MAIN,'FINAL_VAL_COMPLETE.json','evaluation/VAL_predictions.npz',('B','C','D')),
           (TOP3,'VAL_COMPLETE.json','evaluation/predictions_and_geometry.npz',('M',))]
    preds={};saved_logits={};ids_ref=None;labels_ref=None;source_rows=[]
    for base,seal_name,relative,arms in roots:
        path=base/relative;seal=read_json(base/seal_name)
        artifact_name=Path(relative).name
        require(sha(path)==seal['artifact_sha256'][artifact_name],'saved validation prediction seal '+str(path))
        with np.load(path,allow_pickle=False) as z:
            ids=np.asarray(z['image_ids']).astype(str)
            labels=np.asarray(z['labels'],dtype=np.int64)
            require(ids.shape==(1198,) and labels.shape==(1198,),'saved VAL rows')
            require(len(set(ids.tolist()))==1198,'saved VAL image IDs must be unique')
            require(ids_ref is None or np.array_equal(ids,ids_ref),'all methods have same saved VAL image IDs')
            require(labels_ref is None or np.array_equal(labels,labels_ref),'all methods have same VAL labels')
            ids_ref=ids.copy();labels_ref=labels.copy()
            accessed=['image_ids','labels']
            for seed in range(4):
                for arm in arms:
                    name=f'seed{seed}_{arm}_logits'
                    logits=np.asarray(z[name])
                    require(logits.shape==(1198,200) and np.isfinite(logits).all(),'saved task logits '+name)
                    preds[seed,arm]=logits.argmax(1)
                    saved_logits[seed,arm]=logits.copy()
                    accessed.append(name)
        source_rows.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
            accessed_members=';'.join(accessed),concept_truth_member_read=False,new_inference=False))
    index=[r for r in read_rows(INTEGRITY/'image_index.csv') if r['split']=='VAL']
    require(len(index)==1198,'integrity VAL image index')
    require(ids_ref.tolist()==[r['image_id'] for r in index],'prediction/image-manifest VAL order')
    require(labels_ref.tolist()==[int(r['class_id']) for r in index],'prediction/image-manifest labels')
    return ids_ref,labels_ref,preds,saved_logits,source_rows


def fixed_rivals(logits,labels):
    import numpy as np
    scores=np.asarray(logits).copy();scores[np.arange(len(labels)),labels]=-np.inf
    return np.argsort(-scores,axis=1,kind='stable')[:,:3]


def polarity_data(ids,labels,saved_logits,prior_stats):
    import numpy as np
    complete=read_json(POL/'COMPLETE.json');protocol=read_json(POL/'PROTOCOL.json')
    require(complete['status']=='COMPLETE' and complete['CUDA_initialized'] is False and complete['TEST_opened'] is False,
            'sealed prior P0 CPU evaluation')
    require(protocol['references']==['fixed_B_Top1','fixed_B_Top3'] and protocol['TEST_opened'] is False
            and protocol['VAL_concept_labels_read'] is False,'prior P0 protocol identity')
    require(protocol['epoch']==20 and protocol['updates']==1500
            and protocol['stagea0_sha256']=='84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c',
            'frozen CUB StageA0 and fixed epoch20/1500-update protocol')
    require(sha(POL/'PROTOCOL.json')==complete['protocol_sha256'],'P0 protocol SHA256')
    require(sha(POL/'per_seed.csv')==read_json(POL/'SUMMARY_COMPLETE.json')['artifact_sha256']['per_seed.csv'],
            'P0 original per-seed summary SHA256')
    identities={k:v for k,v in read_json(MAIN/'evaluation/checkpoint_identities.json').items()
                if v['arm'] in ('B','C','D')}
    identities.update({k:v for k,v in read_json(TOP3/'evaluation/checkpoint_identities.json').items()
                       if v['arm']=='M'})
    require(identities==complete['checkpoint_identities'],'task/P0 sealed endpoint identities match')
    require(set(identities)=={f'seed{s}_{a}' for s in range(4) for a in METHODS},'all 16 fixed endpoints')
    for seed in range(4):
        for arm in METHODS:
            identity=identities[f'seed{seed}_{arm}']
            require(identity['stagea_seed']==0 and identity['finetune_seed']==seed
                    and identity['arm']==arm and identity['epoch']==20
                    and identity['optimizer_updates']==1500 and identity['strict_loaded'] is True,
                    'fixed checkpoint identity '+str((seed,arm)))
    required=('image_ids','labels','rivals','semantic_sign','mask','signed_q','alignment','delta_norm','defined',
              'zero_delta','zero_v','historical_VAL_logits','all_context_delta_norm')
    records={};p0_per=[]
    for seed in range(4):
        for arm in METHODS:
            name=f'seed{seed}_{arm}.npz';path=POL/name
            require(sha(path)==complete['artifact_sha256'][name],'P0 sealed per-slot archive '+name)
            with np.load(path,allow_pickle=False) as z:
                require(set(required).issubset(z.files),'P0 per-slot fields '+name)
                data={k:np.asarray(z[k]) for k in required}
            require(data['image_ids'].shape==(1798,) and data['labels'].shape==(1798,), 'P0 VAL+TRAIN-L geometry rows')
            require(data['image_ids'][:1198].astype(str).tolist()==ids.tolist(),'P0 image order is same fixed VAL order')
            require(data['labels'][:1198].astype(int).tolist()==labels.tolist(),'P0 VAL task labels pair')
            require(data['rivals'].shape==(1798,3) and data['semantic_sign'].shape==data['mask'].shape==(1798,3,112),
                    'P0 fixed rival and concept slot dimensions')
            for field in ('signed_q','alignment','delta_norm','defined','zero_delta','zero_v'):
                require(data[field].shape==(1798,3,112),'P0 per-slot shape '+field)
            require(data['all_context_delta_norm'].shape==(1798,112),'P0 all context norm shape')
            require(np.isfinite(data['signed_q'][:1198]).all() and np.isfinite(data['alignment'][:1198]).all()
                    and np.isfinite(data['delta_norm'][:1198]).all(),'finite P0 validation geometry')
            require(np.all(data['alignment'][:1198][~data['defined'][:1198]]==0),
                    'P0 zero-norm slots retained with alignment zero')
            records[seed,arm]=data
        base=records[seed,'B']
        expected=fixed_rivals(np.asarray(saved_logits[seed,'B']),labels)
        require(np.array_equal(base['rivals'][:1198],expected),'stored rivals are exactly same-seed B top-3')
        for arm in METHODS:
            current=records[seed,arm]
            for field in ('rivals','mask','semantic_sign'):
                require(np.array_equal(current[field][:1198],base[field][:1198]),
                        'same fixed B rival/mask/sign across arms '+str((seed,arm,field)))
            require(np.array_equal(current['historical_VAL_logits'][:1198],saved_logits[seed,arm]),
                    'P0 historical validation logits match the sealed task prediction archive '+str((seed,arm)))
    # Independently reproduce legacy P0 VAL1198/VAL1197 aggregation before adding the new mask.
    prior_lookup={(r['partition'],r['reference'],int(r['seed']),r['method']):r for r in prior_stats}
    out_rows=[]
    selectors={'VAL1198':np.ones(1198,dtype=bool),'VAL1197':ids!='3310','VAL1196':~np.isin(ids,DROP_IDS)}
    require(int(selectors['VAL1196'].sum())==1196 and int(selectors['VAL1197'].sum())==1197,
            'fixed prior exclusions create exactly 1197 and 1196 images')
    for part,include in selectors.items():
        for ref,top in [('fixed_B_Top1',1),('fixed_B_Top3',3)]:
            for seed in range(4):
                base=records[seed,'B']
                selected=base['mask'][:1198,:top,:]&include[:,None,None]
                for arm in METHODS:
                    d=records[seed,arm]
                    require(np.array_equal(d['mask'][:1198,:top,:]&include[:,None,None],selected),
                            'paired mask denominator identical across methods')
                    q=d['signed_q'][:1198,:top,:][selected]
                    align=d['alignment'][:1198,:top,:][selected]
                    norm=d['delta_norm'][:1198,:top,:][selected]
                    defined=d['defined'][:1198,:top,:][selected]
                    zd=d['zero_delta'][:1198,:top,:][selected]
                    zv=d['zero_v'][:1198,:top,:][selected]
                    require(len(q)>0,'nonempty polarity support')
                    all_delta=d['all_context_delta_norm'][:1198][include]
                    row=dict(partition=part,reference=ref,seed=seed,method=arm,images=int(include.sum()),
                        valid_triples=len(q),zero_either_slots=int((~defined).sum()),zero_delta_slots=int(zd.sum()),
                        zero_v_slots=int(zv.sum()),exact_zero_signed_q=int((q==0).sum()),
                        R_sign=float(np.mean(q>0)),R_align=float(np.mean(align)),
                        context_delta_norm_valid_mean=float(norm.mean()),
                        context_delta_norm_all_images_mean=float(all_delta.mean()))
                    out_rows.append(row)
                    if part in ('VAL1198','VAL1197'):
                        old=prior_lookup[part,ref,seed,arm]
                        for fresh,previous in [('valid_triples','valid_triples'),('R_sign','R_sign'),
                            ('R_align','R_align'),('context_delta_norm_valid_mean','delta_norm_mean'),
                            ('zero_either_slots','zero_either_slots')]:
                            require(abs(float(row[fresh])-float(old[previous]))<1e-12,
                                    'reproduce sealed P0 summary '+str((part,ref,seed,arm,fresh)))
                        p0_per.append(dict(partition=part,reference=ref,seed=seed,method=arm,
                            checked_fields='valid_triples;R_sign;R_align;delta_norm_mean;zero_either_slots',status='MATCH_1e-12'))
    # Retain the fixed B reference values, not each arm's model-dependent rivals.
    return records,out_rows,p0_per,selectors


def summaries(rows,keys,metrics):
    import numpy as np
    result=[]
    for key_values in sorted({tuple(r[k] for k in keys) for r in rows}):
        group=[r for r in rows if tuple(r[k] for k in keys)==key_values]
        require(len(group)==4 and {int(r['seed']) for r in group}==set(range(4)),'four fixed seeds per summary')
        out=dict(zip(keys,key_values));out['seeds']=4
        for metric in metrics:
            values=np.array([float(r[metric]) for r in group],dtype=np.float64)
            out[metric+'_mean']=float(values.mean());out[metric+'_sample_SD']=float(values.std(ddof=1))
        result.append(out)
    return result


def task_results(ids,labels,preds,selectors):
    import numpy as np
    per=[]
    for part,include in selectors.items():
        for seed in range(4):
            for arm in METHODS:
                m=confusion_metrics(labels[include],preds[seed,arm][include])
                per.append(dict(partition=part,seed=seed,method=arm,images=m['images'],correct=m['correct'],
                    class_support_min=m['class_support_min'],class_support_max=m['class_support_max'],
                    overall_accuracy_percent=100*m['overall_accuracy'],
                    task_macro_f1_percent=100*m['task_macro_f1'],balanced_accuracy_percent=100*m['balanced_accuracy']))
    summary=summaries(per,['partition','method'],TASK_METRICS)
    paired=[]
    lookup={(r['partition'],int(r['seed']),r['method']):r for r in per}
    for part in selectors:
        for seed in range(4):
            for method,base in TASK_PAIRS:
                a,b=lookup[part,seed,method],lookup[part,seed,base]
                paired.append(dict(partition=part,seed=seed,comparison=method+'-'+base,
                    **{metric.replace('_percent','_pp'):a[metric]-b[metric] for metric in TASK_METRICS},
                    correct_delta=a['correct']-b['correct']))
    pair_summary=summaries(paired,['partition','comparison'],[m.replace('_percent','_pp') for m in TASK_METRICS])
    for row in pair_summary:
        group=[r for r in paired if r['partition']==row['partition'] and r['comparison']==row['comparison']]
        for metric in [m.replace('_percent','_pp') for m in TASK_METRICS]:
            row[metric+'_positive_seeds']=sum(float(r[metric])>0 for r in group)
            row[metric+'_negative_seeds']=sum(float(r[metric])<0 for r in group)
    return per,summary,paired,pair_summary


def polarity_results(per):
    summary=summaries(per,['partition','reference','method'],POL_METRICS)
    pair_names={
        'R_sign':'delta_R_sign',
        'R_align':'delta_R_align',
        'context_delta_norm_valid_mean':'delta_context_norm_valid_mean',
        'context_delta_norm_all_images_mean':'delta_context_norm_all_images_mean',
    }
    paired=[];lookup={(r['partition'],r['reference'],int(r['seed']),r['method']):r for r in per}
    for part in ('VAL1198','VAL1197','VAL1196'):
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for seed in range(4):
                for method,base in TASK_PAIRS:
                    a,b=lookup[part,ref,seed,method],lookup[part,ref,seed,base]
                    paired.append(dict(partition=part,reference=ref,seed=seed,comparison=method+'-'+base,
                        valid_triples=a['valid_triples'],
                        **{pair_names[m]:float(a[m])-float(b[m]) for m in POL_METRICS}))
    metrics=list(pair_names.values())
    pair_summary=summaries(paired,['partition','reference','comparison'],metrics)
    for row in pair_summary:
        group=[r for r in paired if r['partition']==row['partition'] and r['reference']==row['reference']
               and r['comparison']==row['comparison']]
        for metric in metrics:
            row[metric+'_positive_seeds']=sum(float(r[metric])>0 for r in group)
            row[metric+'_negative_seeds']=sum(float(r[metric])<0 for r in group)
    return summary,paired,pair_summary


def fmt(mean,sd,digits=4,scale=1):return f'{float(mean)*scale:.{digits}f} ± {float(sd)*scale:.{digits}f}'


def md_table(headers,rows):
    def cell(x):return str(x).replace('|',r'\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |','| '+' | '.join('---' for _ in headers)+' |']+
        ['| '+' | '.join(map(cell,row))+' |' for row in rows])


def make_report(out,task_summary,task_paired_summary,task_paired,pol_summary,pol_pair_summary,
                pol_paired,mask_rows,source_inventory,proxy_finding,metrics_audit,mask_sha):
    task_lookup={(r['partition'],r['comparison']):r for r in task_paired_summary}
    conclusions=[]
    for part in ('VAL1198','VAL1197','VAL1196'):
        values=[float(task_lookup[part,comparison]['overall_accuracy_pp_mean'])
                for comparison in ('D-B','M-B','D-C','M-C')]
        state=('all four mean Overall Accuracy contrasts remain positive' if min(values)>0 else
               'one or more mean Overall Accuracy contrasts are non-positive')
        conclusions.append(f"{part}: "+', '.join(f'{name} {value:+.4f} pp' for name,value in
            zip(('Top-1−B','Top-3−B','Top-1−C','Top-3−C'),values))+f' ({state}).')
    task_robust=[]
    for comparison in ('D-B','M-B','D-C','M-C'):
        deltas=[float(task_lookup[p,comparison]['overall_accuracy_pp_mean'])
                for p in ('VAL1198','VAL1197','VAL1196')]
        task_robust.append((comparison,'; '.join(f'{p} {d:+.4f} pp' for p,d in
            zip(('1198','1197','1196'),deltas)),
            'same positive direction on all masks' if min(deltas)>0 else
            'direction is not positive on every mask'))
    polarity_lookup={(r['partition'],r['reference'],r['comparison']):r for r in pol_pair_summary}
    polarity_robust=[]
    for ref in ('fixed_B_Top1','fixed_B_Top3'):
        for comparison in ('D-B','M-B','D-C','M-C'):
            r=polarity_lookup['VAL1196',ref,comparison]
            sign=float(r['delta_R_sign_mean']);align=float(r['delta_R_align_mean'])
            status=('mean R_sign and R_align both increase' if sign>0 and align>0 else
                    'one or both mean polarity metrics do not increase')
            polarity_robust.append((ref.replace('fixed_B_','B '),comparison,
                f'{100*sign:+.3f} pp / {align:+.5f}',status))
    lines=['# CUB VAL1196 Sensitivity Analysis','',
        '**仅离线重算：没有重训、推理、GPU 或新的 TEST 性能评估。原始 VAL 分区、既有预测和封存 P0 极性文件均保持不变。**','',
        '## Fixed exclusion and pairing','',
        'The VAL1196 mask was fixed by image identity before calculating any metric: remove image IDs 3310 and 10474 from the same original VAL1198 order. '
        'ID 3310 is the byte-identical TRAIN:3340 duplicate; ID 10474 is the previously reviewed resized same-capture duplicate of TRAIN:10428. '
        'No score, class error, checkpoint, seed, threshold, or concept annotation was used to choose these exclusions. '
        'The mask CSV contains all 1,198 VAL IDs and explicit inclusion bits for VAL1198, VAL1197, and VAL1196; '
        f'VAL1196 contains {sum(bool(r["include_VAL1196"]) for r in mask_rows)} images (mask SHA256 `{mask_sha}`).','',
        'All four methods and all four FT seeds use the same VAL ID order, labels, and mask within each partition. '
        'Task scores use saved historical GPU logits only. P0 polarity reaggregation filters the sealed per-slot arrays; '
        'for each FT seed, all methods share that seed’s fixed B Top-1 or Top-3 rivals, concept sign, and reliability mask. '
        'R_align retains valid zero-norm slots as zero exactly as in the sealed P0 protocol. SD is sample SD (ddof=1) over four seed-level values; '
        'the four seeds share one StageA0 and are not four independent validation datasets.','',
        'D denotes C3T Top-1; M denotes C3T Top-3 in the paired tables and CSVs. All endpoint identity records match the sealed P0 identities: '
        'StageA0, FT0–FT3, fixed epoch20, 1500 CUB updates. No checkpoint was opened. '
        'The semantic reference remains the sealed TRAIN-L600-only reference (3 records per class; finite, binary and unanimous), '
        'with the same reliability and nonzero semantic-difference mask. No concept reference was rebuilt from VAL.','',
        'Task definitions are unchanged: Overall Accuracy = sum(TP) / N; Task Macro-F1 = mean over all 200 classes of '
        '2TP / (true support + predicted support); Balanced Accuracy = mean over all 200 classes of TP / true support. '
        'Every class retains nonzero true support under all three masks. Scores are percentages, paired task differences are percentage points, '
        'and each SD uses the four seed-level values with denominator 4−1. Polarity metrics pool the same valid triples within each seed, then summarize seeds; '
        'they do not pool the four seeds as independent images.','',
        '## Task metrics: mean ± sample SD (%)','',
        md_table(['Partition','Method','Overall Accuracy','Task Macro-F1','Balanced Accuracy'],[
            [r['partition'],LABELS[r['method']],fmt(r['overall_accuracy_percent_mean'],r['overall_accuracy_percent_sample_SD']),
             fmt(r['task_macro_f1_percent_mean'],r['task_macro_f1_percent_sample_SD']),
             fmt(r['balanced_accuracy_percent_mean'],r['balanced_accuracy_percent_sample_SD'])]
            for r in task_summary]),'',
        'Full 48 method × seed × partition entries, class-support ranges, and correct counts are in `task_per_seed.csv`. '
        'All VAL1198 and VAL1197 task values were recomputed from the saved logits and matched the prior integrity audit to 1e-12.','',
        '## Paired task differences (percentage points; mean ± sample SD)','',
        md_table(['Partition','Comparison','Δ Overall','Δ Macro-F1','Δ Balanced','Positive seeds (Overall/F1/Balanced)'],[
            [r['partition'],r['comparison'],fmt(r['overall_accuracy_pp_mean'],r['overall_accuracy_pp_sample_SD']),
             fmt(r['task_macro_f1_pp_mean'],r['task_macro_f1_pp_sample_SD']),
             fmt(r['balanced_accuracy_pp_mean'],r['balanced_accuracy_pp_sample_SD']),
             f"{r['overall_accuracy_pp_positive_seeds']}/4 / {r['task_macro_f1_pp_positive_seeds']}/4 / {r['balanced_accuracy_pp_positive_seeds']}/4"]
            for r in task_paired_summary]),'',
        'Per-seed differences for all four prespecified contrasts are in `task_paired_per_seed.csv`; negative seeds are retained.','',
        '## Held-out polarity: VAL1198 / VAL1197 / VAL1196, mean ± sample SD over FT0–FT3','',
        'R_sign is the strict fraction with t·q > 0. R_align is mean t·cos(v,Δ); valid zero-norm slots remain in its denominator with alignment 0. '
        'The primary context norm is mean ||Δ|| over valid image–rival–concept triples. We also show the mean over all included image × 112 concept contexts, '
        'which does not depend on the rival mask.','',
        md_table(['Partition','Fixed same-seed B rivals','Method','R_sign (%)','R_align','||Δ|| valid triples','||Δ|| all contexts','Valid / zero-norm triples (min–max)'],[
            [r['partition'],r['reference'].replace('fixed_B_','B '),LABELS[r['method']],fmt(r['R_sign_mean'],r['R_sign_sample_SD'],digits=3,scale=100),
             fmt(r['R_align_mean'],r['R_align_sample_SD']),
             fmt(r['context_delta_norm_valid_mean_mean'],r['context_delta_norm_valid_mean_sample_SD']),
             fmt(r['context_delta_norm_all_images_mean_mean'],r['context_delta_norm_all_images_mean_sample_SD']),
             ' / '.join(str(min(x[field] for x in metrics_audit if x['partition']==r['partition']
                 and x['reference']==r['reference'] and x['method']==r['method']))+'–'+
                 str(max(x[field] for x in metrics_audit if x['partition']==r['partition']
                 and x['reference']==r['reference'] and x['method']==r['method']))
                 for field in ('valid_triples','zero_either_slots'))]
            for r in pol_summary]),'',
        '## Paired held-out polarity differences on all three masks','',
        'Differences are calculated within the same FT seed, same image IDs, same fixed B-rival coordinate, and same reliability mask. '
        'Values are mean ± sample SD across the four seed-level differences; positive-seed counts are descriptive, not an image-level test.','',
        md_table(['Partition','Fixed B rivals','Contrast','Δ R_sign (pp)','Δ R_align','Δ ||Δ|| valid','Δ ||Δ|| all contexts','Positive seeds (sign/alignment/norm)'],[
            [r['partition'],r['reference'].replace('fixed_B_','B '),r['comparison'],
             fmt(r['delta_R_sign_mean'],r['delta_R_sign_sample_SD'],digits=3,scale=100),
             fmt(r['delta_R_align_mean'],r['delta_R_align_sample_SD']),
             fmt(r['delta_context_norm_valid_mean_mean'],r['delta_context_norm_valid_mean_sample_SD']),
             fmt(r['delta_context_norm_all_images_mean_mean'],r['delta_context_norm_all_images_mean_sample_SD']),
             f"{r['delta_R_sign_positive_seeds']}/4 / {r['delta_R_align_positive_seeds']}/4 / {r['delta_context_norm_valid_mean_positive_seeds']}/4"]
            for r in pol_pair_summary]),'',
        'Per-seed polarity rows for all three partitions (including every negative difference), zero-norm counts, and valid triple counts are in `polarity_per_seed.csv` and `polarity_paired_per_seed.csv`. '
        'The complete VAL1198/VAL1197/VAL1196 polarity summaries are preserved in the CSV files.','',
        '## Previously confirmed proxy-source review','',
        proxy_finding,'',
        md_table(['Repository evidence','What it establishes'],[[r['path'],r['finding']] for r in source_inventory]),'',
        'The repository’s CUB loader reads the supplied `class_attr_data_10` split files; the documented download points to an external vanilla-CBM CodaLab bundle. '
        'The available generic CUB preprocessing source reads the image-level attribute annotation file before partitioning, then returns official train/validation/test image-level metadata; '
        'it does not generate `class_attr_data_10` or record any class-proxy aggregation or threshold. This source layout cannot establish that upstream proxies were generated from train alone. '
        'The official CUB README describes the 200×312 class attributes as continuous human prevalence percentages. '
        'A separate archived supplementary `eval/local_parts.py` source statically loads supplied train and test pickles and indexes their class-level attributes for an auxiliary analysis; '
        'this audit did not execute it, and no receipt establishes whether it ran. It is not evidence that the proxies were generated from TEST, but it prevents ruling out historical TEST-attribute access in that auxiliary path. '
        'No generator receipt in this workspace identifies the proxy input members, binary threshold, or whether upstream VAL/TEST-derived attributes were used. '
        'No TEST attribute values were read to reverse-engineer this process; upstream split provenance remains unresolved.','',
        '## Sensitivity conclusion and remaining risks','',
        *conclusions,'',
        'The fixed-mask task direction check is:','',
        md_table(['Contrast','Mean Δ Overall on VAL1198 / VAL1197 / VAL1196 (pp)','VAL1196 sensitivity'],task_robust),'',
        'The VAL1196 polarity comparison is:','',
        md_table(['Fixed B rivals','Contrast','Mean Δ R_sign (pp) / Δ R_align','Interpretation'],polarity_robust),'',
        'For Macro-F1 and Balanced Accuracy, consult the complete paired table above; no Overall-only finding is generalized to those metrics. '
        'Polarity is a separate mechanism outcome and is reported for both fixed rival settings; task accuracy gains do not imply polarity improvement. '
        'The original directional claim is considered sensitivity-robust only for a metric whose same-seed contrast keeps its direction on VAL1196 relative to VAL1198 and VAL1197. '
        'This is a sensitivity analysis of the already observed validation result, not a new independent generalization test.','',
        'The previously confirmed TRAIN–VAL byte duplicate and same-capture pair are removed together here. The earlier audit also recorded image-only cross-split '
        'visual overlap candidates involving historical TEST; no new TEST performance data were accessed. Historical TEST remains exposed, and influence on earlier '
        'research choices cannot be excluded. The external class-proxy generation chain remains unresolved; external pretraining overlap and hash-screen misses also remain risks. '
        'VAL1196 does not establish that all leakage has been removed.','',
        'The sealed P0 numerical limitation also remains: CPU geometry did not pass the original historical GPU replay tolerances. '
        'Its report records maximum logit/probability differences of 0.01267815 / 0.00281769 and three changed image–checkpoint decisions '
        '(seed1_C:9937, seed2_C:431, seed3_C:5286). Task metrics here use the original GPU logits, not those CPU decisions. '
        'Polarity uses the common sealed CPU geometry; no backend tolerance was changed and no GPU geometry was regenerated.','',
        '## Reproducibility and generated files','',
        'All new outputs are in `cub_val1196/runs/sensitivity_v1/` (or the explicit `--run-dir`), with a published copy of this report at the repository root. '
        'The copyable English tables and analysis are `CUB_VAL1196_SUPPLEMENT.tex` and `CUB_VAL1196_ANALYSIS.tex`. '
        'The offline identity mask is `VAL1196_mask.csv`; absolute and paired CSVs include all three partitions and FT0–FT3.','',
        md_table(['Existing evidence (read only)','Use'],[
            ['c3t_finetune_seeds/runs/stagea0_ft123/evaluation/VAL_predictions.npz','Historical B/C/Top-1 task logits and VAL IDs/labels only'],
            ['multi_competitor_c3t/runs/stagea0_ft0123/evaluation/predictions_and_geometry.npz','Historical Top-3 task logits and VAL IDs/labels only'],
            ['cub_heldout_polarity/runs/stagea0_ft0123/seed{0..3}_{B,C,D,M}.npz','Sealed per-slot geometry, fixed rivals, valid masks and TRAIN-L600 semantic signs'],
            ['cub_heldout_polarity/runs/stagea0_ft0123/PROTOCOL.json and COMPLETE.json','Frozen protocol and endpoint identities; per-slot archive SHA256 seals'],
            ['cub_data_integrity/runs/audit_v1/reviewed_duplicate_pairs.csv','Previously reviewed fixed exclusion evidence'],
            ['cub_data_integrity/runs/audit_v1/val_per_seed.csv and val_paired_per_seed.csv','Prior VAL1198/1197 task cross-checks'],
            ['cub_data_integrity/runs/audit_v1/FROZEN_POLARITY_PROTECTION.json','Unchanged sealed P0 inventory and small-file hashes']]),'',
        '`RUN_COMPLETE.json` records every input/output SHA256; `PREDICTION_AND_MASK_AUDIT.json` and `P0_REAGGREGATION_AUDIT.json` record pairing and boundary checks. '
        'All 96 prior task metric cells and 64 prior P0 per-seed rows reproduce to 1e-12.','',
        'Re-run from the repository root with `CUDA_VISIBLE_DEVICES=\'\' .venv/bin/python -B -m cub_val1196.run`. '
        'Then validate with `CUDA_VISIBLE_DEVICES=\'\' .venv/bin/python -B -m cub_val1196.validate`. '
        'The scripts do not load model checkpoints, images, raw split pickles, or TEST prediction/attribute files.','']
    lines += ['## Quantified conclusion','',*analysis_paragraphs(task_paired_summary,pol_pair_summary),'',
        '### Per-seed task metrics (%)','',
        md_table(['Partition','FT seed','Method','Overall','Macro-F1','Balanced'],[
            [r['partition'],r['seed'],LABELS[r['method']],
             f"{float(r['overall_accuracy_percent']):.4f}",f"{float(r['task_macro_f1_percent']):.4f}",
             f"{float(r['balanced_accuracy_percent']):.4f}"] for r in read_rows(out/'task_per_seed.csv')]),'']
    # Add the complete per-seed paired task table as requested, including regressions.
    lines += ['### Paired task differences by FT seed (pp)','',
        md_table(['Partition','FT seed','Comparison','Δ Overall','Δ Macro-F1','Δ Balanced'],[
            [r['partition'],r['seed'],r['comparison'],f"{r['overall_accuracy_pp']:+.4f}",
             f"{r['task_macro_f1_pp']:+.4f}",f"{r['balanced_accuracy_pp']:+.4f}"] for r in task_paired]),'']
    lines += ['### Paired polarity differences by FT seed (VAL1196)','',
        md_table(['Fixed B rivals','FT seed','Comparison','Δ R_sign (pp)','Δ R_align','Δ ||Δ|| valid','Δ ||Δ|| all contexts'],[
            [r['reference'].replace('fixed_B_','B '),r['seed'],r['comparison'],
             f"{100*r['delta_R_sign']:+.3f}",f"{r['delta_R_align']:+.6f}",
             f"{r['delta_context_norm_valid_mean']:+.6f}",
             f"{r['delta_context_norm_all_images_mean']:+.6f}"]
            for r in pol_paired if r['partition']=='VAL1196']),'']
    text='\n'.join(lines)
    (out/'CUB_VAL1196_SENSITIVITY.md').write_text(text+'\n',encoding='utf-8')
    (ROOT/'CUB_VAL1196_SENSITIVITY.md').write_text(text+'\n',encoding='utf-8')
    make_latex(out,task_summary,task_paired_summary,pol_summary,pol_pair_summary,metrics_audit,pol_paired)


def analysis_paragraphs(task_pairs,pol_pairs):
    """Generate interpretations from every prespecified contrast, never favorable-only."""
    task={(r['partition'],r['comparison']):r for r in task_pairs}
    pol={(r['partition'],r['reference'],r['comparison']):r for r in pol_pairs}
    names={'D-B':'Top-1 minus B','M-B':'Top-3 minus B','D-C':'Top-1 minus C','M-C':'Top-3 minus C'}
    lines=['Exclusions were fixed from the preceding identity review: VAL:3310 is byte-identical to TRAIN:3340; '
        'VAL:10474 is a reviewed resized same-capture duplicate of TRAIN:10428. The same image mask is used for every method and seed. '
        'We retain every prespecified contrast, including negative seed-level changes.']
    task_changes=0
    for comparison in names:
        row=task['VAL1196',comparison]
        values=[fmt(row[m+'_mean'],row[m+'_sample_SD'])+' pp' for m in
                ('overall_accuracy_pp','task_macro_f1_pp','balanced_accuracy_pp')]
        positives=[int(row[m+'_positive_seeds']) for m in
                   ('overall_accuracy_pp','task_macro_f1_pp','balanced_accuracy_pp')]
        negatives=[int(row[m+'_negative_seeds']) for m in
                   ('overall_accuracy_pp','task_macro_f1_pp','balanced_accuracy_pp')]
        lines.append(f"On VAL1196, {names[comparison]} gives Overall / Macro-F1 / Balanced changes of "+' / '.join(values)+
            '. Positive-seed counts (out of four) are '+ '/'.join(map(str,positives))+
            '; negative-seed counts are '+ '/'.join(map(str,negatives))+'.')
        for metric in ('overall_accuracy_pp','task_macro_f1_pp','balanced_accuracy_pp'):
            a=float(task['VAL1198',comparison][metric+'_mean'])
            b=float(row[metric+'_mean'])
            task_changes+=((a>0)-(a<0))!=((b>0)-(b<0))
    lines.append(f'Excluding both duplicates changes the direction of {task_changes}/12 prespecified four-seed mean task contrasts '
                 '(VAL1196 versus VAL1198; four method contrasts times three metrics).')
    pol_changes=0;all_both_positive=True
    for ref in ('fixed_B_Top1','fixed_B_Top3'):
        for comparison in names:
            row=pol['VAL1196',ref,comparison]
            sign=fmt(row['delta_R_sign_mean'],row['delta_R_sign_sample_SD'],digits=3,scale=100)
            align=fmt(row['delta_R_align_mean'],row['delta_R_align_sample_SD'],digits=5)
            norm=fmt(row['delta_context_norm_valid_mean_mean'],row['delta_context_norm_valid_mean_sample_SD'])
            lines.append(f"Under {ref.replace('fixed_B_','fixed B ')}, {names[comparison]} changes R_sign by {sign} pp, "
                f"R_align by {align}, and valid-triple context norm by {norm}. "
                f"Positive-seed counts are {row['delta_R_sign_positive_seeds']}/4 and {row['delta_R_align_positive_seeds']}/4 for sign and alignment.")
            all_both_positive &= float(row['delta_R_sign_mean'])>0 and float(row['delta_R_align_mean'])>0
            for metric in ('delta_R_sign','delta_R_align'):
                a=float(pol['VAL1198',ref,comparison][metric+'_mean']);b=float(row[metric+'_mean'])
                pol_changes+=((a>0)-(a<0))!=((b>0)-(b<0))
    lines.append(f'The direction changes in {pol_changes}/16 prespecified mean polarity contrasts after both exclusions. '
        +('Both normalized alignment and sign agreement remain higher for Top-1 and Top-3 relative to B and C under both fixed B-rival references. '
          'This supports the held-out directional mechanism on this validation set; context-norm growth alone cannot account for an increase in normalized alignment.'
          if all_both_positive else
          'The held-out mechanism evidence is mixed: at least one sign or normalized-alignment comparison is non-positive. '
          'A task improvement or larger context norm alone cannot establish improved polarity.'))
    lines.append('These results are descriptive sensitivity checks, not a new independent validation experiment or evidence of causation. '
        'Four FT seeds share one StageA0 and the same validation images. Class-proxy upstream provenance remains unresolved; historical TEST is already exposed. '
        'Polarity reuses the sealed common CPU geometry, whose historical GPU replay tolerances were not met; classification uses saved historical GPU logits. '
        'No model, checkpoint, threshold, concept subset, seed or rival protocol was selected from this audit.')
    return lines


def make_latex(out,task_summary,task_pairs,pol_summary,pol_pairs,pol_per,pol_paired):
    lines=['% Generated from pre-existing saved predictions and sealed P0 per-slot arrays.',
           '% Requires booktabs. Mean +/- sample SD over four FT seeds from one StageA0; validation images are shared.']
    def v(row,metric,scale=1,digits=3):
        return '$'+f"{row[metric+'_mean']*scale:.{digits}f}"+r' \pm '+f"{row[metric+'_sample_SD']*scale:.{digits}f}"+'$'
    lines += [r'\begin{table*}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrr}',r'\toprule',
        r'Partition & Method & Overall (\%) & Macro-F1 (\%) & Balanced accuracy (\%) \\',r'\midrule']
    for part in ('VAL1198','VAL1197','VAL1196'):
        for arm in METHODS:
            row=next(r for r in task_summary if r['partition']==part and r['method']==arm)
            lines.append(' & '.join([part,LABELS[arm],v(row,'overall_accuracy_percent'),v(row,'task_macro_f1_percent'),
                                     v(row,'balanced_accuracy_percent')])+r' \\')
        if part!='VAL1196':lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Fixed-ID sensitivity on original CUB validation predictions. VAL1197 excludes image 3310; VAL1196 excludes images 3310 and 10474. '
        r'No model was selected or retrained. The four FT seeds share one StageA0 and the same validation images.}',
        r'\label{tab:cub-val1196-task}',r'\end{table*}','',
        r'\begin{table*}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrrr}',r'\toprule',
        r'Partition & Contrast & $\Delta$ Overall & $\Delta$ Macro-F1 & $\Delta$ Balanced & Positive seeds \\',r'\midrule']
    for part in ('VAL1198','VAL1197','VAL1196'):
        for row in task_pairs:
            if row['partition']!=part:continue
            metrics=('overall_accuracy_pp','task_macro_f1_pp','balanced_accuracy_pp')
            lines.append(' & '.join([part,row['comparison']]+[v(row,m,1,4) for m in metrics]+[
                '/'.join(str(row[m+'_positive_seeds']) for m in metrics)])+r' \\')
        if part!='VAL1196':lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Same-seed paired task differences in percentage points (mean $\pm$ sample SD). D is C3T Top-1; M is C3T Top-3. '
        r'Positive seeds lists Overall/Macro-F1/Balanced counts out of four. All seed values, including regressions, are retained in the CSV.}',
        r'\label{tab:cub-val1196-paired}',r'\end{table*}','',
        r'\begin{table*}[t]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lllrrrr}',r'\toprule',
        r'Partition & B rivals & Method & $R_{\rm sign}$ (\%) & $R_{\rm align}$ & Valid $\|\Delta\|_2$ & All-context $\|\Delta\|_2$ \\',r'\midrule']
    for part in ('VAL1198','VAL1197','VAL1196'):
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for arm in METHODS:
                row=next(r for r in pol_summary if (r['partition'],r['reference'],r['method'])==(part,ref,arm))
                lines.append(' & '.join([part,ref.replace('fixed_B_',''),LABELS[arm],
                    v(row,'R_sign',100,3),v(row,'R_align',1,4),v(row,'context_delta_norm_valid_mean',1,4),
                    v(row,'context_delta_norm_all_images_mean',1,4)])+r' \\')
        if part!='VAL1196':lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Held-out polarity sensitivity on sealed same-seed fixed B rivals and concept masks (mean $\pm$ sample SD). '
        r'$R_{\rm sign}$ uses strict $tq>0$; $R_{\rm align}$ retains valid zero-norm slots with value zero. '
        r'Valid norms average valid triples; all-context norms average every retained image and concept.}',
        r'\label{tab:cub-val1196-polarity}',r'\end{table*}','',
        r'\begin{table*}[t]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{2pt}',r'\begin{tabular}{lllrrrrl}',r'\toprule',
        r'Partition & B rivals & Contrast & $\Delta R_{\rm sign}$ (pp) & $\Delta R_{\rm align}$ & $\Delta$ Valid norm & $\Delta$ All norm & Positive seeds \\',r'\midrule']
    for part in ('VAL1198','VAL1197','VAL1196'):
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for comparison in ('D-B','M-B','D-C','M-C'):
                row=next(r for r in pol_pairs if (r['partition'],r['reference'],r['comparison'])==(part,ref,comparison))
                specs=[('delta_R_sign',100,3),('delta_R_align',1,5),
                       ('delta_context_norm_valid_mean',1,4),('delta_context_norm_all_images_mean',1,4)]
                lines.append(' & '.join([part,ref.replace('fixed_B_',''),comparison]+
                    [v(row,m,s,d) for m,s,d in specs]+[
                    '/'.join(str(row[m+'_positive_seeds']) for m,_,_ in specs)])+r' \\')
        if part!='VAL1196':lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Same-seed paired polarity differences (mean $\pm$ sample SD). D is C3T Top-1; M is C3T Top-3. '
        r'Positive seeds lists sign/alignment/valid-norm/all-norm counts out of four. All seed differences, including negative values, are retained in the CSV.}',
        r'\label{tab:cub-val1196-polarity-paired}',r'\end{table*}','']
    def latex_text(paragraph):
        replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#',
                      '_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
        result=''.join(replacements.get(c,c) for c in paragraph)
        return result.replace('±',r'$\pm$').replace(r'R\_sign',r'$R_{\rm sign}$').replace(r'R\_align',r'$R_{\rm align}$')
    analysis='\n\n'.join(latex_text(p) for p in analysis_paragraphs(task_pairs,pol_pairs))+'\n'
    (out/'CUB_VAL1196_ANALYSIS.tex').write_text(analysis,encoding='utf-8')
    lines += ['% English analysis generated from the complete prespecified contrasts.',analysis]
    (out/'CUB_VAL1196_SUPPLEMENT.tex').write_text('\n'.join(lines),encoding='utf-8')


def run(args):
    import numpy as np
    from cub_data_integrity.common import protect_polarity
    out=args.run_dir.resolve();require(out.is_relative_to(OUT_DEFAULT.parent.resolve()),'isolated new output directory only')
    out.mkdir(parents=True,exist_ok=True)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='',"launch with CUDA_VISIBLE_DEVICES='' (CPU only)")
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
    p0_complete=read_json(POL/'COMPLETE.json')
    inputs=audit_inputs(p0_complete)
    allowed=set(inputs)
    # The frozen P0 protection hashes its implementation and sealed summary files.
    frozen=read_json(INTEGRITY/'FROZEN_POLARITY_PROTECTION.json')
    for rel in frozen['small_seal_sha256']:
        allowed.add((ROOT/rel).resolve())
    source_allowed=set(PACKAGE.glob('*.py'))
    allowed.update(p.resolve() for p in source_allowed)
    guard=ReadOnlyGuard(out,allowed)
    sys.addaudithook(guard.hook)
    start=time.monotonic()
    try:
        before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
        before_protect=protect_polarity()
        require(before_protect==frozen,'sealed held-out polarity protection before calculation')
        # Verify the preceding image-only audit explicitly confirms both fixed exclusions.
        decisions=read_rows(INTEGRITY/'reviewed_duplicate_pairs.csv')
        require(any(r['split_a']=='TRAIN' and r['image_id_a']=='3340' and r['split_b']=='VAL'
                    and r['image_id_b']=='3310' and r['decision']=='exact_visual_duplicate' for r in decisions),
                'fixed exclusion 3310 prior identity evidence')
        require(any(r['split_a']=='TRAIN' and r['image_id_a']=='10428' and r['split_b']=='VAL'
                    and r['image_id_b']=='10474' and r['decision']=='near_duplicate_same_capture' for r in decisions),
                'fixed exclusion 10474 prior review evidence')
        image_ids,labels,preds,saved_logits,pred_sources=task_saved(out)
        ids=image_ids.astype(str)
        selectors={'VAL1198':np.ones(1198,dtype=bool),'VAL1197':ids!='3310','VAL1196':~np.isin(ids,DROP_IDS)}
        require(int(selectors['VAL1198'].sum())==1198 and int(selectors['VAL1197'].sum())==1197
                and int(selectors['VAL1196'].sum())==1196,'fixed mask cardinalities')
        require(set(DROP_IDS).issubset(set(ids)),'both fixed IDs exist exactly in VAL')
        mask_rows=[]
        for i,image_id in enumerate(ids):
            reason='';
            if image_id=='3310':reason='byte-identical TRAIN:3340'
            elif image_id=='10474':reason='same-capture resized TRAIN:10428'
            mask_rows.append(dict(val_order=i,image_id=image_id,class_id=int(labels[i]),
                include_VAL1198=True,include_VAL1197=image_id!='3310',include_VAL1196=image_id not in DROP_IDS,
                excluded_from_VAL1196_reason=reason))
        write_csv(out/'VAL1196_mask.csv',mask_rows)
        mask_sha=sha(out/'VAL1196_mask.csv')
        # Recompute exact historical VAL1198/1197 task values before extending to the fixed two-ID mask.
        task_per,task_summary,task_pair_per,task_pair_summary=task_results(ids,labels,preds,selectors)
        prior_per={(r['partition'],int(r['seed']),r['method']):r for r in read_rows(INTEGRITY/'val_per_seed.csv')}
        prior_pairs={(r['partition'],int(r['seed']),r['comparison']):r for r in read_rows(INTEGRITY/'val_paired_per_seed.csv')}
        crosschecks=[]
        for row in task_per:
            if row['partition']=='VAL1196':continue
            old=prior_per[row['partition'],row['seed'],row['method']]
            for metric,newkey in [('Overall','overall_accuracy_percent'),('Macro_F1','task_macro_f1_percent'),('Balanced','balanced_accuracy_percent')]:
                diff=float(row[newkey])/100-float(old[metric])
                require(abs(diff)<1e-12,'prior task row reproduction '+str((row['partition'],row['seed'],row['method'],metric)))
                crosschecks.append(dict(partition=row['partition'],seed=row['seed'],method=row['method'],metric=metric,
                    previous=float(old[metric]),recomputed=float(row[newkey])/100,difference=diff))
        for row in task_pair_per:
            if row['partition']=='VAL1196':continue
            old=prior_pairs[row['partition'],row['seed'],row['comparison']]
            for metric,newkey in [('Overall','overall_accuracy_pp'),('Macro_F1','task_macro_f1_pp'),('Balanced','balanced_accuracy_pp')]:
                diff=float(row[newkey])/100-float(old[metric])
                require(abs(diff)<1e-12,'prior paired task row reproduction '+str((row['partition'],row['seed'],row['comparison'],metric)))
        write_csv(out/'task_per_seed.csv',task_per)
        write_csv(out/'task_summary.csv',task_summary)
        write_csv(out/'task_paired_per_seed.csv',task_pair_per)
        write_csv(out/'task_paired_summary.csv',task_pair_summary)
        write_csv(out/'task_existing_metrics_crosscheck.csv',crosschecks)
        p0_stats=read_rows(POL/'per_seed.csv')
        records,pol_per,p0_checks,selectors=polarity_data(ids,labels,saved_logits,p0_stats)
        pol_summary,pol_pair_per,pol_pair_summary=polarity_results(pol_per)
        write_csv(out/'polarity_per_seed.csv',pol_per)
        write_csv(out/'polarity_summary.csv',pol_summary)
        write_csv(out/'polarity_paired_per_seed.csv',pol_pair_per)
        write_csv(out/'polarity_paired_summary.csv',pol_pair_summary)
        write_csv(out/'polarity_existing_P0_crosscheck.csv',p0_checks)
        # Freeze repository-only proxy-generation findings, with source identities.
        source_inventory=[]
        findings={
            'clean_baseline/reference/official/README.md':'Documents the CodaLab download for class_attr_data_10 and attributes it to vanilla CBM; no generator source or split-member receipt is included.',
            'data/CUB_200_2011/README':'Documents the official 200 x 312 class-level attribute file as human-rated continuous prevalence percentages; it does not state how the vanilla-CBM binary proxy bundle was made.',
            'cem/cem/data/CUB200/data_processing.py':'Reads the image-level attribute source before partitioning and returns official train/validation/test image-level metadata; it does not generate class_attr_data_10 or document class-proxy aggregation/thresholds.',
            'data/cub_loader.py':'Selects class_attr_data_10 as an input directory and loads its train/val/test pickle paths; no class-proxy conversion writer is present in this loader.',
            'clean_baseline/cub.py':'The clean overlay consumes the inherited pickle records and limits training access; it does not generate the inherited class-level proxy source.',
            'clean_baseline/audit_inputs.py':'The audit source documents and implements a train/validation-only metadata audit; it does not create class_attr_data_10. This audit script itself was not executed here.',
            'paper_submission/D-CGFS_Code_and_Data_Supplement/eval/local_parts.py':'Static source loads supplied train.pkl and test.pkl and indexes their class-level attribute_label for an auxiliary analysis. It is not a proxy generator; execution history is unavailable, so this is a possible historical TEST-attribute access path, not proof of execution or proxy provenance.',
            'prepare_imbalance_splits.py':'Resamples the already supplied class_attr_data_10 train pickle and copies validation/test pickles; it changes sample membership only, not proxy-generation provenance.'}
        for rel,finding in findings.items():source_inventory.append(dict(path=rel,sha256=sha(ROOT/rel),finding=finding))
        proxy_finding=('Repository review did not find the generator or provenance record for `class_attr_data_10`. The clean README points to an external vanilla-CBM CodaLab bundle; '
            'the repository copy has no recorded source version, aggregation member list, conversion code, or threshold. The official CUB continuous class annotations are documented as '
            '200 class rows × 312 continuous human prevalence values, while the model consumes an inherited binary 112-column proxy. The available generic data-preparation script '
            'handles image-level annotations and splits but does not establish that it generated this bundle. Therefore use of VAL/TEST-derived information in upstream proxy generation '
            'cannot be verified or excluded. No TEST attributes were opened and no threshold was inferred.')
        write_csv(out/'proxy_provenance_inventory.csv',source_inventory)
        write_json(out/'PROXY_PROVENANCE_FINDING.json',dict(status='UNRESOLVED_NO_GENERATOR_RECEIPT',
            class_attr_data_10_generator_found=False,documented_distribution='external vanilla-CBM CodaLab bundle',
            upstream_split_members='UNKNOWN',binary_threshold='UNKNOWN',VAL_or_TEST_used_upstream='CANNOT_VERIFY_OR_EXCLUDE',
            TEST_attribute_values_opened=False,source_inventory=source_inventory,finding=proxy_finding))
        write_json(out/'PREDICTION_AND_MASK_AUDIT.json',dict(status='PASS_FIXED_ID_MASK_AND_SAVED_LOGITS',
            val_images=1198,excluded_ids=list(DROP_IDS),partition_sizes={k:int(v.sum()) for k,v in selectors.items()},
            same_image_order_all_methods=True,same_task_labels_all_methods=True,mask_from_ids_only=True,
            saved_predictions_only=True,new_inference=False,checkpoint_loaded=False,TEST_evaluation=False,GPU_used=False,
            prediction_sources=pred_sources,mask_sha256=mask_sha))
        write_json(out/'P0_REAGGREGATION_AUDIT.json',dict(status='PASS_SEALED_P0_COORDINATES',
            all_16_archives_sha_verified=True,fixed_B_rivals_recomputed_from_saved_B_logits=True,
            same_seed_fixed_rivals_mask_and_semantic_sign_across_methods=True,
            VAL1198_and_VAL1197_reproduced_from_per_slot_arrays=True,old_P0_files_unchanged=True,
            comparison_denominators_paired=True,zero_norm_alignment_value=0.0,
            valid_zero_norm_slots_included=True,TEST_opened=False,GPU_used=False,
            P0_crosschecks=len(p0_checks)))
        make_report(out,task_summary,task_pair_summary,task_pair_per,pol_summary,pol_pair_summary,
                    pol_pair_per,mask_rows,source_inventory,proxy_finding,pol_per,mask_sha)
        after={str(p.relative_to(ROOT)):sha(p) for p in inputs}
        require(after==before,'saved input artifacts changed during offline analysis')
        after_protect=protect_polarity()
        require(after_protect==before_protect,'sealed P0 files changed during new analysis')
        artifacts=[p for p in out.iterdir() if p.is_file() and p.name not in {'RUN_COMPLETE.json','access_audit.json'}]
        write_json(out/'RUN_COMPLETE.json',dict(status='COMPLETE_OFFLINE_VAL1196_SENSITIVITY',
            input_sha256=before,artifact_sha256={p.name:sha(p) for p in sorted(artifacts)},
            sealed_P0_protection_unchanged=True,prior_task_rows_reproduced=len(crosschecks),
            prior_P0_per_seed_rows_reproduced=len(p0_checks),mask_sha256=mask_sha,
            image_sizes={k:int(v.sum()) for k,v in selectors.items()},proxy_provenance='UNRESOLVED',
            raw_TEST_data_or_attributes_read=False,new_TEST_performance_evaluation=False,
            GPU_used=False,checkpoint_loaded=False,elapsed_seconds=time.monotonic()-start))
        print('COMPLETE',ROOT/'CUB_VAL1196_SENSITIVITY.md',flush=True)
        print('MASK_COUNTS',json.dumps({k:int(v.sum()) for k,v in selectors.items()}),flush=True)
        print('PROXY_PROVENANCE UNRESOLVED; TEST attributes/performance not read; sealed P0 unchanged',flush=True)
    finally:
        # The hook blocks every write outside this new run directory/root report.
        write_json(out/'access_audit.json',dict(status='EXIT',GPU_used=False,
            new_TEST_performance_evaluation=False,checkpoint_loaded=False))




def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=OUT_DEFAULT)
    args=parser.parse_args();run(args)


if __name__=='__main__':main()

"""Only saved VAL task logits; never imports a model or TEST prediction file."""
from .common import MAIN,TOP3,ROOT,METHODS,PAIRS,METRICS,require,read,sha,csv_write,write,rows


def paths():
    return [MAIN/'FINAL_VAL_COMPLETE.json',MAIN/'evaluation/VAL_predictions.npz',
        MAIN/'evaluation/metrics.csv',MAIN/'evaluation/VAL1197_duplicate_sensitivity.csv',
        TOP3/'VAL_COMPLETE.json',TOP3/'evaluation/predictions_and_geometry.npz',
        TOP3/'summary/VAL_metrics.csv',TOP3/'summary/VAL1197_duplicate_sensitivity.csv']


def task_metrics(y,pred,classes=200):
    import numpy as np
    y,pred=np.asarray(y,dtype=np.int64),np.asarray(pred,dtype=np.int64)
    require(y.ndim==pred.ndim==1 and y.shape==pred.shape and len(y)>0,'task vector shapes')
    require((y>=0).all() and (y<classes).all() and (pred>=0).all() and (pred<classes).all(),'task labels range')
    confusion=np.bincount(y*classes+pred,minlength=classes*classes).reshape(classes,classes)
    true_support=confusion.sum(1);pred_support=confusion.sum(0);tp=confusion.diagonal()
    require((true_support>0).all(),'all predefined classes must have true support; do not silently change denominator')
    f1=np.divide(2*tp,true_support+pred_support,out=np.zeros(classes,dtype=np.float64),where=true_support+pred_support>0)
    return dict(Overall=float(tp.sum()/len(y)),Macro_F1=float(f1.mean()),Balanced=float((tp/true_support).mean()),
                images=len(y),correct=int(tp.sum()))


def compute(out,val_rows):
    import numpy as np
    saved={};sources=[]
    for base,sealname,name,arms in [(MAIN,'FINAL_VAL_COMPLETE.json','VAL_predictions.npz',('B','C','D')),
        (TOP3,'VAL_COMPLETE.json','predictions_and_geometry.npz',('M',))]:
        path=base/'evaluation'/name
        require(sha(path)==read(base/sealname)['artifact_sha256'][name],'saved prediction seal '+name)
        with np.load(path,allow_pickle=False) as f:
            ids=f['image_ids'];y=f['labels']
            require(list(map(str,ids))==[r['image_id'] for r in val_rows],'same fixed VAL order')
            require(np.array_equal(y,[r['class_id'] for r in val_rows]),'same task labels')
            used=['image_ids','labels']
            for seed in range(4):
                for arm in arms:
                    key=f'seed{seed}_{arm}'
                    logits=f[key+'_logits']
                    require(logits.shape==(1198,200) and np.isfinite(logits).all(),'saved finite logits')
                    saved[seed,arm]=logits.argmax(1)
                    used.append(key+'_logits')
        sources.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),accessed_npz_members=used,
                            concept_truth_read=False,new_inference=False))
    ids=np.array([r['image_id'] for r in val_rows]);y=np.array([r['class_id'] for r in val_rows])
    partitions={'VAL1198':np.ones(1198,bool),'VAL1197':ids!='3310'}
    require(int(partitions['VAL1197'].sum())==1197,'exclude exactly VAL3310')
    result=[];lookup={};cross=[]
    original={}
    for base,full,drop,armkey,seedkey in [
        (MAIN,'evaluation/metrics.csv','evaluation/VAL1197_duplicate_sensitivity.csv','arm','finetune_seed'),
        (TOP3,'summary/VAL_metrics.csv','summary/VAL1197_duplicate_sensitivity.csv','arm','finetune_seed')]:
        for part,filename in [('VAL1198',full),('VAL1197',drop)]:
            content=rows(base/filename)
            for r in content:
                arm=r.get(armkey,r.get('model'));seed=int(r.get(seedkey,r.get('seed',-1)))
                if arm in METHODS and seed in range(4):original[part,seed,arm]=r
    for part,select in partitions.items():
        for seed in range(4):
            for arm in METHODS:
                item=dict(partition=part,seed=seed,method=arm,**task_metrics(y[select],saved[seed,arm][select]))
                result.append(item);lookup[part,seed,arm]=item
                require((part,seed,arm) in original,'old metric row missing '+str((part,seed,arm)))
                prev=original[part,seed,arm]
                for metric in METRICS:
                    difference=item[metric]-float(prev[metric])
                    require(abs(difference)<1e-12,'historical task metric mismatch '+metric+' '+str((part,seed,arm)))
                    cross.append(dict(partition=part,seed=seed,method=arm,metric=metric,
                                      historical=float(prev[metric]),recomputed=item[metric],difference=difference))
    aggregate=[];pairs=[];pair_aggregate=[];sensitivity=[]
    for part in partitions:
        for arm in METHODS:
            rr=[lookup[part,seed,arm] for seed in range(4)]
            item=dict(partition=part,method=arm,seeds=4)
            for metric in METRICS:
                arr=np.array([r[metric] for r in rr]);item[metric+'_mean']=float(arr.mean());item[metric+'_sample_SD']=float(arr.std(ddof=1))
            aggregate.append(item)
        for a,b in PAIRS:
            rr=[]
            for seed in range(4):
                delta=dict(partition=part,seed=seed,comparison=a+'-'+b,
                           **{m:lookup[part,seed,a][m]-lookup[part,seed,b][m] for m in METRICS})
                pairs.append(delta);rr.append(delta)
            item=dict(partition=part,comparison=a+'-'+b,seeds=4)
            for metric in METRICS:
                arr=np.array([r[metric] for r in rr]);item[metric+'_mean']=float(arr.mean());item[metric+'_sample_SD']=float(arr.std(ddof=1))
                item[metric+'_positive_seeds']=int((arr>0).sum())
            pair_aggregate.append(item)
    for seed in range(4):
        for arm in METHODS:
            sensitivity.append(dict(seed=seed,method=arm,excluded_VAL_id=3310,
                **{m:lookup['VAL1197',seed,arm][m]-lookup['VAL1198',seed,arm][m] for m in METRICS}))
    tables=dict(val_per_seed=result,val_mean_sample_SD=aggregate,val_paired_per_seed=pairs,
                val_paired_mean_sample_SD=pair_aggregate,val_duplicate_sensitivity=sensitivity,
                val_historical_crosscheck=cross)
    for name,content in tables.items():csv_write(out/(name+'.csv'),content)
    write(out/'VAL_METRICS_AUDIT.json',dict(status='PASS',new_inference=False,TEST_predictions_read=False,
        validation_sources=sources,classes=200,macro_F1='mean_c 2TP/(2TP+FP+FN)',
        balanced_accuracy='mean_c TP/(TP+FN)',sample_SD_ddof=1,
        old_32_method_seed_partition_rows_crosschecked=True,no_checkpoint_or_threshold_selection=True,
        duplicate_excluded_only_in_VAL1197='3310',four_seeds_share_validation_images=True))
    return tables

"""Lightweight synthetic checks; no repository datasets or saved predictions are opened."""
from pathlib import Path
import tempfile


def require(condition,message):
    if not condition:
        raise RuntimeError('CUB_VAL1196_SMOKE_STOP: '+message)


def main():
    import numpy as np
    from . import run as audit

    logits=np.array([[0.,5.,4.,3.],[2.,0.,2.,1.]])
    labels=np.array([1,3])
    require(np.array_equal(audit.fixed_rivals(logits,labels),np.array([[2,3,0],[0,2,1]])),
            'rivals exclude truth and use stable class-index tie order')
    m=audit.confusion_metrics(np.array([0,1,1]),np.array([0,0,1]),classes=2)
    require(abs(m['overall_accuracy']-2/3)<1e-12 and abs(m['balanced_accuracy']-.75)<1e-12,
            'task metric definitions')

    y=np.arange(200,dtype=np.int64)
    ids=np.array([str(i) for i in range(200)])
    selectors={part:np.ones(200,dtype=bool) for part in ('VAL1198','VAL1197','VAL1196')}
    preds={}
    for seed in range(4):
        for arm,offset in (('B',0),('C',1),('D',2),('M',3)):
            pred=y.copy()
            if offset:
                pred[(seed+offset)%200]=(pred[(seed+offset)%200]+1)%200
            preds[seed,arm]=pred
    task_per,task_summary,task_paired,task_pair_summary=audit.task_results(ids,y,preds,selectors)
    require((len(task_per),len(task_summary),len(task_paired),len(task_pair_summary))==(48,12,48,12),
            'complete task aggregation grid')

    pol_per=[]
    arm_offset={'B':0.,'C':.01,'D':.08,'M':.06}
    for part in ('VAL1198','VAL1197','VAL1196'):
        for ref in ('fixed_B_Top1','fixed_B_Top3'):
            for seed in range(4):
                for arm in ('B','C','D','M'):
                    bump=arm_offset[arm]+seed*.001
                    pol_per.append(dict(partition=part,reference=ref,seed=seed,method=arm,images=1196,
                        valid_triples=100,zero_either_slots=2,zero_delta_slots=1,zero_v_slots=1,
                        exact_zero_signed_q=0,R_sign=.5+bump,R_align=.1+bump,
                        context_delta_norm_valid_mean=2.+bump,
                        context_delta_norm_all_images_mean=3.+bump))
    pol_summary,pol_paired,pol_pair_summary=audit.polarity_results(pol_per)
    require((len(pol_summary),len(pol_paired),len(pol_pair_summary))==(24,96,24),
            'complete polarity aggregation grid')
    sample=next(r for r in pol_pair_summary if r['partition']=='VAL1196'
                and r['reference']=='fixed_B_Top3' and r['comparison']=='D-B')
    require(abs(sample['delta_R_sign_mean']-.08)<1e-12
            and abs(sample['delta_context_norm_valid_mean_mean']-.08)<1e-12
            and sample['delta_R_sign_positive_seeds']==4,'paired polarity deltas and positive counts')

    mask_rows=[dict(include_VAL1196=i not in (1,2)) for i in range(1198)]
    inventory=[dict(path='synthetic_source.py',finding='synthetic smoke input',sha256='not-a-source-seal')]
    with tempfile.TemporaryDirectory(prefix='cub_val1196_smoke_') as tmp:
        tmp=Path(tmp);out=tmp/'run';out.mkdir()
        previous_root=audit.ROOT
        audit.ROOT=tmp/'published'
        audit.ROOT.mkdir()
        try:
            audit.write_csv(out/'task_per_seed.csv',task_per)
            audit.make_report(out,task_summary,task_pair_summary,task_paired,pol_summary,
                pol_pair_summary,pol_paired,mask_rows,inventory,'Proxy provenance unresolved.',pol_per,
                'synthetic-mask')
            report=(out/'CUB_VAL1196_SENSITIVITY.md').read_text(encoding='utf-8')
            tex=(out/'CUB_VAL1196_SUPPLEMENT.tex').read_text(encoding='utf-8')
            require('VAL1196 contains 1196 images' in report and 'Δ R_align' in report,
                    'report mask and paired polarity sections')
            require(tex.count(r'\begin{table*}')==4 and tex.count(r'\end{table*}')==4,
                    'LaTeX table environment balance')
            require(r'Positive seeds' in tex and r'All-context $\|\Delta\|_2$' in tex,
                    'LaTeX includes every paired polarity metric')
        finally:
            audit.ROOT=previous_root
    print('SMOKE PASS: fixed rivals, task metrics, seed pairing, report rendering, and LaTeX.')


if __name__=='__main__':
    main()

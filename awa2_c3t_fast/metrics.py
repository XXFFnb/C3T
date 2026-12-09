"""Fixed final-VAL metrics and all-four-seed summaries; no threshold/seed selection."""
METRICS = ('Overall Accuracy','Task Macro-F1','Balanced Accuracy','Concept Accuracy','Concept Macro-F1')
PAIRS = (('D','B'),('M','B'),('D','C'),('M','C'))


def compute_metrics(labels,predictions,concepts,concept_predictions,classes=50):
    import numpy as np
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
    from .common import require
    labels,predictions,concepts,concept_predictions = map(np.asarray,(labels,predictions,concepts,concept_predictions))
    require(labels.ndim==1 and predictions.shape==labels.shape and concepts.shape==concept_predictions.shape
            and concepts.ndim==2 and concepts.shape==(len(labels),85),'metric shape mismatch')
    require(set(labels.tolist())==set(range(classes)) and np.isin(predictions,np.arange(classes)).all(),
            'closed-set final VAL must contain every target class')
    require(np.isin(concepts,[0,1]).all() and np.isin(concept_predictions,[0,1]).all(),'invalid binary concept proxy')
    values = (accuracy_score(labels,predictions),f1_score(labels,predictions,labels=list(range(classes)),average='macro',zero_division=0),
              balanced_accuracy_score(labels,predictions),np.mean(concepts==concept_predictions),
              f1_score(concepts,concept_predictions,average='macro',zero_division=0))
    return {name:float(value*100) for name,value in zip(METRICS,values)}


def summarize(rows):
    import numpy as np
    from .common import require
    keyed = {(int(r['seed']),r['arm']):r for r in rows}
    require(len(rows)==len(keyed)==16 and set(keyed)=={(s,a) for s in range(4) for a in 'BCDM'},
            'exactly four paired seeds and all B/C/D/M required')
    summary,paired,paired_summary = [],[],[]
    for arm in 'BCDM':
        for metric in METRICS:
            values = np.array([keyed[s,arm][metric] for s in range(4)],float)
            require(np.isfinite(values).all(),'nonfinite final metric')
            summary.append(dict(arm=arm,metric=metric,n=4,mean_percent=float(values.mean()),
                                sample_std_percent=float(values.std(ddof=1))))
    for left,right in PAIRS:
        for seed in range(4):
            paired.append(dict(seed=seed,comparison=left+'-'+right,
                **{metric:float(keyed[seed,left][metric]-keyed[seed,right][metric]) for metric in METRICS}))
        for metric in METRICS:
            values = np.array([keyed[s,left][metric]-keyed[s,right][metric] for s in range(4)])
            paired_summary.append(dict(comparison=left+'-'+right,metric=metric,n=4,
                mean_percentage_points=float(values.mean()),sample_std_percentage_points=float(values.std(ddof=1))))
    return summary,paired,paired_summary

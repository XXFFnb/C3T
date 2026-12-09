"""Lightweight independent artifact/statistic checks. Full image audit stays owner-run."""
import argparse
import ast
from pathlib import Path
from .common import ROOT,PACKAGE,DEFAULT,METRICS,Boundary,setup,read,rows,sha,require,protect_polarity,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    args=parser.parse_args();out=setup(args.run_dir)
    original=read(out/'INPUT_SHA256.json');protected=read(out/'FROZEN_POLARITY_PROTECTION.json')
    allowed=[ROOT/k for k in original]+[ROOT/k for k in protected['small_seal_sha256']]+[ROOT/'CUB_DATA_INTEGRITY_AUDIT.md']
    with Boundary(out,'DELIVERY_STATIC_AND_SAVED_STATS_VALIDATION',allowed):
        import numpy as np
        for p in PACKAGE.glob('*.py'):
            tree=ast.parse(p.read_text(),filename=str(p))
            for node in ast.walk(tree):
                modules=([a.name for a in node.names] if isinstance(node,ast.Import) else
                         [node.module or ''] if isinstance(node,ast.ImportFrom) else [])
                require(not any(m.split('.')[0] in {'torch','torchvision','tensorflow','pytorch_lightning'} for m in modules),
                        'model library imported in data audit')
        require(protect_polarity()==protected,'old polarity package/report immutable')
        for name,digest in original.items():require(sha(ROOT/name)==digest,'old input changed '+name)
        prepared=read(out/'PREPARED.json')
        for name,digest in prepared['output_sha256'].items():require(sha(out/name)==digest,'prepared output '+name)
        report=read(out/'REPORT_COMPLETE.json')
        for name,digest in report['artifact_sha256'].items():require(sha(out/name)==digest,'report artifact '+name)
        for name,digest in report['source_sha256'].items():require(sha(ROOT/name)==digest,'source changed since report '+name)
        require(sha(ROOT/'CUB_DATA_INTEGRITY_AUDIT.md')==report['root_report_sha256']==sha(out/'CUB_DATA_INTEGRITY_AUDIT.md'),'root report mirror')
        per=rows(out/'val_per_seed.csv');aggregate=rows(out/'val_mean_sample_SD.csv')
        pairs=rows(out/'val_paired_per_seed.csv');pa=rows(out/'val_paired_mean_sample_SD.csv')
        require(len(per)==len(pairs)==32 and len(aggregate)==len(pa)==8,'all 32 cells and 8 group summaries')
        lookup={(r['partition'],r['seed'],r['method']):r for r in per}
        for r in per:
            require(abs(float(r['Overall'])-int(r['correct'])/int(r['images']))<1e-12,'accuracy ratio')
        for r in aggregate:
            rr=[v for v in per if (v['partition'],v['method'])==(r['partition'],r['method'])]
            require(len(rr)==4,'all four seeds')
            for metric in METRICS:
                value=np.array([float(v[metric]) for v in rr])
                require(abs(value.mean()-float(r[metric+'_mean']))<1e-12 and
                    abs(value.std(ddof=1)-float(r[metric+'_sample_SD']))<1e-12,'mean / sample SD '+metric)
        for r in pairs:
            a,b=r['comparison'].split('-');left=lookup[r['partition'],r['seed'],a];right=lookup[r['partition'],r['seed'],b]
            for metric in METRICS:
                require(abs(float(r[metric])-(float(left[metric])-float(right[metric])))<1e-12,'paired contrast')
        for r in pa:
            rr=[v for v in pairs if (v['partition'],v['comparison'])==(r['partition'],r['comparison'])]
            require(len(rr)==4,'four paired differences')
            for metric in METRICS:
                value=np.array([float(v[metric]) for v in rr])
                require(abs(value.mean()-float(r[metric+'_mean']))<1e-12 and
                    abs(value.std(ddof=1)-float(r[metric+'_sample_SD']))<1e-12 and
                    int((value>0).sum())==int(r[metric+'_positive_seeds']),'paired mean / SD / count')
        old=rows(out/'val_historical_crosscheck.csv')
        require(len(old)==96 and all(abs(float(r['difference']))<1e-12 for r in old),'96 historical task metric checks')
        permissions=rows(out/'endpoint_permission_and_budget_audit.csv')
        require(len(permissions)==16 and all(r['TRAIN_U_concept_GT_used']=='0' and r['TEST_opened']=='False'
            and r['VAL_opened']=='False' and r['epoch']=='20' and r['updates']=='1500' for r in permissions),'16 current receipts')
        table=(out/'integrity_tables.tex').read_text()
        require(table.count(r'\begin{table*}')==table.count(r'\end{table*}')==2,'LaTeX environments')
        history=read(out/'HISTORICAL_TEST_AUDIT.json')
        require(history['pristine_blind_TEST_claim_allowed'] is False,'history disclosure preserved')
        require(read(out/'CONCEPT_PERMISSION_AUDIT.json')['TRAIN_only_proxy_generation_proven'] is False,'upstream unresolved preserved')
        write(out/'VALIDATION.json',dict(status='PASS_DELIVERY_CHECKS_NOT_FULL_IMAGE_AUDIT',
            source_AST_and_no_model_imports=True,old_inputs_hashes_unchanged=True,old_polarity_unchanged=True,
            all32_saved_prediction_cells_and_pair_deltas=True,all96_old_metrics_match=True,sample_SD_ddof=1,
            image_scan_status=report['image_scan_status'],checkpoint_file_hash_status=report['checkpoint_file_hash_status'],
            upstream_proxy_provenance='UNRESOLVED',TEST_pristine_blind_claim_allowed=False,GPU_used=False,
            new_TEST_performance_evaluation=False))
        print('PASS: AST/no models; old files and sealed polarity unchanged; 32 cells/paired differences; 96 metric checks; sample SD; honest pending states',flush=True)


if __name__=='__main__':main()

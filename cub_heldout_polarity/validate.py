"""Independent delivered-artifact checks; CPU only, no inference or training."""
import ast
import os
from .common import ROOT, PACKAGE, DEFAULT, require, read, rows, sha, setup, guard, write


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    out=DEFAULT;setup(out)
    original=read(out/'INPUT_SHA256.json')
    with guard(out,[ROOT/k for k in original]+[ROOT/'CUB_HELDOUT_POLARITY_REPORT.md'],[]) as audit:
        import numpy as np
        for path in PACKAGE.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
        seal=read(out/'SUMMARY_COMPLETE.json')
        require(seal['status']=='COMPLETE' and seal['sd_ddof']==1 and seal['GPU_used'] is False,'summary seal')
        for name,digest in seal['artifact_sha256'].items():require(sha(out/name)==digest,'summary artifact '+name)
        for name,digest in seal['source_sha256'].items():require(sha(ROOT/name)==digest,'source '+name)
        require(sha(ROOT/'CUB_HELDOUT_POLARITY_REPORT.md')==sha(out/'CUB_HELDOUT_POLARITY_REPORT.md')
                ==seal['root_report_sha256'],'root report mirror')
        for name,digest in original.items():require(sha(ROOT/name)==digest,'historical input unchanged '+name)
        per_seed=rows(out/'per_seed.csv');means=rows(out/'summary.csv');pairs=rows(out/'paired_per_seed.csv')
        pair_means=rows(out/'paired_summary.csv')
        require(len(per_seed)==len(pairs)==96 and len(means)==len(pair_means)==24,'all predeclared cells present')
        expected={'B':[905,908,904,911],'C':[907,906,914,903],'D':[933,934,915,928],'M':[938,937,923,938]}
        for item in per_seed:
            metric=float(item['R_sign']);violation=float(item['polarity_violation_rate'])
            n=int(item['valid_triples']);zeros=int(item['exact_zero_signed_q'])
            require(abs(metric+violation+zeros/n-1)<1e-12,'sign / violation / exact-zero partition')
            if item['partition']=='VAL1198':
                require(abs(float(item['Task_Accuracy'])-expected[item['method']][int(item['seed'])]/1198)<1e-12,'historical accuracy')
        columns=('partition','reference','method')
        for item in means:
            select=[r for r in per_seed if all(r[k]==item[k] for k in columns)]
            require(len(select)==4,'four seeds per mean')
            for metric in ('R_sign','R_align','delta_norm_mean','signed_q_mean','polarity_violation_rate','Task_Accuracy'):
                arr=np.array([float(r[metric]) for r in select])
                require(abs(arr.mean()-float(item[metric+'_mean']))<1e-12
                        and abs(arr.std(ddof=1)-float(item[metric+'_sample_SD']))<1e-12,'sample SD '+metric)
        lookup={tuple(r[k] for k in ('partition','reference','seed','method')):r for r in per_seed}
        for item in pairs:
            a,b=item['comparison'].split('-')
            left=lookup[item['partition'],item['reference'],item['seed'],a]
            right=lookup[item['partition'],item['reference'],item['seed'],b]
            require(left['valid_triples']==right['valid_triples'],'paired counts')
            for metric in ('R_sign','R_align','delta_norm_mean','signed_q_mean','polarity_violation_rate','Task_Accuracy'):
                require(abs(float(item[metric])-(float(left[metric])-float(right[metric])))<1e-12,'paired delta '+metric)
        for item in pair_means:
            select=[r for r in pairs if all(r[k]==item[k] for k in ('partition','reference','comparison'))]
            require(len(select)==4,'four seeds per paired mean')
            for metric in ('R_sign','R_align','delta_norm_mean','Task_Accuracy'):
                arr=np.array([float(r[metric]) for r in select])
                require(abs(arr.mean()-float(item[metric+'_mean']))<1e-12
                        and abs(arr.std(ddof=1)-float(item[metric+'_sample_SD']))<1e-12
                        and int((arr>0).sum())==int(item[metric+'_positive_seeds']),'paired sample SD / positive count')
        for path in (out/'figures').glob('*.pdf'):require(path.read_bytes().startswith(b'%PDF-'),'PDF file')
        for path in (out/'figures').glob('*.svg'):require('<svg ' in path.read_text(),'SVG file')
        table=(out/'supplement_tables.tex').read_text()
        require(table.count(r'\begin{table*}')==table.count(r'\end{table*}')==3,'LaTeX table environments')
        audit.clean()
        write(out/'VALIDATION.json',dict(status='PASS',AST_all_package_sources=True,
            all_historical_input_hashes_unchanged=True,all_output_hashes_match=True,
            all_96_per_seed_and_paired_cells_verified=True,sample_SD_ddof=1,
            PDF_and_SVG_signatures_checked=True,TEST_opened=False,GPU_used=False))
        print('PASS: source syntax; 96 per-seed + 96 paired rows; historical accuracy; paired deltas; sample SD; positive counts; artifacts; all old input hashes unchanged')


if __name__=='__main__':
    main()

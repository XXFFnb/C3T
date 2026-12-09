"""Verify the offline VAL1196 audit outputs and preservation seals."""
import csv
import hashlib
import json
from pathlib import Path
from itertools import product
from statistics import mean, stdev

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=Path(__file__).resolve().parent
DEFAULT=PACKAGE/'runs/sensitivity_v1'
FROZEN=ROOT/'cub_data_integrity/runs/audit_v1/FROZEN_POLARITY_PROTECTION.json'
METHODS={'B','C','D','M'}
PARTITIONS={'VAL1198','VAL1197','VAL1196'}
TASK_METRICS={'overall_accuracy_percent','task_macro_f1_percent','balanced_accuracy_percent'}
POL_METRICS={'R_sign','R_align','context_delta_norm_valid_mean','context_delta_norm_all_images_mean'}
REFERENCES={'fixed_B_Top1','fixed_B_Top3'}
COMPARISONS={'D-B','M-B','D-C','M-C'}
POL_PAIR_METRICS={'R_sign':'delta_R_sign','R_align':'delta_R_align',
                  'context_delta_norm_valid_mean':'delta_context_norm_valid_mean',
                  'context_delta_norm_all_images_mean':'delta_context_norm_all_images_mean'}


def require(condition,message):
    if not condition:
        raise RuntimeError('CUB_VAL1196_VALIDATE_STOP: '+message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def indexed(records,keys,expected,label):
    lookup={tuple(r[k] for k in keys):r for r in records}
    require(len(lookup)==len(records) and set(lookup)==set(expected),label+' unique complete grid')
    return lookup


def near(actual,expected,label):
    require(abs(float(actual)-float(expected))<1e-11,label)


def check_summaries(per,summary,keys,metrics):
    groups={tuple(r[k] for k in keys) for r in per}
    lookup=indexed(summary,keys,groups,'summary')
    for key in groups:
        group=[r for r in per if tuple(r[k] for k in keys)==key]
        require(len(group)==4 and {r['seed'] for r in group}=={'0','1','2','3'},'summary seed pairing')
        row=lookup[key]
        require(row['seeds']=='4','four seeds, not pooled image observations')
        for metric in metrics:
            values=[float(r[metric]) for r in group]
            near(row[metric+'_mean'],mean(values),'independent mean '+str((key,metric)))
            near(row[metric+'_sample_SD'],stdev(values),'independent sample SD '+str((key,metric)))
            if metric+'_positive_seeds' in row:
                require(int(row[metric+'_positive_seeds'])==sum(v>0 for v in values)
                        and int(row[metric+'_negative_seeds'])==sum(v<0 for v in values),
                        'positive and negative seed counts '+str((key,metric)))


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    args=parser.parse_args()
    out=args.run_dir.resolve()
    require(out.is_relative_to((PACKAGE/'runs').resolve()),'run directory must be within cub_val1196/runs')
    complete=read_json(out/'RUN_COMPLETE.json')
    require(complete.get('status')=='COMPLETE_OFFLINE_VAL1196_SENSITIVITY','run completion seal')
    require(complete.get('GPU_used') is False and complete.get('checkpoint_loaded') is False
            and complete.get('new_TEST_performance_evaluation') is False
            and complete.get('raw_TEST_data_or_attributes_read') is False,'execution boundary flags')
    for rel,digest in complete['input_sha256'].items():
        path=ROOT/rel
        require(path.is_file() and sha(path)==digest,'input changed or missing: '+rel)
    for name,digest in complete['artifact_sha256'].items():
        path=out/name
        require(path.is_file() and sha(path)==digest,'output artifact hash: '+name)

    mask=rows(out/'VAL1196_mask.csv')
    require(len(mask)==1198,'mask rows preserve original VAL1198 order')
    require(len({r['image_id'] for r in mask})==1198,'unique VAL IDs')
    source_val=[r for r in rows(ROOT/'cub_data_integrity/runs/audit_v1/image_index.csv') if r['split']=='VAL']
    require([(r['image_id'],r['class_id']) for r in mask]==[(r['image_id'],r['class_id']) for r in source_val],
            'mask identity/label order agrees with original audit')
    require([r['val_order'] for r in mask]==[str(i) for i in range(1198)],'original VAL row order')
    for r in mask:
        require(r['include_VAL1198']=='True'
                and r['include_VAL1197']==str(r['image_id']!='3310')
                and r['include_VAL1196']==str(r['image_id'] not in {'3310','10474'}),
                'all three masks follow only the predeclared identity rules')
    require([r['image_id'] for r in mask if r['include_VAL1196']=='True']
            ==[r['image_id'] for r in mask if r['image_id'] not in {'3310','10474'}],
            'VAL1196 mask is exactly the fixed ID rule')
    require(sum(r['include_VAL1198']=='True' for r in mask)==1198
            and sum(r['include_VAL1197']=='True' for r in mask)==1197
            and sum(r['include_VAL1196']=='True' for r in mask)==1196,'fixed mask cardinalities')
    require({r['image_id'] for r in mask if r['include_VAL1196']=='False'}=={'3310','10474'},
            'only the two predeclared IDs are excluded')

    task=rows(out/'task_per_seed.csv')
    task_summary=rows(out/'task_summary.csv')
    task_pairs=rows(out/'task_paired_per_seed.csv')
    task_pair_summary=rows(out/'task_paired_summary.csv')
    pol=rows(out/'polarity_per_seed.csv')
    pol_summary=rows(out/'polarity_summary.csv')
    pol_pairs=rows(out/'polarity_paired_per_seed.csv')
    pol_pair_summary=rows(out/'polarity_paired_summary.csv')
    require(len(task)==48 and len(task_summary)==12 and len(task_pairs)==48 and len(task_pair_summary)==12,
            'complete task method/seed/partition coverage')
    require(len(pol)==96 and len(pol_summary)==24 and len(pol_pairs)==96 and len(pol_pair_summary)==24,
            'complete polarity arm/seed/rival/partition coverage')
    require({r['partition'] for r in task}==PARTITIONS and {r['method'] for r in task}==METHODS,
            'task methods and partitions')
    require({r['partition'] for r in pol}==PARTITIONS and {r['method'] for r in pol}==METHODS
            and {r['reference'] for r in pol}=={'fixed_B_Top1','fixed_B_Top3'},'polarity references')
    require({int(r['seed']) for r in task}==set(range(4)) and {int(r['seed']) for r in pol}==set(range(4)),
            'FT0-FT3 coverage')
    seeds={'0','1','2','3'}
    task_lookup=indexed(task,('partition','seed','method'),product(PARTITIONS,seeds,METHODS),'task')
    pol_lookup=indexed(pol,('partition','reference','seed','method'),
                       product(PARTITIONS,REFERENCES,seeds,METHODS),'polarity')
    indexed(task_pairs,('partition','seed','comparison'),product(PARTITIONS,seeds,COMPARISONS),'task pairs')
    indexed(pol_pairs,('partition','reference','seed','comparison'),
            product(PARTITIONS,REFERENCES,seeds,COMPARISONS),'polarity pairs')
    for row in task:
        require(int(row['images'])==int(row['partition'][3:]),'task partition sample count')
        require(int(row['class_support_min'])>0 and int(row['correct'])<=int(row['images']),
                'all task classes retain support')
        near(row['overall_accuracy_percent'],100*int(row['correct'])/int(row['images']),
             'overall agrees with integer correct count')
    for row in task_pairs:
        method,base=row['comparison'].split('-')
        a=task_lookup[row['partition'],row['seed'],method]
        b=task_lookup[row['partition'],row['seed'],base]
        for metric in TASK_METRICS:
            near(row[metric.replace('_percent','_pp')],float(a[metric])-float(b[metric]),
                 'same-seed task subtraction')
        require(int(row['correct_delta'])==int(a['correct'])-int(b['correct']),'paired integer correct delta')
    for row in pol_pairs:
        method,base=row['comparison'].split('-')
        a=pol_lookup[row['partition'],row['reference'],row['seed'],method]
        b=pol_lookup[row['partition'],row['reference'],row['seed'],base]
        require(a['valid_triples']==b['valid_triples']==row['valid_triples'],'same paired polarity denominator')
        for original,paired_metric in POL_PAIR_METRICS.items():
            near(row[paired_metric],float(a[original])-float(b[original]),'same-seed polarity subtraction')
    check_summaries(task,task_summary,('partition','method'),TASK_METRICS)
    check_summaries(task_pairs,task_pair_summary,('partition','comparison'),
                    {m.replace('_percent','_pp') for m in TASK_METRICS})
    check_summaries(pol,pol_summary,('partition','reference','method'),POL_METRICS)
    check_summaries(pol_pairs,pol_pair_summary,('partition','reference','comparison'),POL_PAIR_METRICS.values())
    for row in task_summary:
        for metric in TASK_METRICS:
            require(metric+'_mean' in row and metric+'_sample_SD' in row,'task summary metric '+metric)
    for row in pol_summary:
        for metric in POL_METRICS:
            require(metric+'_mean' in row and metric+'_sample_SD' in row,'polarity summary metric '+metric)
    for row in pol:
        require(int(row['valid_triples'])>0 and int(row['zero_either_slots'])>=0
                and int(row['zero_either_slots'])<=int(row['valid_triples']),'polarity denominator/zero slots')
        require(int(row['images'])==int(row['partition'][3:]),'same polarity/task partition sample count')
        require(0<=float(row['R_sign'])<=1 and -1.000001<=float(row['R_align'])<=1.000001,
                'polarity metric range')
        base=pol_lookup[row['partition'],row['reference'],row['seed'],'B']
        require(row['valid_triples']==base['valid_triples'],'all arms share the fixed B mask')
    require(len(rows(out/'task_existing_metrics_crosscheck.csv'))==96,'all old task rows reproduced')
    require(len(rows(out/'polarity_existing_P0_crosscheck.csv'))==64,'sealed VAL1198/1197 P0 rows reproduced')
    p0audit=read_json(out/'P0_REAGGREGATION_AUDIT.json')
    require(p0audit.get('status')=='PASS_SEALED_P0_COORDINATES'
            and p0audit.get('fixed_B_rivals_recomputed_from_saved_B_logits') is True
            and p0audit.get('old_P0_files_unchanged') is True,'P0 reaggregation audit')
    proxy=read_json(out/'PROXY_PROVENANCE_FINDING.json')
    require(proxy.get('status')=='UNRESOLVED_NO_GENERATOR_RECEIPT'
            and proxy.get('TEST_attribute_values_opened') is False,'unresolved proxy provenance is disclosed')
    report=out/'CUB_VAL1196_SENSITIVITY.md'
    root_report=ROOT/'CUB_VAL1196_SENSITIVITY.md'
    require(report.is_file() and root_report.is_file() and report.read_bytes()==root_report.read_bytes(),
            'published report matches run-local copy')
    report_text=report.read_text(encoding='utf-8')
    for phrase in ('VAL1198','VAL1197','VAL1196','held-out polarity','TRAIN–VAL','unresolved',
                   'Paired task differences by FT seed','Paired polarity differences by FT seed'):
        require(phrase.casefold() in report_text.casefold(),'report missing section: '+phrase)
    tex=(out/'CUB_VAL1196_SUPPLEMENT.tex').read_text(encoding='utf-8')
    for label in ('tab:cub-val1196-task','tab:cub-val1196-paired','tab:cub-val1196-polarity',
                  'tab:cub-val1196-polarity-paired'):
        require(label in tex,'LaTeX output missing '+label)
    require(tex.count(r'\begin{table*}')==tex.count(r'\end{table*}')==4,'balanced LaTeX table environments')
    for part in PARTITIONS:
        require(tex.count(part)>=20,'LaTeX includes full task and both polarity comparisons for '+part)
    analysis=(out/'CUB_VAL1196_ANALYSIS.tex').read_text(encoding='utf-8')
    require(analysis in tex,'copyable English analysis is included with the tables')
    for phrase in ('Top-1 minus B','Top-3 minus B','Top-1 minus C','Top-3 minus C',
                   'provenance remains unresolved','replay tolerances were not met'):
        require(phrase in analysis,'English analysis disclosure '+phrase)

    from cub_data_integrity.common import protect_polarity
    require(protect_polarity()==read_json(FROZEN),'sealed original P0 inventory/hash unchanged')
    print('VALIDATION PASS: fixed masks, all seed/method outputs, prior crosschecks, P0 seal, and report/LaTeX integrity.')


if __name__=='__main__':
    main()

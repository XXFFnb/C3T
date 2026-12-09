"""Review existing TEST access/result records only; never evaluate TEST again."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import re
from .common import (ROOT,DEFAULT,HIST,PCE,MAIN,TOP3,read,rows,sha,require,write,csv_write,setup,Boundary)

EVIDENCE = [
    ROOT/'step4_final_evaluation.py',ROOT/'data/cub_loader.py',ROOT/'pce_sscbm_final_test/PRE_TEST_AUDIT.md',
    ROOT/'scientific_forensic_audit_20261104/DCGFS_EXPERIMENT_EVIDENCE_MATRIX.md',
    ROOT/'c3t_cvpr_materials/README.md',ROOT/'c3t_cvpr_materials/PROTOCOL_AND_LIMITATIONS.md',
    ROOT/'c3t_cvpr_materials/evidence/historical_test_reference_metrics.csv',
    ROOT/'c3t_cvpr_materials/evidence/frozen_test_B_D_metrics.csv',
    ROOT/'c3t_cvpr_materials/evidence/frozen_test_interpretation.json']


def paths():
    files=list(EVIDENCE)
    for base in (HIST,PCE):
        files.extend(base/n for n in ['TEST_ACCESS_STARTED.json','TEST_first_read_fingerprint.json',
            'access_audit.json','PREDICTIONS_COMPLETE.json'])
    files.extend([HIST/'FROZEN_PROTOCOL.json',HIST/'REPORT_COMPLETE.json',HIST/'report/TEST_metrics.csv',
        HIST/'report/TEST_interpretation.json',HIST/'report/TEST_REVIEW_SUMMARY.md',
        PCE/'FROZEN_BEFORE_TEST.json',PCE/'COMPLETE.json',PCE/'report/TEST_metrics.csv',PCE/'report/decision.json'])
    for p in sorted((ROOT/'final_evaluation_results').glob('*/evaluation_metadata.json')):
        files.extend([p,p.parent/'model_summary.csv'])
    return [p for p in files if p.exists()]


def mtime(p):
    return datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat()


def analyze(out):
    entries=[];metrics=[];groups=Counter();inputs={}
    for p in sorted((ROOT/'final_evaluation_results').glob('*/evaluation_metadata.json')):
        d=read(p)
        if d.get('dataset')!='CUB-200-2011' or d.get('script')!='step4_final_evaluation.py':continue
        name=p.parent.name;family=name.split('_cub')[0] if '_cub' in name else name.rsplit('_seed',1)[0]
        groups[family]+=1
        summary=p.parent/'model_summary.csv'
        require(summary.exists(),'metadata lacks executed result summary '+str(p))
        rr=rows(summary)
        require(rr,'empty old result CSV '+str(summary))
        row=dict(experiment=name,family=family,access_evidence='STEP4_EXECUTION_METADATA_PLUS_SAVED_RESULT_AND_TEST_LOADER_SOURCE',
            seed=d.get('seed',''),candidate_checkpoint=d.get('candidate_checkpoint',''),baseline_checkpoint=d.get('baseline_checkpoint',''),
            observed_metadata_mtime_UTC=mtime(p),time_evidence='FILESYSTEM_MTIME_ONLY_NOT_VERIFIED_ACCESS_TIMESTAMP',
            embedded_access_timestamp='NOT_RECORDED',metrics_recorded=';'.join(rr[0].keys()),
            metadata_path=str(p.relative_to(ROOT)),metadata_sha256=sha(p),
            summary_path=str(summary.relative_to(ROOT)),summary_sha256=sha(summary),
            influence_on_later_choice='old comparative panels available; exact human selection trace incomplete')
        entries.append(row)
        inputs.update({str(p.relative_to(ROOT)):sha(p),str(summary.relative_to(ROOT)):sha(summary)})
        for r in rr:
            for k,v in r.items():
                try:number=float(v)
                except (ValueError,TypeError):continue
                if any(t in k.lower() for t in ('acc','f1','rate')):
                    metrics.append(dict(experiment=name,model=r.get('model',''),metric=k,value=number,
                                        source=str(summary.relative_to(ROOT)),new_evaluation=False))
    fixed=[]
    for name,base,freeze in [('PCE_F0_B_P1',PCE,'FROZEN_BEFORE_TEST.json'),('C3T_B_D',HIST,'FROZEN_PROTOCOL.json')]:
        marker=read(base/'TEST_ACCESS_STARTED.json');frozen=read(base/freeze);audit=read(base/'access_audit.json')
        entry=dict(experiment=name,models=marker['models'],observed_marker_mtime_UTC=mtime(base/'TEST_ACCESS_STARTED.json'),
            time_evidence='FILESYSTEM_MTIME_ONLY_NOT_VERIFIED_ACCESS_TIMESTAMP',embedded_access_timestamp='NOT_RECORDED',
            source=str((base/'TEST_ACCESS_STARTED.json').relative_to(ROOT)),source_sha256=sha(base/'TEST_ACCESS_STARTED.json'),
            freeze_source=str((base/freeze).relative_to(ROOT)),freeze_sha256=sha(base/freeze),
            old_performance_metrics_path=str((base/'report/TEST_metrics.csv').relative_to(ROOT)),
            status='EXISTING_FIXED_CHECKPOINT_TEST_REVIEW',new_evaluation=False,
            pristine_blind_TEST_claim_allowed=False)
        fixed.append(entry)
        for r in rows(base/'report/TEST_metrics.csv'):
            for k,v in r.items():
                if k in {'model','condition'}:continue
                try:number=float(v)
                except (TypeError,ValueError):continue
                metrics.append(dict(experiment=name,model=r.get('model',r.get('condition','')),metric=k,value=number,
                    source=str((base/'report/TEST_metrics.csv').relative_to(ROOT)),new_evaluation=False))
    csv_write(out/'historical_TEST_step4_experiments.csv',entries)
    csv_write(out/'historical_TEST_metric_inventory.csv',metrics)
    csv_write(out/'historical_TEST_fixed_reviews.csv',fixed)
    influence=[
        dict(scope='legacy_step4_series',finding='TEST performance was measured and compared repeatedly',
             evidence='136 directory count is discovered dynamically; not 136 independent access events; model summaries include task/concept/target-base metrics'),
        dict(scope='legacy_research_decisions',finding='Existing reports contain comparative gates; exact counterfactual influence on later choices cannot be reconstructed',
             evidence='forensic evidence matrix documents TEST/VAL distinction; complete parameter-selection or private deliberation logs are absent'),
        dict(scope='PCE_fixed_review',finding='F0/B/P1 frozen before that review; later projects still occur after historical exposure',
             evidence='FROZEN_BEFORE_TEST + TEST_ACCESS_STARTED + completed metrics; documentary protocol cannot erase pre-existing exposure'),
        dict(scope='C3T_fixed_review',finding='B/D frozen review explicitly disallows later model/parameter selection from its result',
             evidence='TEST_interpretation.json and FROZEN_PROTOCOL; current audit cannot independently prove every later human decision obeyed it'),
        dict(scope='current_main_16_endpoints',finding='training receipts report zero TEST access; same-StageA FT replication is not new blind TEST',
             evidence='endpoint_permission_and_budget_audit.csv; later timestamps alone neither prove nor exclude indirect adaptation'),
        dict(scope='TEST_independence',finding='PRISTINE_BLIND_TEST_CLAIM_DISALLOWED',
             evidence='Repeated historic exposure confirmed; indirect influence and unlogged/deleted/off-machine accesses remain unresolved')]
    csv_write(out/'historical_TEST_influence_assessment.csv',influence)
    files=paths()
    result=dict(status='CONFIRMED_HISTORICAL_TEST_EXPOSURE',step4_experiment_directories=len(entries),
        step4_families=dict(groups),step4_mtime_range_UTC=[min(r['observed_metadata_mtime_UTC'] for r in entries),
                                                       max(r['observed_metadata_mtime_UTC'] for r in entries)],
        timestamp_limit='no embedded trusted wall-clock access times; observed filesystem mtime only, can change on copy/restore',
        fixed_reviews=fixed,all_project_accesses_exhaustively_proven=False,
        private_or_deleted_or_off_machine_access_excluded=False,indirect_model_selection_influence_excluded=False,
        pristine_blind_TEST_claim_allowed=False,new_TEST_dataset_opened=False,new_TEST_performance_evaluation=False,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},influence_assessment=influence,
        search_scope='curated freeze/access/completion/metrics records + final_evaluation_results/*/evaluation_metadata.json; copies and source_snapshot trees not counted as events')
    write(out/'HISTORICAL_TEST_AUDIT.json',result)
    return result


def search_records(out):
    """Owner-side broad text-only discovery; hits are NOT classified as executed access."""
    scope=[p for p in ROOT.iterdir() if p.is_dir() and (p.name.startswith(('c3t','pce','bp1')) or p.name in {
        'clean_baseline','run_logs','diagnostic_results','final_evaluation_results','experiment_records',
        'scientific_forensic_audit_20261104','submission_review_20261104','synthesis_gradient_final'})]
    ignored={'source_snapshot','source_snapshots','raw_results','records','.cache','runtime','__pycache__','archives',
             'assets','reference','figures'}
    candidates=[];skipped=[]
    for root in scope:
        import os
        for folder,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in ignored]
            for name in files:
                p=Path(folder)/name
                if p.suffix.lower() not in {'.json','.jsonl','.log','.md','.txt'}:continue
                if p.stat().st_size>16*1024*1024:
                    skipped.append(dict(path=str(p.relative_to(ROOT)),reason='text_file_over_16MiB'));continue
                candidates.append(p)
    allowed=candidates+[ROOT/'CUB_DATA_INTEGRITY_AUDIT.md']
    with Boundary(out,'HISTORY_TEXT_DISCOVERY',allowed):
        pattern=re.compile(r'test\.pkl|TEST_ACCESS_STARTED|["\x27](?:TEST_opened|test_accessed)["\x27]\s*:\s*true|'
                           r'pristine_blind_TEST_claim_allowed|historical_project_TEST_exposure',re.I)
        hits=[]
        for p in candidates:
            for n,line in enumerate(p.read_text(errors='replace').splitlines(),1):
                if pattern.search(line):hits.append(dict(path=str(p.relative_to(ROOT)),line=n,excerpt=line[:700],
                    evidence_class='REFERENCE_HIT_REQUIRES_REVIEW_NOT_PROVEN_EXECUTED_ACCESS'))
        csv_write(out/'historical_TEST_text_discovery.csv',hits,fields=['path','line','excerpt','evidence_class'])
        write(out/'HISTORY_DISCOVERY.json',dict(status='COMPLETE_BOUNDED_TEXT_SEARCH',files_scanned=len(candidates),
            reference_hits=len(hits),roots=[str(p.relative_to(ROOT)) for p in scope],skipped=skipped,
            raw_TEST_data_read=False,performance_evaluated=False,unlogged_accesses_excluded=False))
        print('HISTORY_TEXT_DISCOVERY',len(candidates),'files;',len(hits),'reference hits, not access events',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--discover-only',action='store_true',help='separate broad text-only record search; no event-count claims')
    args=parser.parse_args();out=setup(args.run_dir)
    if args.discover_only:
        search_records(out)
        return
    with Boundary(out,'HISTORICAL_RECORD_REVIEW',paths()):
        result=analyze(out)
        print('HISTORICAL_REVIEW',result['step4_experiment_directories'],'Step4 result directories, 2 fixed reviews; no new TEST evaluation')


if __name__=='__main__':
    main()

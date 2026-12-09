"""CPU-only review of BOTH completed throughput probes, retaining every measured batch.

This corrects the time estimand, not training: batch P95 is diagnostic, whereas
total work is a sum of batch times. The slowest five-batch block is a stress
planning rate, still multiplied by the unchanged 25% total-budget margin.
"""
import argparse
import math
import statistics
import time
from pathlib import Path
from .common import *

LEGACY_SOURCE_DIGEST = 'c75fc92e2a4bd5c8989193ec1e843af138bcd47c7425e4874184eefed287b51f'
POLICY_ONLY_FILES = {'awa2_c3t_fast/timing_review.py','awa2_c3t_fast/lineage.py','awa2_c3t_fast/workflow_cpu.py',
                     'awa2_c3t_fast/native_guard_cpu.py'}
# Exact source transitions for the reviewed audit-only repair. These files are
# NOT generally exempt from benchmark provenance checking.
AUDIT_ONLY_TRANSITIONS = {
    'awa2_c3t_fast/guard.py': (
        'a2a1b935b00a9f056edfbf373b6237a938a0a75273fb3b97276f7f90bd8ca45e',
        'e0218a64812de8f01037b6308b4887c4909003639c2829da1d816eae797cf413'),
    'awa2_c3t_fast/stagea.py': (
        '2016b0ac71813970657118608a94d1e96f848c48b5f0ac0285e4472fa7af3e7d',
        '8e7dae9b3460d5b4fa2d5fd9a2450e34fd1e5ae3242c79b61119b54c9015bfd5')}
POLICY = 'ALL_RUNS_THROUGHPUT_BLOCK5_STRESS_V2'


def source_compatible(report):
    current,previous = source_identity(),report['source']
    if previous==current:
        return True
    # Preserve existing owner GPU evidence only for this exact reviewed release
    # and exact audit repair, never for arbitrary guard/entrypoint edits.
    normalized = dict(current)
    for path,(old,new) in AUDIT_ONLY_TRANSITIONS.items():
        if current.get(path)!=new or previous.get(path)!=old:
            return False
        normalized[path] = old
    return (digest(previous)==LEGACY_SOURCE_DIGEST and
        {k:v for k,v in previous.items() if k not in POLICY_ONLY_FILES}==
        {k:v for k,v in normalized.items() if k not in POLICY_ONLY_FILES})


def aggregate_times(series):
    require(len(series)>=2,'review requires both probes, not the fastest individual run')
    means,blocks,all_values = [],[],[]
    for values in series:
        require(len(values)>=20 and all(math.isfinite(x) and x>0 for x in values),'invalid/incomplete timing series')
        means.append(statistics.mean(values))
        all_values.extend(values)
        blocks.extend(statistics.mean(values[i:i+5]) for i in range(0,len(values),5))
    pooled = statistics.mean(all_values)
    uncertainty = 2*statistics.stdev(blocks)/math.sqrt(len(blocks)) if len(blocks)>1 else 0.
    planning = max(max(means),pooled+uncertainty,max(blocks))
    return dict(policy=POLICY,run_count=len(series),batch_count=len(all_values),block_size=5,
        per_run_means=means,pooled_mean_seconds=pooled,block_means=blocks,
        slowest_block_mean_seconds=max(blocks),descriptive_two_SE_allowance=uncertainty,
        planning_seconds_per_batch=planning,all_measurements_retained=True,
        probabilistic_confidence_bound_claimed=False,
        note='P95 is retained separately, not assigned to every future batch; planning uses worst observed block plus total margin')


def validate_reports(reports):
    from .switch_plan import evidence_mode
    require(len(reports)>=2,'two timing reports required')
    for r in reports:
        require(r['status']=='COMPLETE_BENCHMARK_ONLY_ZERO_UPDATES' and r['optimizer_updates']==0
                and not r['VAL_opened'] and not r['TEST_opened'] and r['benchmark_only']
                and r['protected']==protected_identity() and source_compatible(r),'untrusted benchmark or changed execution code')
        require(evidence_mode(r)[0]=='OWNER_DECLARED_EXCLUSIVE','review requires owner-declared exclusive measurements')
        values = r['loop']['measured_batch_seconds']
        require(len(values)==r['loop']['completed_measured_batches']
                and abs(statistics.mean(values)-r['mean_seconds'])<1e-10,'timing series does not match report')
        require(r['settings']==reports[0]['settings'] and r['environment']==reports[0]['environment'],
                'probes must use identical runtime settings and environment')


def review_comparison(approval,out):
    from .switch_plan import compare_times
    require(approval['timing_policy']==POLICY,'unknown throughput review policy')
    reports = []
    for item in approval['timing_evidence']:
        path = Path(item['copy']).resolve()
        require(path.is_relative_to(out/'timing_evidence') and sha(path)==item['sha256'],'copied timing evidence changed')
        reports.append(read_json(path))
    validate_reports(reports)
    aggregate = aggregate_times([r['loop']['measured_batch_seconds'] for r in reports])
    require(aggregate==approval['aggregate_timing'],'timing aggregation changed')
    require(approval['original_unavailable'],'this review is for two fresh100-epoch alternatives')
    old_rate = min(r['original_before']['reference_seconds_per_update'] for r in reports)
    old_restart = 46500*old_rate*.9  # Keep the original10% favorable discount.
    checkpoint_seconds = max(r['checkpoint_proxy']['seconds'] for r in reports)
    return compare_times(old_restart,aggregate['planning_seconds_per_batch'],checkpoint_seconds,**approval['timing_budgets'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,action='append',required=True)
    parser.add_argument('--run-dir',type=Path,default=PACKAGE/'runs/stagea_restart_throughput_v3')
    args = parser.parse_args()
    from .runtime import cpu_gate
    cpu_gate()
    require(not (LIVE/'stagea/AwA2_stagea0_epoch100.pt').exists(),'original final checkpoint exists; review reuse')
    paths = [p.resolve() for p in args.benchmark]
    require(len(paths)==len(set(paths))>=2 and all(p.is_relative_to(PACKAGE/'runs') for p in paths),'distinct isolated benchmark reports required')
    reports = [read_json(p) for p in paths]
    require(len({sha(p) for p in paths})==len(paths),'duplicate copies of one probe are not independent runs')
    validate_reports(reports)
    out = output_dir(args.run_dir)
    require(not (out/'stagea').exists() and not (out/'SWITCH_APPROVAL.json').exists(),'new immutable training directory required')
    evidence_dir = out/'timing_evidence'
    evidence_dir.mkdir(exist_ok=False)
    entries = []
    for i,path in enumerate(paths):
        data = path.read_bytes()
        copy = evidence_dir/f'probe_{i}.json'
        copy.write_bytes(data)
        entries.append(dict(original=str(path),copy=str(copy),sha256=sha(copy)))
    value = dict(source=source_identity(),protected=protected_identity(),timing_policy=POLICY,
        benchmark=entries[-1]['copy'],benchmark_sha256=entries[-1]['sha256'],
        baseline_source=entries[0]['copy'],baseline_sha256=entries[0]['sha256'],
        original_uninterfered_baseline=reports[0]['original_before'],original_unavailable=True,
        evidence_mode='OWNER_DECLARED_EXCLUSIVE',accepted_concurrent_scenario=False,
        timing_evidence=entries,aggregate_timing=aggregate_times([r['loop']['measured_batch_seconds'] for r in reports]),
        batch_P95_diagnostics=[r['p95_seconds'] for r in reports],
        original_restart_reference_discount=.9,optimizer_updates=0,VAL_opened=False,TEST_opened=False,
        timing_budgets=dict(prepare_seconds=900.,native_seconds=300.,optimizer_seconds=.02,
                           epoch_audit_seconds=2.,safety_factor=1.25),
        created_at_unix=time.time(),policy_change_is_timing_only=True,
        legacy_source_compatibility='exact pinned execution release plus SHA-pinned read-only audit snapshot and delayed native PASS repair')
    value['comparison'] = review_comparison(value,out)
    value['status']='APPROVED_TIMING_FOR_FRESH_STAGEA' if value['comparison']['approve_switch'] else 'NO_TIMING_APPROVAL'
    atomic_json(out/'THROUGHPUT_REVIEW.json',value)
    if value['comparison']['approve_switch']:
        atomic_json(out/'SWITCH_APPROVAL.json',value)
    print(json.dumps(dict(status=value['status'],run_dir=str(out),aggregate=value['aggregate_timing'],
        batch_P95=value['batch_P95_diagnostics'],comparison=value['comparison']),indent=2))


if __name__=='__main__':
    main()

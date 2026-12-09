"""CPU timing comparison. Shared GPU timing is explicitly conditional; no performance scores are used."""
import argparse
import math
import time
from pathlib import Path
from .common import *


def compare_times(remaining_seconds,fast_seconds,checkpoint_seconds,*,prepare_seconds=900,
                  native_seconds=300,optimizer_seconds=.02,epoch_audit_seconds=2,safety_factor=1.25):
    require(all(math.isfinite(x) and x>=0 for x in (remaining_seconds,fast_seconds,checkpoint_seconds,
            prepare_seconds,native_seconds,optimizer_seconds,epoch_audit_seconds)), 'invalid timing budget')
    require(safety_factor>=1.2,'at least20% uncertainty allowance required')
    updates = 46500
    #92 intermediate checkpoints +100 epoch boundaries +1 final; no epoch reduction.
    checkpoint_count = sum(u%465 != 0 for u in range(500,46501,500))+100+1
    setup = prepare_seconds+native_seconds
    serialization = checkpoint_count*checkpoint_seconds
    audits = 100*epoch_audit_seconds
    training = updates*(fast_seconds+optimizer_seconds)
    upper = safety_factor*(setup+serialization+audits+training)
    minimum_saving = max(3600,remaining_seconds*.15)
    target = remaining_seconds-minimum_saving
    safe_limit = (target/safety_factor-setup-serialization-audits)/updates-optimizer_seconds
    return dict(original_remaining_seconds=remaining_seconds,
        raw_break_even_seconds_per_batch=remaining_seconds/updates,
        conservative_max_benchmark_seconds_per_batch=max(0,safe_limit),
        new_StageA_updates=updates,new_StageA_epochs=100,checkpoint_count=checkpoint_count,
        preparation_and_native_seconds=setup,optimizer_overhead_seconds_per_update=optimizer_seconds,
        optimizer_overhead_is_assumed_not_measured=True,checkpoint_seconds_per_save=checkpoint_seconds,
        checkpoint_total_seconds=serialization,epoch_audit_total_seconds=audits,
        estimated_new_compute_plus_optimizer_seconds=training,
        safety_factor=safety_factor,fast_total_upper_seconds=upper,
        minimum_required_saving_seconds=minimum_saving,estimated_saving_seconds=remaining_seconds-upper,
        approve_switch=(upper<=target and safe_limit>0),
        common_downstream='same frozen cache +16 FT +final VAL; cancels in StageA-only choice, absolute time unmeasured')


def remaining_from_baseline(snapshot,now=None):
    now = time.time() if now is None else now
    # Do not reward the replacement for slowing/stopping the old job during its
    # benchmark. Compare to the original's counterfactual finish BEFORE probing.
    return max(0,snapshot['remaining_seconds']-(now-snapshot['sampled_at_unix']))


def refresh_comparison(approval,report,now=None):
    b = approval['timing_budgets']
    if approval.get('original_unavailable',False):
        snapshot = approval['original_uninterfered_baseline']
        remaining = 46500*snapshot['reference_seconds_per_update']*.9
    else:
        remaining = remaining_from_baseline(approval['original_uninterfered_baseline'],now)
    return compare_times(remaining,report['conservative_seconds'],report['checkpoint_proxy']['seconds'],**b)


def evidence_mode(report,accept_concurrent=False):
    require(report['loop']['completed_measured_batches']>=20
            and report['environment_match']['same_GPU_model']
            and report['environment_match']['software_FP32_match'],'at least20 batches on matching GPU/software required')
    if report['sharing']=='exclusive' and report['owner_declared_exclusive']:
        return 'OWNER_DECLARED_EXCLUSIVE',1.25
    require(report['sharing']=='concurrent' and accept_concurrent,
            'concurrent speed is provisional unless owner explicitly accepts the2x time-budget scenario')
    return 'OWNER_ACCEPTED_CONCURRENT_2X_SCENARIO_NOT_EXCLUSIVE_SPEED',2.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path)
    parser.add_argument('--baseline-benchmark',type=Path,help='Earlier concurrent probe baseline if old job is now stopped by owner')
    parser.add_argument('--run-dir',type=Path,default=PACKAGE/'runs/stagea_switch_v2')
    parser.add_argument('--remaining-hours',type=float,help='Scenario only; cannot authorize formal training')
    parser.add_argument('--fast-seconds',type=float,help='Scenario only, not a measured result')
    parser.add_argument('--checkpoint-seconds',type=float,default=2.)
    parser.add_argument('--prepare-minutes',type=float,default=15.)
    parser.add_argument('--native-minutes',type=float,default=5.)
    parser.add_argument('--optimizer-overhead-ms',type=float,default=20.)
    parser.add_argument('--epoch-audit-seconds',type=float,default=2.)
    parser.add_argument('--safety-factor',type=float,default=1.25)
    parser.add_argument('--accept-concurrent-upper-bound',action='store_true',
                        help='Owner explicitly accepts conditional shared-GPU evidence; requires at least2x time budget')
    parser.add_argument('--original-unavailable',action='store_true',
                        help='Owner confirms original stopped/exited without checkpoint: compare BOTH fresh100 runs, not waiting')
    args = parser.parse_args()
    budgets = dict(prepare_seconds=args.prepare_minutes*60,native_seconds=args.native_minutes*60,
        optimizer_seconds=args.optimizer_overhead_ms/1000,epoch_audit_seconds=args.epoch_audit_seconds,
        safety_factor=args.safety_factor)
    if args.benchmark is None:
        require(args.remaining_hours is not None and args.fast_seconds is not None,'scenario needs remaining hours and assumed fast seconds')
        value = compare_times(args.remaining_hours*3600,args.fast_seconds,args.checkpoint_seconds,**budgets)
        print(json.dumps(dict(status='SCENARIO_ONLY_NO_TRAINING_AUTHORIZATION',comparison=value),indent=2))
        return
    require(args.remaining_hours is None and args.fast_seconds is None, 'measured decision cannot override live baseline with scenario values')
    path = args.benchmark.resolve()
    require(path.is_relative_to(PACKAGE/'runs'),'benchmark must be from isolated package runs')
    report = read_json(path)
    require(report['status']=='COMPLETE_BENCHMARK_ONLY_ZERO_UPDATES' and report['optimizer_updates']==0
            and not report['VAL_opened'] and not report['TEST_opened'] and report['source']==source_identity()
            and report['protected']==protected_identity(),'invalid/stale benchmark evidence')
    baseline = report['original_before']
    baseline_source = path
    if args.baseline_benchmark:
        baseline_source = args.baseline_benchmark.resolve()
        require(baseline_source.is_relative_to(PACKAGE/'runs'),'baseline path outside isolated package')
        earlier = read_json(baseline_source)
        require(earlier['source']==source_identity() and earlier['protected']==report['protected']
                and earlier['status']=='COMPLETE_BENCHMARK_ONLY_ZERO_UPDATES','baseline source/data mismatch')
        baseline = earlier['original_before']
    if args.original_unavailable:
        require(not (LIVE/'stagea/AwA2_stagea0_epoch100.pt').exists(),
                'original final checkpoint exists; review reuse instead of discarding it')
        require(baseline['reference_seconds_per_update']>0,'historical observed update rate unavailable')
    else:
        require(baseline['log_age_seconds']<=120,'baseline stale: confirm --original-unavailable if stopped without checkpoint')
    out = output_dir(args.run_dir)
    accepted_mode = None
    if report['sharing']=='exclusive' or args.accept_concurrent_upper_bound:
        accepted_mode,minimum_factor = evidence_mode(report,args.accept_concurrent_upper_bound)
        budgets['safety_factor']=max(budgets['safety_factor'],minimum_factor)
    value = dict(source=source_identity(),protected=protected_identity(),benchmark=str(path),
        benchmark_sha256=sha(path),baseline_source=str(baseline_source),baseline_sha256=sha(baseline_source),
        original_uninterfered_baseline=baseline,timing_budgets=budgets,created_at_unix=time.time(),
        GPU_exclusivity='owner declaration, not independently verified',
        accepted_concurrent_scenario=args.accept_concurrent_upper_bound,evidence_mode=accepted_mode,
        original_unavailable=args.original_unavailable,
        comparison_basis=('BOTH_RESTART100_NO_RECOVERABLE_PROGRESS' if args.original_unavailable else 'KEEP_ORIGINAL_REMAINING'),
        original_restart_reference_discount=.9 if args.original_unavailable else None,
        original_logged_updates_not_recoverable=baseline['updates'] if args.original_unavailable else None,
        optimizer_updates=0,VAL_opened=False,TEST_opened=False)
    value['comparison'] = refresh_comparison(value,report)
    enough = report['loop']['completed_measured_batches']>=20
    exclusive = report['sharing']=='exclusive' and report['owner_declared_exclusive']
    same_hardware = report['environment_match']['same_GPU_model']
    if value['comparison']['approve_switch'] and enough and accepted_mode and same_hardware:
        value['status']='APPROVED_TIMING_FOR_FRESH_STAGEA'
        require(not (out/'stagea').exists(),'cannot change the switch plan after StageA training starts')
        require(not (out/'SWITCH_APPROVAL.json').exists(),'immutable approval already exists; use a new run')
        atomic_json(out/'SWITCH_APPROVAL.json',value)
    else:
        value['status']=('CANDIDATE_NEEDS_EXCLUSIVE_SPEED_OR_OWNER_2X_SCENARIO' if value['comparison']['approve_switch']
                         else 'INCONCLUSIVE_SHARED_GPU_TIMING' if report['sharing']=='concurrent'
                         else 'KEEP_ORIGINAL_BY_CURRENT_CONSERVATIVE_TIMING')
        value['reasons']=dict(enough_batches=enough,exclusive_owner_declaration=exclusive,same_GPU_model=same_hardware)
        atomic_json(out/('TIMING_COMPARISON_'+str(time.time_ns())+'.json'),value)
    print(json.dumps(value,indent=2))


if __name__ == '__main__':
    main()

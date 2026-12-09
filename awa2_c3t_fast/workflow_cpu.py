"""New-switch/benchmark/evaluation CPU fixtures. No real images, weights or GPU use."""
import ast
from pathlib import Path


def run_checks(case,rows,contract,knn):
    import copy
    import numpy as np
    import torch
    from .common import PACKAGE,PREPARED,ROOT,require
    from .preflight import tiny_factory,assert_tree_equal
    from awa2_c3t_generalization.stagea_model import construct_core
    from .models import use_single_pass
    from .data import StageAImages,CommittedSampler,loader_for,schedule_for,canonical_views,canonical_primary,FeatureImages
    from .benchmark_only import run_e2e,checkpoint_proxy
    from .switch_plan import compare_times,remaining_from_baseline,evidence_mode,refresh_comparison
    from .evaluate import seal_models,evaluation_guard,write_csv
    from .metrics import compute_metrics,summarize,METRICS
    from .timing_review import aggregate_times,source_compatible
    from .common import source_identity
    source = source_identity()
    require(source_compatible(dict(source=source)), 'current execution identity rejected')
    changed = dict(source)
    changed['awa2_c3t_fast/models.py'] = 'unreviewed-model-change'
    require(not source_compatible(dict(source=changed)), 'timing review accepted changed model code')
    aggregate = aggregate_times([[.25,1.05]*10,[.25,1.05]*20])
    require(aggregate['batch_count']==60 and abs(aggregate['pooled_mean_seconds']-.65)<1e-12
            and aggregate['planning_seconds_per_batch']>=.73
            and aggregate['planning_seconds_per_batch']<1.05,'throughput/block stress estimator incorrect')
    stressed = aggregate_times([[.25,1.05]*10,[10.]*5+[.25,1.05]*18])
    require(stressed['planning_seconds_per_batch']>=10.,'tail blocks must not be discarded to obtain approval')

    # Benchmark must not contain any optimizer/scheduler step call. Also tripwire
    # actual SGD/Adam.step while executing the same timing/checkpoint code on CPU.
    tree = ast.parse((PACKAGE/'benchmark_only.py').read_text())
    require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='step'
                    for n in ast.walk(tree)), 'benchmark source has a step() call')
    model = use_single_pass(construct_core(tiny_factory,np.ones(85,np.float32)))
    before = copy.deepcopy(model.state_dict())
    feature_images = FeatureImages(rows)
    for i in range(3):
        _,rv,dv = feature_images[i]
        primary,dino = canonical_primary(rows[i]['path'])
        assert_tree_equal(primary,rv[0]);assert_tree_equal(dino,dv[0])
    data = StageAImages(rows,contract,knn)
    schedule = schedule_for(len(rows),1,0)
    sampler = CommittedSampler(schedule,4,True)
    options = dict(num_workers=0,persistent_workers=False,pin_memory=False,prefetch_factor=2)
    loader = loader_for(data,sampler,options,torch.Generator().manual_seed(1))
    original_sgd,original_adam = torch.optim.SGD.step,torch.optim.Adam.step
    def forbidden_step(*args,**kwargs):
        raise AssertionError('zero-update benchmark executed optimizer.step')
    torch.optim.SGD.step = torch.optim.Adam.step = forbidden_step
    try:
        timing = run_e2e(model,loader,sampler,torch.device('cpu'),warmup=1,batches=2,max_seconds=30,diagnostic_every=2)
        proxy_dir = case/'benchmark_proxy'
        proxy_dir.mkdir()
        proxy = checkpoint_proxy(model,proxy_dir,schedule,options)
    finally:
        torch.optim.SGD.step,torch.optim.Adam.step = original_sgd,original_adam
    assert_tree_equal(before,model.state_dict())
    require(timing['completed_measured_batches']==2 and timing['optimizer_updates']==0
            and len(timing['consumed_TRAIN_indices'])==12 and not timing['optimizer_step_timed']
            and proxy['optimizer_updates']==0 and not proxy['usable_for_resume'],'CPU benchmark fixture budget mismatch')
    from .common import atomic_json
    from .runtime import native_gate
    benchmark_receipt = case/'BENCHMARK_RECEIPT_FIXTURE_NOT_NATIVE.json'
    atomic_json(benchmark_receipt,dict(status='COMPLETE_BENCHMARK_ONLY_ZERO_UPDATES',identity=dict(fixture=True),
                                     optimizer_updates=0,benchmark_only=True))
    try:
        native_gate(benchmark_receipt,dict(fixture=True))
    except RuntimeError:
        pass
    else:
        raise AssertionError('benchmark receipt incorrectly accepted as formal native gate')
    # Preserve the historical original budget even when restarting from scratch.
    fast = compare_times(14*3600,.5,2)
    slow = compare_times(14*3600,1.1,2)
    require(fast['approve_switch'] and not slow['approve_switch'] and fast['checkpoint_count']==193
            and fast['new_StageA_updates']==46500 and fast['new_StageA_epochs']==100,'switch decision arithmetic')
    threshold = fast['conservative_max_benchmark_seconds_per_batch']
    require(compare_times(14*3600,threshold-1e-6,2)['approve_switch']
            and not compare_times(14*3600,threshold+1e-6,2)['approve_switch'],'conservative threshold boundary')
    require(remaining_from_baseline(dict(remaining_seconds=1000,sampled_at_unix=100),now=300)==800,
            'benchmark delay must not inflate original counterfactual remaining time')
    shared = dict(sharing='concurrent',owner_declared_exclusive=False,loop=dict(completed_measured_batches=20),
                  environment_match=dict(same_GPU_model=True,software_FP32_match=True))
    try:
        evidence_mode(shared)
    except RuntimeError:
        pass
    else:
        raise AssertionError('shared measurement silently treated as exclusive')
    require(evidence_mode(shared,True)[1]==2.,'accepted concurrent scenario requires2x uncertainty factor')
    unavailable = dict(original_unavailable=True,original_uninterfered_baseline=dict(reference_seconds_per_update=2.),
        timing_budgets=dict(prepare_seconds=900,native_seconds=300,optimizer_seconds=.02,
                           epoch_audit_seconds=2,safety_factor=1.25))
    restarted = refresh_comparison(unavailable,dict(conservative_seconds=.6,checkpoint_proxy=dict(seconds=2)),now=9999999999)
    require(restarted['original_remaining_seconds']==46500*2*.9 and restarted['approve_switch'],
            'stopped/unsaved original must compare full restarts, never assume52 recoverable epochs')

    empty = case/'missing_final_model'
    empty.mkdir()
    from unittest.mock import patch
    try:
        # Mock only the CPU fixture's unrelated input receipt, not the model seal.
        # Never create a fake real-data PASS or training completion artifact.
        with patch('awa2_c3t_fast.runtime.prepared_identity',return_value='CPU_FIXTURE_NOT_FORMAL'):
            seal_models(empty,'synthetic-unused')
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('missing final model did not stop before VAL')
    policy = evaluation_guard(case,None)
    policy.log.mkdir(parents=True,exist_ok=False)
    def denied(path):
        try:
            policy.audit('open',(str(path),'r',0))
        except PermissionError:
            return
        raise AssertionError('evaluation policy accepted forbidden input: '+str(path))
    denied(PREPARED/'VAL.csv')
    policy.phase='EVALUATION_ONLY'
    policy.all16_sealed=True  # Simulated audit event only: never open real VAL.
    policy.audit('open',(str(PREPARED/'VAL.csv'),'r',0))
    denied(PREPARED/'TEST.csv')
    denied(ROOT/'data/AwA2/Animals_with_Attributes2/predicate-matrix-binary.txt')
    labels = np.arange(50)
    concepts = (labels[:,None]+np.arange(85))%2
    perfect = compute_metrics(labels,labels,concepts,concepts)
    wrong = compute_metrics(labels,(labels+1)%50,concepts,1-concepts)
    require(all(perfect[m]==100 and wrong[m]==0 for m in METRICS),'fixed metric definitions differ from known cases')
    metrics = [dict(seed=s,arm=a,**{m:50+s+'BCDM'.index(a) for m in METRICS})
               for s in range(4) for a in 'BCDM']
    summary,paired,paired_summary = summarize(metrics)
    first = next(r for r in summary if r['arm']=='B')
    require(first['mean_percent']==51.5 and abs(first['sample_std_percent']-np.std([50,51,52,53],ddof=1))<1e-12,
            'four-seed sample std definition differs')
    require(all(r['mean_percentage_points']==2 and r['sample_std_percentage_points']==0
                for r in paired_summary if r['comparison']=='D-B'),'paired differences must be seed matched')
    try:
        summarize(metrics[:-1])
    except RuntimeError:
        pass
    else:
        raise AssertionError('seed/arm pruning accepted')
    csv_path = case/'synthetic_metric_fixture.csv'
    write_csv(csv_path,summary)
    write_csv(csv_path,summary)  # Exact derived artifacts are safely repeatable.
    return dict(benchmark_actual_native_CPU_forward_backward_loader_and_checks=True,
                benchmark_optimizer_step_tripwire_passed=True,benchmark_model_and_BN_unchanged=True,
                benchmark_checkpoint_proxy_not_usable_for_resume=True,
                benchmark_receipt_rejected_as_formal_native_PASS=True,
                switch_threshold_boundary_and_counterfactual_time_checked=True,
                shared_speed_never_silently_exclusive_and_owner_acceptance_requires_2x=True,
                stopped_unsaved_original_compares_two_full100_epoch_runs=True,
                sample_scenario_only_max_seconds_per_batch=threshold,
                incomplete16_models_stops_before_VAL=True,
                simulated_VAL_capability_gated_and_TEST_raw_attributes_denied=True,
                fixed_metric_known_cases_passed=True,all16_four_seed_sample_std_and_pairs_checked=True,
                all_run_throughput_and_tail_block_stress_policy_checked=True,
                canonical_TRAIN_cache_and_single_final_VAL_primary_pixels_consistent=True,
                CPU_fixture_scores_are_not_AwA2_results=True,real_VAL_TEST_reads=0,GPU_used=False)

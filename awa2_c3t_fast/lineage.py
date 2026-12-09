"""Explicit fresh-StageA authorization and selected final-checkpoint provenance."""
from pathlib import Path
from .common import PACKAGE, LIVE, protected_identity, read_json, require, sha, source_identity


def safe_run(path):
    path = Path(path).resolve()
    require(path.is_relative_to(PACKAGE/'runs'), 'selected fast StageA must be under isolated runs')
    return path


def completed_stagea(path=None, verify_checkpoint=True):
    if path is None:
        from .common import owner_gate
        value = owner_gate()
        checkpoint = LIVE/'stagea/AwA2_stagea0_epoch100.pt'
        result = dict(kind='original', run=str(LIVE), checkpoint=str(checkpoint),
                      sha256=value['checkpoint_sha256'], receipt=value)
    else:
        path = safe_run(path)
        value = read_json(path/'stagea/TRAINING_COMPLETE.json')
        ident = value['identity']
        require(value['status'] == 'COMPLETE_FIXED_FINAL_EPOCH' and value['epoch'] == 100
                and value['optimizer_updates'] == 46500 and value['exposures'] == 2976000,
                'fast StageA100 final epoch/update/exposure budget invalid')
        require(ident['stage'] == 'stagea' and ident['source'] == source_identity()
                and ident['protected'] == protected_identity(), 'selected StageA implementation/input changed')
        require(ident['batch_size'] == 64 and ident['epochs'] == 100 and ident['drop_last'], 'StageA protocol mismatch')
        require(not value['TEST_opened'] and not value['VALIDATION_opened'], 'StageA data permission violation')
        from .runtime import prepared_identity, native_gate
        require(ident['input_sha256'] == prepared_identity(path), 'StageA input provenance mismatch')
        native_gate(path/'STAGEA_NATIVE_PASS.json',ident)
        checkpoint = path/'stagea/final_epoch100.pt'
        result = dict(kind='fast',run=str(path),checkpoint=str(checkpoint),
                      sha256=value['checkpoint_sha256'],receipt=value)
    if verify_checkpoint:
        require(sha(checkpoint) == result['sha256'], 'selected final StageA100 checkpoint changed')
    return result


def switch_authorization(out,recheck_timing=False):
    """Timing approval never substitutes for input/CPU/GPU native gates."""
    out = safe_run(out)
    approval = read_json(out/'SWITCH_APPROVAL.json')
    require(approval['status'] == 'APPROVED_TIMING_FOR_FRESH_STAGEA'
            and approval['source'] == source_identity() and approval['protected'] == protected_identity(),
            'matching positive switch timing approval required')
    bench = Path(approval['benchmark']).resolve()
    require(bench.is_relative_to(PACKAGE/'runs') and sha(bench) == approval['benchmark_sha256'], 'switch benchmark changed')
    report = read_json(bench)
    baseline = Path(approval['baseline_source']).resolve()
    require(baseline.is_relative_to(PACKAGE/'runs') and sha(baseline)==approval['baseline_sha256'],
            'pre-interference baseline benchmark changed')
    baseline_report = read_json(baseline)
    require(baseline_report['original_before']==approval['original_uninterfered_baseline']
            and baseline_report['protected']==protected_identity(),'counterfactual original baseline changed')
    require(report['status'] == 'COMPLETE_BENCHMARK_ONLY_ZERO_UPDATES'
            and report['optimizer_updates'] == 0
            and report['protected']==protected_identity()
            and not report['VAL_opened'] and not report['TEST_opened'], 'zero-update TRAIN benchmark required')
    reviewed = approval.get('timing_policy')=='ALL_RUNS_THROUGHPUT_BLOCK5_STRESS_V2'
    if reviewed:
        from .timing_review import source_compatible,review_comparison
        require(source_compatible(report) and review_comparison(approval,out)['approve_switch'],
                'changed execution source or insufficient reviewed throughput budget')
    else:
        require(report['source']==source_identity(),'benchmark execution source changed')
    from .switch_plan import evidence_mode
    mode,min_factor = evidence_mode(report,approval.get('accepted_concurrent_scenario',False))
    require(approval['evidence_mode']==mode and approval['timing_budgets']['safety_factor']>=min_factor,
            'shared timings must retain explicit owner acceptance and at least2x uncertainty budget')
    require(approval['comparison']['approve_switch'], 'switch does not satisfy conservative time threshold')
    require(report['loop']['completed_measured_batches']>=20 and report['environment_match']['same_GPU_model'],
            'insufficient batches or different hardware cannot authorize fresh training')
    if recheck_timing:
        if approval.get('original_unavailable',False):
            require(not (LIVE/'stagea/AwA2_stagea0_epoch100.pt').exists(),
                    'original final checkpoint now exists; review reuse before a fresh restart')
        from .switch_plan import refresh_comparison
        current_comparison = review_comparison(approval,out) if reviewed else refresh_comparison(approval,report)
        require(current_comparison['approve_switch'],
                'switch no longer saves enough time at current launch time; do not restart from scratch')
    return sha(out/'SWITCH_APPROVAL.json')


def fresh_device(name, out):
    from .runtime import cpu_gate,prepared_identity
    cpu_gate()
    prepared_identity(out)
    ready = read_json(out/'INPUTS_READY.json')
    require(ready.get('scope') == 'FRESH_STAGEA_TRAIN_ONLY', 'full TRAIN hash audit for fresh StageA required')
    switch_authorization(out,recheck_timing=not (out/'stagea/latest.pt').exists())
    from awa2_c3t_generalization.stagea_runtime import owner_device
    device = owner_device(name,out)
    approval = read_json(out/'SWITCH_APPROVAL.json')
    expected = read_json(approval['benchmark'])['environment']
    actual = read_json(out/'environment.json')
    fields = ('python','torch','torchvision','pillow','cuda','cudnn','GPU','capability','deterministic','FP32','TF32','AMP')
    require(all(actual[k]==expected[k] for k in fields),'fresh StageA target GPU/software differs from timing evidence')
    return device

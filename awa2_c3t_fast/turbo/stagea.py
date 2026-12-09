"""Tune 8/12/16 workers on the saved TRAIN state, then resume the exact budget."""
import argparse
import copy
import shutil
import statistics
import time
from pathlib import Path

from ..common import (PACKAGE, ROOT, LIVE, atomic_json, configure_paths, output_dir,
                      protected_identity, read_json, require, sha, source_identity)

HERE = Path(__file__).resolve().parent
CPU_REPORT = HERE / 'checks/CPU_REPORT.json'
CANDIDATES = (8, 12, 16)


def code_identity():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(HERE.glob('*.py'))}


def cpu_gate():
    from ..runtime import cpu_gate as original_gate
    original_gate()
    report = read_json(CPU_REPORT)
    require(report['status'] == 'PASS_TURBO_LOADER_CPU'
            and report['source'] == code_identity()
            and report['core_source'] == source_identity(), 'current turbo CPU proof required')


def source_snapshot(source):
    from ..loader_switch.common import target_identity
    from ..runtime import native_gate
    ident = target_identity(source)
    require(not (source/'BLOCKED.json').exists(), 'source has an unresolved error')
    require(not (source/'stagea/TRAINING_COMPLETE.json').exists(), 'source is complete; reuse it')
    native_gate(source/'STAGEA_NATIVE_PASS.json', ident)
    pid = int(read_json(source/'runtime/IPC_PATH.json')['owner_pid'])
    require(not (Path('/proc')/str(pid)).exists(), 'source process must exit before migration')
    pointer = read_json(source/'stagea/latest.pt')
    require(Path(pointer['file']).name == pointer['file'], 'invalid checkpoint pointer')
    binary = source/'stagea'/pointer['file']
    require(sha(binary) == pointer['sha256'] == read_json(binary.with_suffix('.json'))['sha256'],
            'source checkpoint is not fully committed')
    return ident, pointer, binary, pid


def choose(results):
    # Every candidate consumes the same 48 measured batches. All measurements
    # remain in the report. Prefer fewer workers when throughput differs <3%.
    means = {int(k): statistics.mean(v['measured_batch_seconds']) for k, v in results.items()}
    fastest = min(means.values())
    return min(w for w, mean in means.items() if mean <= fastest*1.03), means


def native(args, out):
    from ..guard import guard_for, worker_spec
    from ..runtime import prepared_identity, load_inputs
    from ..loader_switch.common import write_rebound_checkpoint

    source = args.source_run.resolve()
    require(source != out and source.is_relative_to(PACKAGE/'runs'), 'invalid source run')
    require(not (out/'stagea').exists(), 'destination already started; preserve it')
    old, pointer, binary, pid = source_snapshot(source)
    extra = [CPU_REPORT, source/'INPUTS_READY.json', source/'TRAIN_file_stats.json',
             source/'stagea/schedule.npy', binary, binary.with_suffix('.json'), source/'stagea/latest.pt']
    with guard_for(out, 'turbo_native', extra=extra) as guard:
        import torch
        import numpy as np
        from torch.utils.data import default_collate
        from .. import checkpoint
        from ..preflight import assert_tree_equal
        from ..data import StageAImages, CommittedSampler, loader_for, schedule_for, to_device
        from ..models import use_single_pass
        from ..stagea import compare
        from ..benchmark_only import run_e2e
        from awa2_c3t_generalization.stagea import load_knn
        from awa2_c3t_generalization.stagea_model import fresh_model
        from awa2_c3t_generalization.stagea_runtime import owner_device, tensor_digest
        for name in ('INPUTS_READY.json', 'TRAIN_file_stats.json'):
            shutil.copyfile(source/name, out/name)
            require(sha(source/name) == sha(out/name), 'copied input receipt changed')
        require(prepared_identity(out) == old['input_sha256'], 'TRAIN identity changed')
        shutil.copyfile(binary, out/'SOURCE_CHECKPOINT_UNCHANGED.pt')
        require(sha(out/'SOURCE_CHECKPOINT_UNCHANGED.pt') == pointer['sha256'], 'snapshot copy changed')
        payload = torch.load(out/'SOURCE_CHECKPOINT_UNCHANGED.pt', map_location='cpu', weights_only=True)
        require(payload['identity'] == old and payload['precision'] == 'FP32'
                and payload['AMP'] is False, 'source full state/precision changed')
        updates = payload['progress']['updates']
        require(0 < updates < 46500 and int(payload['progress']['exposure'].sum()) == updates*64,
                'source update/exposure mismatch')
        require(updates == (payload['sampler']['epoch']-1)*465 + payload['sampler']['next_batch'],
                'source sampler/update mismatch')
        device = owner_device(args.device, out)
        require(read_json(out/'environment.json') == old['environment'], 'GPU/software/FP32 changed')
        p, rows, c = load_inputs(guard)
        arrays, _ = load_knn(LIVE, c)
        data = StageAImages(rows, c, arrays)
        data.guard_spec = worker_spec(guard)
        model, initial = fresh_model(p, c['stagea_concept_weights'], device)
        require(initial == old['initial_state_sha256'], 'original initialization changed')
        model.load_state_dict(payload['model'], strict=True)
        before = tensor_digest(model.state_dict())
        checkpoint.restore_rng(payload['rng'])
        fast = use_single_pass(copy.deepcopy(model))
        chosen = np.r_[np.flatnonzero(c['legal'])[:32], np.flatnonzero(~c['legal'])[:32]]
        raw = default_collate([data[(1, int(i))] for i in chosen])
        checks = compare(model, fast, to_device(raw, device))
        del model, raw
        rng = checkpoint.rng_state()
        schedule = schedule_for(len(rows), 1, 0)[:, :64*64]
        results = {}
        for workers in CANDIDATES:
            checkpoint.restore_rng(rng)
            sampler = CommittedSampler(schedule)
            opts = dict(old['settings'], num_workers=workers)
            loader = loader_for(data, sampler, opts, torch.Generator().manual_seed(1))
            print('TURBO_PROBE workers', workers, 'warmup=16 measured=48 optimizer_updates=0', flush=True)
            results[str(workers)] = run_e2e(fast, loader, sampler, device, warmup=16, batches=48,
                                           max_seconds=180, diagnostic_every=opts['diagnostic_every'])
            del loader
            require(results[str(workers)]['completed_measured_batches'] == 48, 'incomplete timing')
            print('TURBO_RESULT workers', workers, 'mean_seconds',
                  statistics.mean(results[str(workers)]['measured_batch_seconds']), flush=True)
        reference = results[str(CANDIDATES[0])]['consumed_TRAIN_indices']
        require(all(r['consumed_TRAIN_indices'] == reference for r in results.values()), 'timing sample order changed')
        require(tensor_digest(fast.state_dict()) == before, 'native modified model/BN state')
        workers, means = choose(results)
        # The previous native probe was independently recorded, and the recent
        # production epoch durations are retained rather than relabelled as GPU timings.
        source_rows = payload['progress']['epoch_rows'][-5:]
        baseline = statistics.mean(r['current_segment_seconds']/465 for r in source_rows)
        require(means[workers] < baseline*.90, 'no material improvement over actual source training')
        timing = dict(status='COMPLETE_TURBO_TRAIN_ONLY_ZERO_UPDATES', results=results,
                      mean_seconds=means, selected_workers=workers,
                      selection='lowest worker count within 3% of fastest mean; 16 warmup +48 measured batches each',
                      previous_production_epoch_rows=source_rows, previous_production_seconds_per_update=baseline,
                      optimizer_step_in_timing=False, optimizer_updates=0, VAL_opened=False, TEST_opened=False)
        atomic_json(out/'LOADER_TIMING.json', timing)
        ident = copy.deepcopy(old)
        ident['implementation'] = 'awa2_c3t_fast_turbo_loader_v1'
        ident['settings']['num_workers'] = workers
        ident['throughput_transition'] = dict(source_run=str(source), source_checkpoint_sha256=pointer['sha256'],
            source_optimizer_updates=updates, source_pid_confirmed_absent=pid,
            execution_source=code_identity(), CPU_report_sha256=sha(CPU_REPORT),
            timing_sha256=sha(out/'LOADER_TIMING.json'), only_runtime_change=f'num_workers:4->{workers}',
            full_state_preserved=True)
        directory = out/'stagea'
        directory.mkdir()
        atomic_json(directory/'IDENTITY.json', ident)
        shutil.copyfile(source/'stagea/schedule.npy', directory/'schedule.npy')
        restored_path = write_rebound_checkpoint(directory/f'committed_{updates:08d}.pt', payload, ident)
        restored = torch.load(restored_path, map_location='cpu', weights_only=True)
        for key in payload:
            if key != 'identity':
                assert_tree_equal(payload[key], restored[key])
        atomic_json(directory/'epoch_curves.json', payload['progress']['epoch_rows'])
        (directory/'diagnostics.csv').write_text('epoch,batch,updates,loss_terms,gradient_norms,extra\n')
        atomic_json(directory/'LOG_LINEAGE.json', dict(previous_diagnostics=str(source/'stagea/diagnostics.csv'),
            previous_log_valid_through_update=updates))
        atomic_json(out/'MIGRATION_COMPLETE.json', dict(status='PASS_TURBO_FULL_STATE_MIGRATION', identity=ident,
            preserved_updates=updates, source_checkpoint_sha256=pointer['sha256'], optimizer_updates_executed=0,
            source_run_untouched=True, created_at_unix=time.time()))
        receipt = dict(status='PASS_TURBO_STAGEA_NATIVE', identity=ident, checks=checks,
                       optimizer_updates=0, VAL_opened=False, TEST_opened=False)
        require(read_json(source/'stagea/latest.pt') == pointer, 'source resumed during migration')
        require(protected_identity() == old['protected'], 'protected inputs changed')
    atomic_json(out/'STAGEA_NATIVE_PASS.json', receipt)
    print('TURBO_NATIVE_PASS selected_workers', workers, 'preserved_updates', updates, flush=True)


def train(args, out):
    from ..guard import guard_for, worker_spec
    from ..runtime import prepared_identity, load_inputs, native_gate
    require(args.resume, 'turbo entry must resume; never restart StageA')
    with guard_for(out, 'turbo_train', extra=[CPU_REPORT]) as guard:
        from awa2_c3t_generalization.stagea_runtime import owner_device, array_digest
        from awa2_c3t_generalization.stagea_model import fresh_model
        from awa2_c3t_generalization.stagea import load_knn, optimizer_settings
        from ..data import StageAImages, schedule_for, to_device
        from ..models import use_single_pass, stagea_loss
        from ..engine import run
        ident = read_json(out/'stagea/IDENTITY.json')
        transition = ident['throughput_transition']
        require(transition['execution_source'] == code_identity()
                and transition['CPU_report_sha256'] == sha(CPU_REPORT)
                and transition['timing_sha256'] == sha(out/'LOADER_TIMING.json'), 'turbo code/proof changed')
        require(ident['source'] == source_identity() and ident['protected'] == protected_identity()
                and ident['input_sha256'] == prepared_identity(out), 'source/input provenance changed')
        native_gate(out/'STAGEA_NATIVE_PASS.json', ident)
        require(not (out/'stagea/TRAINING_COMPLETE.json').exists(), 'StageA100 complete; reuse it')
        device = owner_device(args.device, out)
        require(read_json(out/'environment.json') == ident['environment'], 'environment changed')
        p, rows, c = load_inputs(guard)
        model, initial = fresh_model(p, c['stagea_concept_weights'], device)
        require(initial == ident['initial_state_sha256'], 'initialization changed')
        model = use_single_pass(model)
        optimizer, scheduler = optimizer_settings(model)
        arrays, _ = load_knn(LIVE, c)
        data = StageAImages(rows, c, arrays)
        data.guard_spec = worker_spec(guard)
        def objective(raw):
            loss, terms = stagea_loss(model, to_device(raw, device))
            return loss, terms, None
        def diagnostics(raw, bundle):
            return dict(augmented_pixels_sha256=array_digest(raw[0].numpy()), view_seed_sha256=array_digest(raw[7].numpy()))
        run(model, optimizer, scheduler, data, schedule_for(len(rows), 100, 0), out/'stagea', ident, objective,
            epochs=100, drop_last=True, device=device, resume=True, diagnostic_extra=diagnostics)
        require(protected_identity() == ident['protected'], 'protected inputs changed')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=('native', 'train'), required=True)
    parser.add_argument('--source-run', type=Path, default=PACKAGE/'runs/stagea_workers4_v6')
    parser.add_argument('--run-dir', type=Path, default=PACKAGE/'runs/stagea_turbo_v7')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = output_dir(args.run_dir)
    configure_paths(out)
    try:
        cpu_gate()
        (native if args.stage == 'native' else train)(args, out)
    except BaseException as error:
        from ..runtime import failure
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

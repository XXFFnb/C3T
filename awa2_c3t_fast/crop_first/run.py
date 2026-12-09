"""Verify exact input pixels with crop-first color jitter and resume batched StageA."""
import argparse
import copy
import shutil
import statistics
import time
from pathlib import Path
from ..common import (PACKAGE, ROOT, LIVE, atomic_json, configure_paths, output_dir,
                      protected_identity, read_json, require, sha, source_identity)

HERE = Path(__file__).resolve().parent


def code_identity():
    paths = list(HERE.glob('*.py')) + [PACKAGE/'kernel_batch/model.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=('probe', 'native', 'train'), required=True)
    parser.add_argument('--source-run', type=Path, default=PACKAGE/'runs/stagea_batched_v9')
    parser.add_argument('--run-dir', type=Path, default=PACKAGE/'runs/stagea_crop_first_v10')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    source = args.source_run.resolve()
    out = output_dir(args.run_dir)
    configure_paths(out)
    from ..runtime import cpu_gate, load_inputs, prepared_identity, native_gate, failure
    from ..guard import guard_for, worker_spec
    try:
        cpu_gate()
        old = read_json(source/'stagea/IDENTITY.json')
        require(old['source'] == source_identity() and old['protected'] == protected_identity(), 'source provenance changed')
        native_gate(source/'STAGEA_NATIVE_PASS.json', old)
        if args.stage != 'train':
            if args.stage == 'native':
                pid = read_json(source/'runtime/IPC_PATH.json')['owner_pid']
                require(not (Path('/proc')/str(pid)).exists(), 'stop the exact source before migration')
            pointer = read_json(source/'stagea/latest.pt')
            require(Path(pointer['file']).name == pointer['file'], 'invalid checkpoint pointer')
            binary = source/'stagea'/pointer['file']
            require(sha(binary) == pointer['sha256'], 'source snapshot changed')
            require(not (out/'stagea').exists(), 'target already started')
        else:
            pointer, binary = None, None
        extra = [source/'INPUTS_READY.json', source/'TRAIN_file_stats.json', source/'stagea/schedule.npy',
                 source/'stagea/latest.pt']
        if binary is not None:
            extra.extend([binary, binary.with_suffix('.json')])
        with guard_for(out, 'batched_'+args.stage, extra=extra) as guard:
            import torch
            import numpy as np
            from torch.utils.data import default_collate
            from .. import checkpoint
            from ..data import StageAImages as ReferenceImages, to_device, schedule_for
            from .data import StageAImages
            from ..models import stagea_loss, checked_gradients, use_single_pass
            from ..stagea import compare
            from ..preflight import assert_tree_equal
            from ..loader_switch.common import write_rebound_checkpoint
            from awa2_c3t_generalization.stagea_model import fresh_model
            from awa2_c3t_generalization.stagea import load_knn, optimizer_settings
            from awa2_c3t_generalization.stagea_runtime import owner_device, tensor_digest, array_digest
            from ..kernel_batch.model import batched
            if args.stage != 'train':
                for name in ('INPUTS_READY.json', 'TRAIN_file_stats.json'):
                    shutil.copyfile(source/name, out/name)
                shutil.copyfile(binary, out/'SOURCE_CHECKPOINT_UNCHANGED.pt')
                require(sha(out/'SOURCE_CHECKPOINT_UNCHANGED.pt') == pointer['sha256'], 'snapshot copy changed')
                payload = torch.load(out/'SOURCE_CHECKPOINT_UNCHANGED.pt', map_location='cpu', weights_only=True)
                require(payload['identity'] == old and payload['precision'] == 'FP32' and payload['AMP'] is False,
                        'source full-state precision/provenance changed')
            require(prepared_identity(out) == old['input_sha256'], 'TRAIN identity changed')
            device = owner_device(args.device, out)
            require(read_json(out/'environment.json') == old['environment'], 'GPU/software/precision changed')
            p, rows, c = load_inputs(guard)
            model, initial = fresh_model(p, c['stagea_concept_weights'], device)
            require(initial == old['initial_state_sha256'], 'initialization changed')
            arrays, _ = load_knn(LIVE, c)
            data = StageAImages(rows, c, arrays)
            data.guard_spec = worker_spec(guard)
            if args.stage != 'train':
                model.load_state_dict(payload['model'], strict=True)
                before = tensor_digest(model.state_dict())
                rng = checkpoint.rng_state()
                prototype = copy.deepcopy(model)
                packed = batched(copy.deepcopy(model))
                chosen = np.r_[np.flatnonzero(c['legal'])[:32], np.flatnonzero(~c['legal'])[:32]]
                reference_data = ReferenceImages(rows, c, arrays)
                parity_ids = np.unique(np.r_[chosen, schedule_for(len(rows), 1, 0)[0, :64]])
                parity_epoch = payload['sampler']['epoch']
                start = time.perf_counter()
                reference_pixels = [reference_data[(parity_epoch, int(i))] for i in parity_ids]
                reference_seconds = time.perf_counter()-start
                start = time.perf_counter()
                for index, expected in zip(parity_ids, reference_pixels):
                    assert_tree_equal(expected, data[(parity_epoch, int(index))])
                optimized_seconds = time.perf_counter()-start
                del reference_pixels
                pixel_proof = dict(exact_actual_TRAIN_pixels_and_all_fields=True,
                    epoch=parity_epoch, TRAIN_indices=parity_ids.tolist(), count=len(parity_ids),
                    reference_decode_augment_seconds=reference_seconds,
                    crop_first_decode_augment_and_equality_check_seconds=optimized_seconds,
                    RNG_draw_order_unchanged=True, resize_still_after_color_jitter=True)
                atomic_json(out/'PIXEL_PARITY.json', pixel_proof)
                print('EXACT_TRAIN_PIXEL_PARITY', pixel_proof, flush=True)
                raw = default_collate([data[(payload['sampler']['epoch'], int(i))] for i in chosen])
                batch = to_device(raw, device)
                checks = compare(model, packed, batch)
                print('BATCHED_NATIVE_LOSS_GRADIENT_PASS', checks, flush=True)
                # Disposable copies only: source/target formal checkpoint weights,
                # optimizer, momentum and counters remain byte-for-byte preserved.
                results = {}
                reference_final = None
                for name, make in [('original', use_single_pass), ('batched', batched)]:
                    probe = make(copy.deepcopy(prototype))
                    optimizer, scheduler = optimizer_settings(probe)
                    optimizer.load_state_dict(copy.deepcopy(payload['optimizer']))
                    checkpoint.restore_rng(rng)
                    times = []
                    component = dict(forward=0., backward_and_checks=0., optimizer=0.)
                    for step in range(16):
                        torch.cuda.synchronize(device)
                        start = time.perf_counter()
                        optimizer.zero_grad(set_to_none=True)
                        loss, terms = stagea_loss(probe, batch)
                        require(torch.isfinite(loss), 'nonfinite disposable probe loss')
                        torch.cuda.synchronize(device); after_forward = time.perf_counter()
                        loss.backward(); checked_gradients(probe)
                        torch.cuda.synchronize(device); after_backward = time.perf_counter()
                        optimizer.step()
                        torch.cuda.synchronize(device); finish = time.perf_counter()
                        if step >= 4:
                            times.append(finish-start)
                            component['forward'] += after_forward-start
                            component['backward_and_checks'] += after_backward-after_forward
                            component['optimizer'] += finish-after_backward
                    results[name] = dict(seconds_per_step=statistics.mean(times), measured_seconds=times,
                        components={k:v/12 for k,v in component.items()}, disposable_SGD_updates=16,
                        actual_TRAIN_batch_reused=True, real_loader_in_timing=False)
                    print('ACTUAL_SGD_TIMING', name, results[name], flush=True)
                    if reference_final is None:
                        reference_final = {k:v.detach().cpu().clone() for k,v in probe.state_dict().items()}
                    else:
                        for key, value in probe.state_dict().items():
                            torch.testing.assert_close(value.cpu(), reference_final[key], atol=3e-6, rtol=3e-5)
                    del probe, optimizer, scheduler
                require(tensor_digest(model.state_dict()) == before == tensor_digest(packed.state_dict()),
                        'native probe modified original model/BN')
                require(results['batched']['seconds_per_step'] < results['original']['seconds_per_step']*.9,
                        'batching did not provide enough real optimizer-step improvement')
                proof = dict(status='PASS_BATCHED_NATIVE_AND_DISPOSABLE_SGD', checks=checks, timing=results,
                    source=code_identity(), source_checkpoint_sha256=pointer['sha256'],
                    formal_optimizer_updates=0, disposable_optimizer_updates=32, exact_parameter_layout=True,
                    exact_full_state_migration=True, FP32=True, AMP=False, TF32=False,
                    numerical_tolerance=dict(atol=3e-6,rtol=3e-5),
                    after_16_disposable_updates_state_close=True, VAL_opened=False, TEST_opened=False)
                atomic_json(out/'BATCHED_PROOF.json', proof)
                if args.stage == 'native':
                    ident = copy.deepcopy(old)
                    ident['implementation'] = 'awa2_c3t_fast_batched_crop_first_v1'
                    ident['exact_input_optimization'] = dict(source=code_identity(),
                        pixel_parity_sha256=sha(out/'PIXEL_PARITY.json'),
                        change='move pointwise PIL brightness/saturation after crop, before resize; exact pixels')
                    ident['batched_execution'] = dict(source=code_identity(), proof_sha256=sha(out/'BATCHED_PROOF.json'),
                        source_run=str(source), source_checkpoint_sha256=pointer['sha256'],
                        preserved_updates=payload['progress']['updates'],
                        change='85 independent context Linear calls -> one Linear; 64 spatial matmuls -> one bmm',
                        optimizer_and_scheduler_unchanged=True, precision_unchanged=True)
                    directory = out/'stagea'; directory.mkdir()
                    atomic_json(directory/'IDENTITY.json', ident)
                    shutil.copyfile(source/'stagea/schedule.npy', directory/'schedule.npy')
                    destination = write_rebound_checkpoint(directory/f"committed_{payload['progress']['updates']:08d}.pt", payload, ident)
                    restored = torch.load(destination, map_location='cpu', weights_only=True)
                    for key in payload:
                        if key != 'identity':
                            assert_tree_equal(payload[key], restored[key])
                    atomic_json(directory/'epoch_curves.json', payload['progress']['epoch_rows'])
                    (directory/'diagnostics.csv').write_text('epoch,batch,updates,loss_terms,gradient_norms,extra\n')
                    atomic_json(directory/'LOG_LINEAGE.json', dict(previous_diagnostics=str(source/'stagea/diagnostics.csv'),
                        previous_log_valid_through_update=payload['progress']['updates']))
                    receipt = dict(status='PASS_BATCHED_STAGEA_NATIVE', identity=ident, checks=checks,
                        optimizer_updates=0, disposable_copy_optimizer_updates=32, VAL_opened=False, TEST_opened=False)
            else:
                ident = read_json(out/'stagea/IDENTITY.json')
                require(ident['exact_input_optimization']['source'] == code_identity()
                        and ident['exact_input_optimization']['pixel_parity_sha256'] == sha(out/'PIXEL_PARITY.json'),
                        'exact input execution/proof changed')
                require(ident['batched_execution']['source'] == code_identity()
                        and ident['batched_execution']['proof_sha256'] == sha(out/'BATCHED_PROOF.json'), 'batched execution changed')
                native_gate(out/'STAGEA_NATIVE_PASS.json', ident)
                model = batched(model)
                optimizer, scheduler = optimizer_settings(model)
                from ..engine import run
                def objective(raw):
                    loss, terms = stagea_loss(model, to_device(raw, device))
                    return loss, terms, None
                def diagnostics(raw, bundle):
                    return dict(augmented_pixels_sha256=array_digest(raw[0].numpy()), view_seed_sha256=array_digest(raw[7].numpy()))
                run(model, optimizer, scheduler, data, schedule_for(len(rows), 100, 0), out/'stagea', ident, objective,
                    epochs=100, drop_last=True, device=device, resume=True, diagnostic_extra=diagnostics)
            require(protected_identity() == old['protected'], 'protected source/data changed')
        if args.stage == 'native':
            atomic_json(out/'STAGEA_NATIVE_PASS.json', receipt)
            print('BATCHED_NATIVE_PASS preserved_updates', receipt['identity']['batched_execution']['preserved_updates'], flush=True)
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

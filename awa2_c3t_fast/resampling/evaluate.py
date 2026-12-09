"""Owner fixed epoch-20 evaluation, after BOTH FT0 resampling arms finish."""
import argparse
import copy
import shutil
from pathlib import Path

from ..common import (PACKAGE, PREPARED, atomic_json, configure_paths,
                      read_json, require, sha, source_identity)
from .protocol import (ARMS, DEFAULT_RUN, E3_RUN, EPOCHS, EXPOSURES, STAGEA,
                       UPDATES, experiment_source, objective_spec)


def seal_models(out, selected_sha):
    from ..runtime import prepared_identity
    from ..common import protected_identity
    from .prepare import validate_ready
    ready = validate_ready(out, selected_sha)
    entries = []
    for arm in ARMS:
        directory = out/'finetune_seed0'/arm
        receipt = read_json(directory/'TRAINING_COMPLETE.json')
        ident = receipt['identity']
        require(receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH'
                and receipt['epoch'] == EPOCHS and receipt['optimizer_updates'] == UPDATES
                and receipt['exposures'] == EXPOSURES and receipt['trainable_parameters'] == 5976819
                and not receipt['VALIDATION_opened'] and not receipt['TEST_opened'],
                'both TRAIN-only full-budget FT0 arms must complete before VAL')
        require(ident['source'] == source_identity() and ident['protected'] == protected_identity()
                and ident['experiment_source'] == experiment_source()
                and ident['StageA100_sha256'] == selected_sha and ident['seed'] == 0
                and ident['arm'] == arm and ident['objective'] == objective_spec(arm)
                and ident['input_sha256'] == prepared_identity(out)
                and ident['sampling_schedule_sha256'] == ready['artifacts_sha256']['sampling/schedule_FT0.npy']
                and ident['sampling_ready_sha256'] == sha(out/'RESAMPLING_READY.json')
                and ident['epochs'] == EPOCHS and ident['batch_size'] == 64
                and not ident['drop_last'], 'fixed resampling arm identity mismatch')
        extra = read_json(directory/'RESAMPLING_COMPLETE.json')
        require(extra['status'] == 'COMPLETE_FIXED_FT0_RESAMPLING_ARM'
                and extra['training_receipt_sha256'] == sha(directory/'TRAINING_COMPLETE.json')
                and extra['trace_sha256'] == sha(directory/'supervision_trace.csv')
                and extra['diagnostics_sha256'] == sha(directory/'diagnostics.csv'),
                'resampling exposure/gradient trace is unsealed or changed')
        path = directory/'final_epoch20.pt'
        require(sha(path) == receipt['checkpoint_sha256'], 'fixed-final checkpoint changed')
        entries.append(dict(arm=arm, seed=0, path=str(path), sha256=receipt['checkpoint_sha256'],
                            receipt=receipt, resampling=extra))
    shared = [{k: v for k, v in row['receipt']['identity'].items() if k not in ('arm', 'objective')}
              for row in entries]
    require(shared[0] == shared[1], 'S-C / S-E3 initialization, sample sequence or settings differ')
    return dict(status='BOTH_FIXED_FT0_RESAMPLING_MODELS_SEALED', models=entries,
        source=source_identity(), experiment_source=experiment_source(),
        selected_StageA_sha256=selected_sha, TEST_access=False,
        checkpoint_policy='both predeclared final_epoch20; no checkpoint selection')


def reused_val_cache(out, source, selected_sha, seal_sha):
    """Reuse existing sealed primary VAL features, only AFTER new models are sealed."""
    from ..common import PREPARED
    cache = source/'evaluation/VAL_cache'
    old_seal = read_json(source/'evaluation/IDENTITY.json')
    old_complete = read_json(source/'evaluation/COMPLETE.json')
    require(old_complete['status'] == 'COMPLETE_E3_FIXED_FINAL_VAL'
            and old_complete['seal_sha256'] == sha(source/'evaluation/IDENTITY.json')
            and old_complete['results_sha256'] == sha(source/'evaluation/RESULTS.json')
            and old_seal['selected_StageA_sha256'] == selected_sha,
            'VAL feature source must be the existing sealed E3 fixed-final evaluation')
    receipt = read_json(cache/'COMPLETE.json')
    identity = dict(source=source_identity(), final_models_seal_sha256=seal_sha,
        VAL_manifest_sha256=sha(PREPARED/'VAL.csv'), environment=read_json(out/'environment.json'),
        crop='same actual RGB CenterCrop299 primary, DINO Resize224 BICUBIC', precision='FP32', TEST=False)
    expected_old = dict(identity, final_models_seal_sha256=sha(source/'evaluation/IDENTITY.json'))
    require(receipt['identity'] == expected_old and not receipt['TEST_opened'],
            'existing VAL feature protocol/environment differs; do not regenerate silently')
    names = ('pool.npy', 'dino.npy', 'RAW_VAL_HASHES.json')
    require(set(receipt['sha256']) == set(names), 'unexpected VAL cache artifact set')
    for name in names:
        require(sha(cache/name) == receipt['sha256'][name], 'existing VAL feature hash changed')
    destination = out/'evaluation/VAL_cache'
    if (destination/'COMPLETE.json').exists():
        new = read_json(destination/'COMPLETE.json')
        require(new['identity'] == identity and new['sha256'] == receipt['sha256'],
                'new VAL cache identity differs')
        for name in names:
            require(sha(destination/name) == new['sha256'][name], 'new VAL feature bytes changed')
    else:
        destination.mkdir(exist_ok=True)
        for name in names:
            target = destination/name
            if target.exists():
                require(sha(target) == receipt['sha256'][name], 'partial VAL cache differs; preserve')
            else:
                shutil.copyfile(cache/name, target)
        atomic_json(destination/'COMPLETE.json', dict(identity=identity, sha256=receipt['sha256'],
            reused_from=str(cache), source_receipt_sha256=sha(cache/'COMPLETE.json'),
            TEST_opened=False, training_supervision=False, raw_inference_run=False))
    import numpy as np
    pool = np.load(destination/'pool.npy', mmap_mode='r', allow_pickle=False)
    dino = np.load(destination/'dino.npy', mmap_mode='r', allow_pickle=False)
    require(pool.shape == (3700, 512) and dino.shape == (3700, 768), 'VAL cache dimensions differ')
    return pool, dino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    parser.add_argument('--val-cache-run', type=Path, default=E3_RUN)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out, source = args.run_dir.resolve(), args.val_cache_run.resolve()
    require(out.is_relative_to(PACKAGE/'runs') and source.is_relative_to(PACKAGE/'runs')
            and out != source, 'isolated AwA2 run directories required')
    configure_paths(out)
    from ..lineage import completed_stagea
    from ..evaluate import evaluation_guard
    selected = completed_stagea(args.stagea_run)
    guard = evaluation_guard(out, args.stagea_run)
    guard.allowed.update(source/'evaluation'/name for name in
        ('IDENTITY.json', 'COMPLETE.json', 'RESULTS.json', 'VAL_cache/COMPLETE.json',
         'VAL_cache/pool.npy', 'VAL_cache/dino.npy', 'VAL_cache/RAW_VAL_HASHES.json'))
    with guard:
        from ..runtime import cpu_gate, ft_initialization, load_inputs
        cpu_gate()
        ft_initialization(args, out)
        sealed = seal_models(out, selected['sha256'])
        directory = out/'evaluation'
        directory.mkdir(exist_ok=True)
        seal = directory/'IDENTITY.json'
        if seal.exists():
            require(read_json(seal) == sealed, 'evaluation seal changed; preserve existing output')
        else:
            atomic_json(seal, sealed)
        complete = directory/'COMPLETE.json'
        if complete.exists():
            receipt = read_json(complete)
            require(receipt['status'] == 'COMPLETE_PAIRED_RESAMPLING_FT0_FIXED_VAL'
                    and receipt['seal_sha256'] == sha(seal)
                    and receipt['results_sha256'] == sha(directory/'RESULTS.json'), 'completed results changed')
            print('REUSE_COMPLETE_RESAMPLING_FIXED_VAL', flush=True)
            return
        guard.all16_sealed = True
        guard.phase = 'EVALUATION_ONLY'
        from ..common import owner_device
        from ..evaluate import val_inputs
        from ..cache import load_stagea
        from ..models import Student
        from ..metrics import compute_metrics
        import numpy as np
        import torch
        device = owner_device(args.device, out, stagea_run=args.stagea_run)
        p, _, c = load_inputs(guard)
        rows, labels, concepts = val_inputs(guard, c)
        pool, dino = reused_val_cache(out, source, selected['sha256'], sha(seal))
        teacher, teacher_sha = load_stagea(p, c, 'cpu', args.stagea_run)
        require(teacher_sha == selected['sha256'], 'evaluation StageA changed')
        metric_rows, predictions_hashes = [], {}
        for entry in sealed['models']:
            packed = torch.load(entry['path'], map_location='cpu', weights_only=True)
            require(packed['identity'] == entry['receipt']['identity']
                    and packed['precision'] == 'FP32' and not packed['AMP']
                    and packed['progress']['updates'] == UPDATES
                    and packed['sampler']['epoch'] == EPOCHS+1
                    and packed['sampler']['next_batch'] == 0, 'fixed-final state identity mismatch')
            model = Student(copy.deepcopy(teacher))
            model.load_state_dict(packed['model'], strict=True)
            del packed
            model.eval().requires_grad_(False).to(device)
            logits, probabilities = [], []
            with torch.inference_mode():
                for start in range(0, len(rows), 128):
                    a = torch.from_numpy(pool[start:start+128].copy()).to(device)
                    b = torch.from_numpy(dino[start:start+128].copy()).to(device)
                    output = model(a, b)
                    require(torch.isfinite(output['logits']).all() and torch.isfinite(output['p']).all(),
                            'nonfinite fixed-final prediction')
                    logits.append(output['logits'].cpu().numpy())
                    probabilities.append(output['p'].cpu().numpy())
            logits, probabilities = np.concatenate(logits), np.concatenate(probabilities)
            scores = compute_metrics(labels, logits.argmax(1), concepts, probabilities >= 0.5)
            metric_rows.append(dict(seed=0, arm=entry['arm'], **scores))
            name = f"predictions_{entry['arm']}.npz"
            prediction_path = directory/name
            data = dict(image_id=np.asarray([r['image_id'] for r in rows]), task_labels=labels,
                task_logits=logits, concept_probabilities=probabilities,
                concept_targets=concepts, checkpoint_sha256=np.asarray(entry['sha256']))
            if prediction_path.exists():
                with np.load(prediction_path, allow_pickle=False) as saved:
                    require(set(saved.files) == set(data) and all(np.array_equal(saved[k], v)
                            for k, v in data.items()), 'existing prediction artifact differs')
            else:
                np.savez_compressed(prediction_path, **data)
            predictions_hashes[name] = sha(prediction_path)
            print('RESAMPLING_FIXED_FINAL_VAL', entry['arm'], scores, flush=True)
            del model
        result = dict(status='COMPLETE_PAIRED_RESAMPLING_FT0_FIXED_VAL', per_seed=metric_rows,
            fixed_epoch=EPOCHS, optimizer_updates=UPDATES, exposures=EXPOSURES,
            primary_comparison='S-E3 minus S-C; paired FT0 exploration only',
            concept_threshold=0.5, concept_labels='TRAIN-L-derived class-level attribute proxy',
            checkpoint_selection='both predeclared final_epoch20', TEST_opened=False)
        path = directory/'RESULTS.json'
        if path.exists():
            require(read_json(path) == result, 'existing fixed-final scores changed')
        else:
            atomic_json(path, result)
        atomic_json(complete, dict(status=result['status'], seal_sha256=sha(seal),
            results_sha256=sha(path), prediction_sha256=predictions_hashes,
            TEST_opened=False, checkpoint_selection='fixed epoch20; no VAL-based selection'))


if __name__ == '__main__':
    main()

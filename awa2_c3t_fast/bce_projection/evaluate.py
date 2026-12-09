"""Owner-only fixed epoch20 VAL, after both P/N endpoints are sealed."""
import argparse
import copy
from pathlib import Path

from ..common import (PACKAGE, atomic_json, configure_paths, read_json, require,
                      sha, source_identity, protected_identity)
from .protocol import (ARMS, DEFAULT_RUN, EPOCHS, EXPOSURES, STAGEA, UPDATES,
                       VAL_CACHE_RUN, experiment_source)


def seal_models(out, stagea_sha):
    from .prepare import validate_ready
    from .summarize import seal_training
    from ..runtime import prepared_identity
    ready = validate_ready(out, stagea_sha)
    entries = []
    for arm in ARMS:
        directory = out/'finetune_seed0'/arm
        audit = seal_training(directory, ready)
        receipt = read_json(directory/'TRAINING_COMPLETE.json')
        ident = receipt['identity']
        require(ident['source'] == source_identity() and ident['protected'] == protected_identity()
            and ident['StageA100_sha256'] == stagea_sha
            and ident['input_sha256'] == prepared_identity(out)
            and ident['epochs'] == EPOCHS and ident['batch_size'] == 64 and not ident['drop_last'],
            'P/N provenance or fixed budget changed')
        entries.append(dict(arm=arm, seed=0, path=str(directory/'final_epoch20.pt'),
            sha256=receipt['checkpoint_sha256'], receipt=receipt, projection=audit))
    shared = [{k: v for k, v in entry['receipt']['identity'].items() if k not in ('arm', 'objective')}
        for entry in entries]
    require(shared[0] == shared[1], 'P/N initialization, data or settings differ')
    return dict(status='BOTH_BCE_PROJECTION_FIXED_FT0_ENDPOINTS_SEALED', models=entries,
        source=source_identity(), experiment_source=experiment_source(),
        selected_StageA_sha256=stagea_sha, TEST_access=False,
        checkpoint_policy='both predeclared final_epoch20; no checkpoint selection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    parser.add_argument('--val-cache-run', type=Path, default=VAL_CACHE_RUN)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out, source = args.run_dir.resolve(), args.val_cache_run.resolve()
    require(out.is_relative_to(PACKAGE/'runs') and source.is_relative_to(PACKAGE/'runs')
        and out != source, 'isolated projection/evaluation directories required')
    configure_paths(out)
    from ..lineage import completed_stagea
    from ..evaluate import evaluation_guard
    selected = completed_stagea(args.stagea_run)
    guard = evaluation_guard(out, args.stagea_run)
    guard.allowed.update(source/'evaluation'/name for name in ('IDENTITY.json', 'COMPLETE.json',
        'RESULTS.json', 'VAL_cache/COMPLETE.json', 'VAL_cache/pool.npy',
        'VAL_cache/dino.npy', 'VAL_cache/RAW_VAL_HASHES.json'))
    with guard:
        from ..runtime import cpu_gate, ft_initialization, load_inputs
        cpu_gate()
        ft_initialization(args, out)
        sealed = seal_models(out, selected['sha256'])
        directory = out/'evaluation'
        directory.mkdir(exist_ok=True)
        seal = directory/'IDENTITY.json'
        if seal.exists():
            require(read_json(seal) == sealed, 'existing endpoint seal changed')
        else:
            atomic_json(seal, sealed)
        complete = directory/'COMPLETE.json'
        if complete.exists():
            receipt = read_json(complete)
            require(receipt['status'] == 'COMPLETE_BCE_PROJECTION_FT0_FIXED_VAL'
                and receipt['seal_sha256'] == sha(seal)
                and receipt['results_sha256'] == sha(directory/'RESULTS.json'), 'completed results changed')
            print('REUSE_COMPLETE_BCE_PROJECTION_FIXED_VAL', flush=True)
            return
        guard.all16_sealed = True
        guard.phase = 'EVALUATION_ONLY'
        from ..common import owner_device
        from ..evaluate import val_inputs
        from ..resampling.evaluate import reused_val_cache
        from ..cache import load_stagea
        from ..models import Student
        from ..metrics import compute_metrics
        import numpy as np
        import torch
        device = owner_device(args.device, out, stagea_run=args.stagea_run)
        p, _, c = load_inputs(guard)
        rows, labels, targets = val_inputs(guard, c)
        pool, dino = reused_val_cache(out, source, selected['sha256'], sha(seal))
        teacher, teacher_sha = load_stagea(p, c, 'cpu', args.stagea_run)
        require(teacher_sha == selected['sha256'], 'StageA changed')
        scores, hashes = [], {}
        for entry in sealed['models']:
            packed = torch.load(entry['path'], map_location='cpu', weights_only=True)
            require(packed['identity'] == entry['receipt']['identity'] and packed['precision'] == 'FP32'
                and not packed['AMP'] and packed['progress']['updates'] == UPDATES
                and packed['sampler']['epoch'] == 21 and packed['sampler']['next_batch'] == 0,
                'fixed epoch20 checkpoint state mismatch')
            model = Student(copy.deepcopy(teacher))
            model.load_state_dict(packed['model'], strict=True)
            del packed
            model.eval().requires_grad_(False).to(device)
            logits, probabilities = [], []
            with torch.inference_mode():
                for start in range(0, len(rows), 128):
                    output = model(torch.from_numpy(pool[start:start+128].copy()).to(device),
                        torch.from_numpy(dino[start:start+128].copy()).to(device))
                    require(torch.isfinite(output['logits']).all() and torch.isfinite(output['p']).all(),
                        'nonfinite fixed endpoint predictions')
                    logits.append(output['logits'].cpu().numpy())
                    probabilities.append(output['p'].cpu().numpy())
            logits, probabilities = np.concatenate(logits), np.concatenate(probabilities)
            values = compute_metrics(labels, logits.argmax(1), targets, probabilities >= .5)
            scores.append(dict(seed=0, arm=entry['arm'], **values))
            name = 'predictions_'+entry['arm']+'.npz'
            prediction = directory/name
            data = dict(image_id=np.asarray([r['image_id'] for r in rows]), task_labels=labels,
                task_logits=logits, concept_targets=targets, concept_probabilities=probabilities,
                checkpoint_sha256=np.asarray(entry['sha256']))
            if prediction.exists():
                with np.load(prediction, allow_pickle=False) as saved:
                    require(set(saved.files) == set(data) and all(np.array_equal(saved[k], v)
                        for k, v in data.items()), 'existing predictions differ')
            else:
                np.savez_compressed(prediction, **data)
            hashes[name] = sha(prediction)
            print('BCE_PROJECTION_FIXED_EPOCH20_VAL', entry['arm'], values, flush=True)
            del model
        result = dict(status='COMPLETE_BCE_PROJECTION_FT0_FIXED_VAL', per_seed=scores,
            fixed_epoch=20, optimizer_updates=UPDATES, exposures=EXPOSURES,
            concept_threshold=.5, concept_labels='TRAIN-L-derived class-level attribute proxy',
            primary_comparison='P minus N; same resampling; FT0 development only',
            checkpoint_selection='both predeclared final_epoch20', TEST_opened=False)
        path = directory/'RESULTS.json'
        if path.exists():
            require(read_json(path) == result, 'existing raw scores differ')
        else:
            atomic_json(path, result)
        atomic_json(complete, dict(status=result['status'], seal_sha256=sha(seal),
            results_sha256=sha(path), prediction_sha256=hashes, TEST_opened=False,
            checkpoint_selection='fixed epoch20; no VAL-based selection'))


if __name__ == '__main__':
    main()

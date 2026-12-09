"""One fixed epoch-20 VAL evaluation for the predeclared E3 seeds 1-3."""
import argparse
import copy
from pathlib import Path

from ..common import (PACKAGE, atomic_json, configure_paths, read_json, require,
                      sha, source_identity)
from ..improvements_e3.train import C3T_WEIGHT, EPOCHS, EXPOSURES, UPDATES
from ..runtime import cpu_gate, ft_initialization, load_inputs
from .preflight import audit as audit_seed_mapping
from .source import training_source


SEEDS = (1, 2, 3)
DEFAULT_RUN = PACKAGE/'runs/awa2_c3t_e3_ft1_ft3'


def dino_source_files():
    from awa2_c3t_generalization.common import resource_path
    from awa2_c3t_generalization.prepare_v2 import approved_protocol

    spec = approved_protocol()['resources']['dinov2_vitb14']
    identity_path = resource_path(spec['identity'])
    require(sha(identity_path) == spec['identity_sha256'],
            'official DINO source receipt changed')
    identity = read_json(identity_path)
    require(identity['commit'] == spec['commit'], 'official DINO commit changed')
    repo = resource_path(spec['repo']).resolve()
    paths = []
    for name in identity['source_sha256']:
        path = (repo/name).resolve()
        require(path.is_relative_to(repo), 'DINO source path escaped repository')
        paths.append(path)
    return paths


def seal_seed_models(out, selected_sha, expected_cache_sha):
    from ..common import protected_identity
    from ..runtime import prepared_identity

    input_sha = prepared_identity(out)
    expected_source = training_source()
    objective = dict(base='CE+0.05*KL+0.10*BCE_L',
        extra_BCE_weight=0.10, C3T_k=3, C3T_weight=C3T_WEIGHT,
        C3T_normalization='mean over valid TRAIN-L triples')
    entries = []
    for seed in SEEDS:
        directory = out/f'finetune_seed{seed}/E3'
        receipt = read_json(directory/'TRAINING_COMPLETE.json')
        identity = receipt['identity']
        require(receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH'
                and receipt['epoch'] == EPOCHS
                and receipt['optimizer_updates'] == UPDATES
                and receipt['exposures'] == EXPOSURES
                and not receipt['VALIDATION_opened'] and not receipt['TEST_opened'],
                f'FT{seed} must finish its fixed TRAIN-only budget before VAL')
        require(identity['stage'] == 'finetune'
                and identity['seed'] == identity['FT_seed'] == seed
                and identity['arm'] == identity['candidate'] == 'E3'
                and identity['seeds'] == [0, 1, 2, 3]
                and identity['StageA100_sha256'] == selected_sha
                and identity['source'] == source_identity()
                and identity['protected'] == protected_identity()
                and identity['input_sha256'] == input_sha
                and identity['objective'] == objective
                and identity['experiment_source'] == expected_source
                and identity['initialization'] ==
                    'fresh StageA100 copy; Python/NumPy/Torch seed equals FT seed'
                and identity['schedule'] ==
                    f'ft_schedule(image_count=29773,epochs=20,seed={seed})'
                and identity['epochs'] == EPOCHS
                and identity['batch_size'] == 64
                and identity['drop_last'] is False
                and identity['updates_per_model'] == UPDATES,
                f'FT{seed} provenance/objective/split/budget mismatch')
        require(identity['cache_sha256'] == expected_cache_sha,
                f'FT{seed} TRAIN cache differs from frozen E3 FT0')
        checkpoint = directory/'final_epoch20.pt'
        require(sha(checkpoint) == receipt['checkpoint_sha256'],
                f'FT{seed} final checkpoint hash changed')
        entries.append(dict(seed=seed, path=str(checkpoint),
                            sha256=receipt['checkpoint_sha256'], receipt=receipt))
    return dict(status='E3_FT1_FT3_FINAL_MODELS_SEALED', source=source_identity(),
        selected_StageA_sha256=selected_sha, input_sha256=input_sha,
        training_source=expected_source, evaluator_source_sha256=sha(Path(__file__)),
        seeds=entries, TEST_access=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--baseline-run', type=Path,
                        default=PACKAGE/'runs/full_experiment_v14')
    parser.add_argument('--e3-ft0-run', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_e3_ft0')
    parser.add_argument('--stagea-run', type=Path,
                        default=PACKAGE/'runs/stagea_crop_first_v10')
    args = parser.parse_args()
    out = args.run_dir.resolve()
    require(out.is_relative_to(PACKAGE/'runs'),
            'E3 validation output must stay under isolated AwA2 runs')
    audit_seed_mapping(args.baseline_run.resolve(), args.e3_ft0_run.resolve(),
                       args.stagea_run.resolve())
    e3_ft0_receipt = read_json(args.e3_ft0_run.resolve()
        /'finetune_seed0/E3/TRAINING_COMPLETE.json')
    expected_cache_sha = e3_ft0_receipt['identity']['cache_sha256']
    configure_paths(out)
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    from ..evaluate import evaluation_guard

    guard = evaluation_guard(out, args.stagea_run)
    guard.allowed.update(dino_source_files())
    with guard:
        cpu_gate()
        ft_initialization(args, out)
        sealed = seal_seed_models(out, selected['sha256'], expected_cache_sha)
        evaluation_dir = out/'evaluation'
        evaluation_dir.mkdir(exist_ok=True)
        seal_path = evaluation_dir/'IDENTITY.json'
        if seal_path.exists():
            require(read_json(seal_path) == sealed,
                    'existing FT1-FT3 evaluation seal changed; preserve and review')
        else:
            atomic_json(seal_path, sealed)
        results_path = evaluation_dir/'RESULTS.json'
        complete_path = evaluation_dir/'COMPLETE.json'
        if complete_path.exists():
            complete = read_json(complete_path)
            require(complete['status'] == 'COMPLETE_E3_FT1_FT3_FIXED_FINAL_VAL'
                    and complete['seal_sha256'] == sha(seal_path)
                    and complete['results_sha256'] == sha(results_path),
                    'existing FT1-FT3 evaluation receipt changed')
            print('REUSE_COMPLETE_E3_FT1_FT3_FIXED_VAL', flush=True)
            return

        # Every predeclared FT1-FT3 final model is sealed before opening VAL.
        # The shared gate names this capability all16_sealed.
        guard.all16_sealed = True
        guard.phase = 'EVALUATION_ONLY'
        from ..evaluate import val_inputs, val_cache
        from ..common import owner_device
        from ..cache import load_stagea
        from ..metrics import compute_metrics
        from ..models import Student
        import numpy as np
        import torch

        device = owner_device(args.device, out, stagea_run=args.stagea_run)
        p, _, contract = load_inputs(guard)
        rows, labels, concepts = val_inputs(guard, contract)
        pool, cls = val_cache(out, guard, p, rows, contract, device,
                              args.stagea_run, sha(seal_path))
        teacher, stagea_sha = load_stagea(p, contract, 'cpu', args.stagea_run)
        require(stagea_sha == selected['sha256'],
                'fixed VAL feature extractor differs from the training StageA')
        per_seed = []
        with torch.inference_mode():
            for entry in sealed['seeds']:
                packed = torch.load(entry['path'], map_location='cpu',
                                    weights_only=True)
                require(packed['identity'] == entry['receipt']['identity']
                        and packed['precision'] == 'FP32' and packed['AMP'] is False
                        and packed['progress']['updates'] == UPDATES
                        and packed['sampler']['epoch'] == EPOCHS+1
                        and packed['sampler']['next_batch'] == 0,
                        f"FT{entry['seed']} final checkpoint identity/budget mismatch")
                model = Student(copy.deepcopy(teacher))
                model.load_state_dict(packed['model'], strict=True)
                del packed
                model.eval().requires_grad_(False).to(device)
                predictions, concept_predictions = [], []
                for begin in range(0, len(rows), 128):
                    hp = torch.from_numpy(pool[begin:begin+128].copy()).to(device)
                    hd = torch.from_numpy(cls[begin:begin+128].copy()).to(device)
                    output = model(hp, hd)
                    require(torch.isfinite(output['p']).all()
                            and torch.isfinite(output['logits']).all(),
                            f"FT{entry['seed']} produced nonfinite fixed-VAL predictions")
                    predictions.extend(output['logits'].argmax(1).cpu().tolist())
                    concept_predictions.append((output['p'] >= 0.5).cpu().numpy())
                scores = compute_metrics(labels, np.asarray(predictions), concepts,
                                         np.concatenate(concept_predictions))
                per_seed.append(dict(seed=entry['seed'], arm='E3',
                    checkpoint_sha256=entry['sha256'], **scores))
                print('E3_FT_FIXED_FINAL_VAL', entry['seed'], scores, flush=True)
                del model

        bundle = dict(status='COMPLETE_E3_FT1_FT3_FIXED_FINAL_VAL',
            per_seed=per_seed, seeds=list(SEEDS), fixed_epoch=EPOCHS,
            optimizer_updates=UPDATES, concept_threshold=0.5,
            concept_labels='TRAIN-L-derived class-level attribute proxy',
            TEST_opened=False,
            checkpoint_selection='all three predeclared final_epoch20 checkpoints')
        if results_path.exists():
            require(read_json(results_path) == bundle,
                    'existing fixed-final FT1-FT3 metrics differ; preserve and review')
        else:
            atomic_json(results_path, bundle)
        atomic_json(complete_path, dict(status=bundle['status'],
            seal_sha256=sha(seal_path), results_sha256=sha(results_path),
            TEST_opened=False,
            checkpoint_selection='fixed epoch20; no VAL-based selection'))


if __name__ == '__main__':
    main()

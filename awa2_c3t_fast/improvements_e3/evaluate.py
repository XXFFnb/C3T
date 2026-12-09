"""Evaluate the one sealed E3 final checkpoint once on fixed AwA2 VAL."""
import argparse
import copy
from pathlib import Path

from ..common import (PACKAGE, atomic_json, configure_paths, read_json, require,
                      sha, source_identity)
from ..runtime import cpu_gate, ft_initialization, load_inputs
from .train import EPOCHS, EXPOSURES, UPDATES, experiment_source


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


def seal_e3(out, selected_sha):
    from ..common import protected_identity
    from ..runtime import prepared_identity

    directory = out/'finetune_seed0/E3'
    receipt = read_json(directory/'TRAINING_COMPLETE.json')
    identity = receipt['identity']
    training_source = identity['experiment_source']
    current_source = experiment_source()
    evaluator = 'awa2_c3t_fast/improvements_e3/evaluate.py'
    require(set(training_source) == set(current_source)
            and all(training_source[name] == current_source[name]
                    for name in training_source if name != evaluator),
            'E3 training implementation changed after training')
    require(receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH'
            and receipt['epoch'] == EPOCHS
            and receipt['optimizer_updates'] == UPDATES
            and receipt['exposures'] == EXPOSURES
            and not receipt['VALIDATION_opened'] and not receipt['TEST_opened'],
            'E3 must finish the fixed 20-epoch TRAIN-only budget before VAL')
    require(identity['stage'] == 'finetune' and identity['seed'] == 0
            and identity['arm'] == identity['candidate'] == 'E3'
            and identity['StageA100_sha256'] == selected_sha
            and identity['source'] == source_identity()
            and identity['protected'] == protected_identity()
            and identity['input_sha256'] == prepared_identity(out)
            and identity['objective'] == dict(base='CE+0.05*KL+0.10*BCE_L',
                extra_BCE_weight=0.10, C3T_k=3, C3T_weight=0.025,
                C3T_normalization='mean over valid TRAIN-L triples')
            and identity['epochs'] == EPOCHS and identity['batch_size'] == 64
            and not identity['drop_last'] and identity['updates_per_model'] == UPDATES,
            'E3 provenance/objective/split/budget mismatch')
    checkpoint = directory/'final_epoch20.pt'
    require(sha(checkpoint) == receipt['checkpoint_sha256'],
            'E3 final checkpoint hash changed')
    return dict(status='E3_FIXED_FINAL_MODEL_SEALED', source=source_identity(),
        selected_StageA_sha256=selected_sha, input_sha256=identity['input_sha256'],
        training_source=training_source, experiment_source=current_source,
        evaluator_source_sha256=sha(Path(__file__).resolve()), seed=0, arm='E3',
        checkpoint=str(checkpoint), checkpoint_sha256=receipt['checkpoint_sha256'],
        training_receipt=receipt, TEST_access=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-dir', type=Path, default=PACKAGE/'runs/awa2_c3t_e3_ft0')
    parser.add_argument('--stagea-run', type=Path,
                        default=PACKAGE/'runs/stagea_crop_first_v10')
    args = parser.parse_args()
    out = args.run_dir.resolve()
    require(out.is_relative_to(PACKAGE/'runs'),
            'E3 output must remain under isolated AwA2 runs')
    configure_paths(out)
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    from ..evaluate import evaluation_guard

    guard = evaluation_guard(out, args.stagea_run)
    guard.allowed.update(dino_source_files())
    with guard:
        cpu_gate()
        ft_initialization(args, out)
        sealed = seal_e3(out, selected['sha256'])
        evaluation_dir = out/'evaluation'
        evaluation_dir.mkdir(exist_ok=True)
        seal_path = evaluation_dir/'IDENTITY.json'
        if seal_path.exists():
            require(read_json(seal_path) == sealed,
                    'existing E3 evaluation seal changed; preserve and review')
        else:
            atomic_json(seal_path, sealed)
        results_path = evaluation_dir/'RESULTS.json'
        complete_path = evaluation_dir/'COMPLETE.json'
        if complete_path.exists():
            complete = read_json(complete_path)
            require(complete['status'] == 'COMPLETE_E3_FIXED_FINAL_VAL'
                    and complete['seal_sha256'] == sha(seal_path)
                    and complete['results_sha256'] == sha(results_path),
                    'existing E3 evaluation receipt changed')
            print('REUSE_COMPLETE_E3_FIXED_VAL', flush=True)
            return

        # This isolated run has exactly one predeclared final candidate.
        # The shared guard uses this flag to permit only the fixed VAL manifest.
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
                'E3 evaluation StageA differs from its training initialization')
        packed = torch.load(sealed['checkpoint'], map_location='cpu', weights_only=True)
        require(packed['identity'] == sealed['training_receipt']['identity']
                and packed['precision'] == 'FP32' and packed['AMP'] is False
                and packed['progress']['updates'] == UPDATES
                and packed['sampler']['epoch'] == EPOCHS+1
                and packed['sampler']['next_batch'] == 0,
                'E3 final checkpoint budget/identity mismatch')
        model = Student(copy.deepcopy(teacher))
        model.load_state_dict(packed['model'], strict=True)
        del packed
        model.eval().requires_grad_(False).to(device)
        predictions, concept_predictions = [], []
        with torch.inference_mode():
            for begin in range(0, len(rows), 128):
                hp = torch.from_numpy(pool[begin:begin+128].copy()).to(device)
                hd = torch.from_numpy(cls[begin:begin+128].copy()).to(device)
                output = model(hp, hd)
                require(torch.isfinite(output['p']).all()
                        and torch.isfinite(output['logits']).all(),
                        'nonfinite E3 fixed-final predictions')
                predictions.extend(output['logits'].argmax(1).cpu().tolist())
                concept_predictions.append((output['p'] >= 0.5).cpu().numpy())
        scores = compute_metrics(labels, np.asarray(predictions), concepts,
                                 np.concatenate(concept_predictions))
        result = dict(status='COMPLETE_E3_FIXED_FINAL_VAL', candidate='E3', seed=0,
            checkpoint_sha256=sealed['checkpoint_sha256'], **scores)
        bundle = dict(status='COMPLETE_E3_FIXED_FINAL_VAL', per_candidate=[result],
            fixed_epoch=EPOCHS, optimizer_updates=UPDATES, concept_threshold=0.5,
            concept_labels='TRAIN-L-derived class-level attribute proxy',
            TEST_opened=False,
            checkpoint_selection='single predeclared final_epoch20 checkpoint')
        if results_path.exists():
            require(read_json(results_path) == bundle,
                    'existing E3 final metrics differ; preserve and review')
        else:
            atomic_json(results_path, bundle)
        atomic_json(complete_path, dict(status=bundle['status'],
            seal_sha256=sha(seal_path), results_sha256=sha(results_path),
            TEST_opened=False,
            checkpoint_selection='fixed epoch20; no VAL-based selection'))
        print('E3_FIXED_FINAL_VAL', scores, flush=True)


if __name__ == '__main__':
    main()

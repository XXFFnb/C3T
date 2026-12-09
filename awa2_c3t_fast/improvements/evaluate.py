"""Fixed epoch-20 VAL evaluation after all three FT0 candidates are sealed."""
import argparse
import copy
from pathlib import Path

from ..common import (PACKAGE, atomic_json, configure_paths, read_json, require, sha,
                      source_identity, protected_identity)
from ..runtime import cpu_gate, ft_initialization, load_inputs, prepared_identity


CANDIDATES = ('E1', 'E2_L005', 'E2_L0025')
UPDATES = 9320
EXPOSURES = 595460


def improvement_source():
    return {str(path.relative_to(PACKAGE.parent)): sha(path)
            for path in sorted(Path(__file__).parent.glob('*.py'))}


def seal_candidates(out, selected_sha):
    input_sha = prepared_identity(out)
    reuse = read_json(out/'IMPROVEMENT_CACHE_REUSE.json')
    require(reuse['status'] == 'PASS_VERIFIED_TRAIN_CACHE_REUSE',
            'verified source cache receipt is missing')
    training_source = reuse['improvement_source']
    require(set(training_source) == set(improvement_source()),
            'candidate source manifest file set changed')
    # The evaluator import-boundary fix is a downstream-only change. All source
    # files that can alter training semantics remain byte-identical to the
    # run-time preparation receipt and candidate identities.
    for name, expected in training_source.items():
        if name == 'awa2_c3t_fast/improvements/evaluate.py':
            continue
        path = PACKAGE.parent/name
        require(sha(path) == expected, 'training source changed after candidates ran: '+name)
    entries = []
    for candidate in CANDIDATES:
        directory = out/'finetune_seed0'/candidate
        receipt = read_json(directory/'TRAINING_COMPLETE.json')
        ident = receipt['identity']
        require(receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH'
                and receipt['epoch'] == 20 and receipt['optimizer_updates'] == UPDATES
                and receipt['exposures'] == EXPOSURES,
                'all three fixed-final candidate budgets must complete before VAL')
        require(ident['stage'] == 'finetune' and ident['candidate'] == candidate
                and ident['arm'] == candidate and ident['seed'] == 0
                and ident['StageA100_sha256'] == selected_sha
                and ident['source'] == source_identity()
                and ident['protected'] == protected_identity()
                and ident['input_sha256'] == input_sha
                and ident['experiment_source'] == training_source,
                'candidate provenance/source mismatch')
        require(ident['epochs'] == 20 and ident['batch_size'] == 64
                and not ident['drop_last'] and ident['updates_per_model'] == UPDATES
                and not receipt['VALIDATION_opened'] and not receipt['TEST_opened'],
                'candidate split/budget permission violation')
        require(ident['objective']['C3T_k'] == 3
                and ident['objective']['C3T_weight'] in (0.10, 0.05, 0.025),
                'candidate objective specification changed')
        checkpoint = directory/'final_epoch20.pt'
        require(sha(checkpoint) == receipt['checkpoint_sha256'],
                'candidate final checkpoint changed')
        entries.append(dict(candidate=candidate, seed=0, path=str(checkpoint),
                            sha256=receipt['checkpoint_sha256'], receipt=receipt))
    common = [{k: v for k, v in item['receipt']['identity'].items()
               if k not in ('candidate', 'arm', 'objective')} for item in entries]
    require(all(value == common[0] for value in common),
            'candidates do not share the same source/split/environment/budget')
    expected_objectives = {
        'E1': (0.10, 0.10), 'E2_L005': (0.0, 0.05), 'E2_L0025': (0.0, 0.025)}
    for entry in entries:
        objective = entry['receipt']['identity']['objective']
        require((objective['extra_BCE_weight'], objective['C3T_weight']) ==
                expected_objectives[entry['candidate']],
                'candidate objective differs from predeclared design')
    return dict(status='ALL_THREE_FT0_FINAL_MODELS_SEALED',
        source=source_identity(), selected_StageA_sha256=selected_sha,
        input_sha256=input_sha, experiment_source=improvement_source(),
        training_source=training_source,
        evaluator_source_sha256=sha(Path(__file__).resolve()),
        models=entries, TEST_access=False)


def bind_evaluation_seal(evaluation_dir, sealed):
    """Keep a failed pre-VAL seal and safely refresh it after evaluator-only fixes."""
    seal_path = evaluation_dir/'IDENTITY.json'
    if not seal_path.exists():
        atomic_json(seal_path, sealed)
        return
    previous = read_json(seal_path)
    if previous == sealed:
        return

    # A prior run can fail while importing inference dependencies, after sealing
    # the candidates but before opening VAL. Archive that attempt only when no
    # cache or result exists; never replace a seal bound to evaluation outputs.
    cache_dir = evaluation_dir/'VAL_cache'
    cache_has_artifacts = cache_dir.exists() and any(cache_dir.iterdir())
    require(not (evaluation_dir/'RESULTS.json').exists()
            and not (evaluation_dir/'COMPLETE.json').exists()
            and not cache_has_artifacts,
            'evaluation seal changed after VAL artifacts were created; preserve and review')
    evaluator = 'awa2_c3t_fast/improvements/evaluate.py'
    old_source = previous.get('experiment_source', {})
    new_source = sealed.get('experiment_source', {})
    require(set(old_source) == set(new_source)
            and all(old_source[name] == new_source[name]
                    for name in old_source if name != evaluator)
            and previous.get('evaluator_source_sha256') == old_source.get(evaluator)
            and sealed.get('evaluator_source_sha256') == new_source.get(evaluator)
            and {key: value for key, value in previous.items()
                 if key not in ('experiment_source', 'evaluator_source_sha256')}
            == {key: value for key, value in sealed.items()
                if key not in ('experiment_source', 'evaluator_source_sha256')},
            'existing evaluation seal differs beyond evaluator-only source changes')

    archive = evaluation_dir/('IDENTITY_PREVIOUS_'+previous['evaluator_source_sha256'][:16]+'.json')
    if archive.exists():
        require(read_json(archive) == previous, 'archived failed evaluation seal changed')
    else:
        atomic_json(archive, previous)
    atomic_json(seal_path, sealed)
    print('ARCHIVED_INCOMPLETE_PRE_VAL_SEAL', archive, flush=True)


def dino_source_files():
    """Return only the exact source files pinned by the official DINO receipt."""
    from awa2_c3t_generalization.common import resource_path
    from awa2_c3t_generalization.prepare_v2 import approved_protocol

    spec = approved_protocol()['resources']['dinov2_vitb14']
    identity_path = resource_path(spec['identity'])
    require(sha(identity_path) == spec['identity_sha256'], 'DINO source identity changed before evaluation')
    registered = read_json(identity_path)
    require(registered['commit'] == spec['commit'], 'DINO commit changed before evaluation')
    repo = resource_path(spec['repo']).resolve()
    paths = []
    for name in registered['source_sha256']:
        path = (repo/name).resolve()
        require(path.is_relative_to(repo), 'DINO source path escaped repository')
        paths.append(path)
    return paths


def discard_empty_val_cache(out):
    """Remove only an empty directory left by a pre-cache import failure."""
    directory = out/'evaluation/VAL_cache'
    if not directory.exists():
        return
    require(directory.is_dir() and not any(directory.iterdir()),
            'partial VAL cache exists; preserve it and review before resuming')
    directory.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-dir', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_improvements_ft0')
    parser.add_argument('--stagea-run', type=Path,
                        default=PACKAGE/'runs/stagea_crop_first_v10')
    args = parser.parse_args()
    out = args.run_dir.resolve()
    require(out.is_relative_to(PACKAGE/'runs'), 'output must remain under isolated AwA2 runs')
    # Install run-local TMPDIR/MPLCONFIGDIR before the audit hook. Importing
    # torchmetrics -> torchvision -> torch._dynamo asks tempfile for a cache
    # directory; the audit policy correctly rejects writes to global /tmp.
    configure_paths(out)
    from ..lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    # Import only standard-library evaluation gate code before __enter__.
    # The guard must install before torch/numpy/sklearn and model modules load.
    from ..evaluate import evaluation_guard

    guard = evaluation_guard(out, args.stagea_run)
    # load_dino re-hashes the exact official source receipt.  Python files are
    # already admitted by the base guard, but its LICENSE is not; add the
    # receipt's exact paths rather than allowing the whole repository.
    guard.allowed.update(dino_source_files())
    with guard:
        cpu_gate()
        ft_initialization(args, out)
        sealed = seal_candidates(out, selected['sha256'])
        evaluation_dir = out/'evaluation'
        evaluation_dir.mkdir(exist_ok=True)
        bind_evaluation_seal(evaluation_dir, sealed)
        seal_path = evaluation_dir/'IDENTITY.json'
        results_path = evaluation_dir/'RESULTS.json'
        complete_path = evaluation_dir/'COMPLETE.json'
        if complete_path.exists():
            complete = read_json(complete_path)
            require(complete['status'] == 'COMPLETE_THREE_FT0_CANDIDATES_FIXED_FINAL_VAL'
                    and complete['seal_sha256'] == sha(seal_path)
                    and complete['results_sha256'] == sha(results_path),
                    'existing candidate evaluation receipt changed')
            print('REUSE_COMPLETE_FIXED_VAL_EVALUATION', flush=True)
            return

        # Compatibility flag for the existing VAL gate: every predeclared
        # candidate in this three-model experiment is now immutable and sealed.
        guard.all16_sealed = True
        guard.phase = 'EVALUATION_ONLY'
        discard_empty_val_cache(out)
        # Numerical/model dependencies can import numpy.testing and font
        # discovery code; defer them until the audited process boundary exists.
        from ..evaluate import val_inputs, val_cache
        from ..common import owner_device
        from ..cache import load_stagea
        from ..models import Student
        from ..metrics import compute_metrics
        import numpy as np
        import torch

        device = owner_device(args.device, out, stagea_run=args.stagea_run)
        p, _, contract = load_inputs(guard)
        rows, labels, concepts = val_inputs(guard, contract)
        pool, cls = val_cache(out, guard, p, rows, contract, device,
                              args.stagea_run, sha(seal_path))
        teacher, stagea_sha = load_stagea(p, contract, 'cpu', args.stagea_run)
        require(stagea_sha == selected['sha256'], 'evaluation StageA differs from candidate initialization')
        metric_rows = []
        with torch.inference_mode():
            for entry in sealed['models']:
                packed = torch.load(entry['path'], map_location='cpu', weights_only=True)
                require(packed['identity'] == entry['receipt']['identity']
                        and packed['precision'] == 'FP32' and packed['AMP'] is False
                        and packed['progress']['updates'] == UPDATES
                        and packed['sampler']['epoch'] == 21
                        and packed['sampler']['next_batch'] == 0,
                        'final candidate checkpoint format/budget mismatch')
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
                            'nonfinite fixed-final predictions')
                    predictions.extend(output['logits'].argmax(1).cpu().tolist())
                    concept_predictions.append((output['p'] >= 0.5).cpu().numpy())
                scores = compute_metrics(labels, np.asarray(predictions), concepts,
                                         np.concatenate(concept_predictions))
                metric_rows.append(dict(candidate=entry['candidate'], seed=0,
                                        checkpoint_sha256=entry['sha256'], **scores))
                print('FIXED_FINAL_VAL', entry['candidate'], scores, flush=True)
                del model

        bundle = dict(status='COMPLETE_THREE_FT0_CANDIDATES_FIXED_FINAL_VAL',
            per_candidate=metric_rows, fixed_epoch=20, optimizer_updates=UPDATES,
            concept_threshold=0.5, concept_labels='TRAIN-L-derived class-level attribute proxy',
            TEST_opened=False, checkpoint_selection='all three predeclared final_epoch20 checkpoints')
        if results_path.exists():
            require(read_json(results_path) == bundle,
                    'existing final metrics differ; preserve and review')
        else:
            atomic_json(results_path, bundle)
        atomic_json(complete_path, dict(status=bundle['status'], seal_sha256=sha(seal_path),
            results_sha256=sha(results_path), TEST_opened=False,
            checkpoint_selection='fixed epoch20; no VAL-based selection'))


if __name__ == '__main__':
    main()

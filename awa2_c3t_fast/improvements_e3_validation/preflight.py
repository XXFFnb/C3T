"""Read-only CPU audit of the FT1-FT3 seed mapping and frozen E3 controls."""
import argparse
from pathlib import Path

from ..common import (PACKAGE, read_json, require, sha, source_identity)
from ..improvements_e3.train import C3T_WEIGHT, EXTRA_BCE_WEIGHT
from ..lineage import completed_stagea


EPOCHS = 20
UPDATES = 9320
EXPOSURES = 595460
SEEDS = (0, 1, 2, 3)
ARMS = ('B', 'C')
DEFAULT_BASELINE = PACKAGE/'runs/full_experiment_v14'
DEFAULT_E3_FT0 = PACKAGE/'runs/awa2_c3t_e3_ft0'
DEFAULT_STAGEA = PACKAGE/'runs/stagea_crop_first_v10'


def completed_training(path, seed, arm, expected_seeds=SEEDS):
    receipt = read_json(path/'TRAINING_COMPLETE.json')
    identity = receipt['identity']
    require(receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH'
            and receipt['epoch'] == EPOCHS
            and receipt['optimizer_updates'] == UPDATES
            and receipt['exposures'] == EXPOSURES,
            f'{path}: fixed training budget is incomplete')
    require(not receipt['VALIDATION_opened'] and not receipt['TEST_opened'],
            f'{path}: train-time split access violation')
    require(identity['seed'] == seed and identity['arm'] == arm
            and identity['StageA100_sha256']
            and identity['epochs'] == EPOCHS and identity['batch_size'] == 64
            and identity['drop_last'] is False
            and identity['updates_per_model'] == UPDATES
            and identity['seeds'] == list(expected_seeds),
            f'{path}: seed/arm/initialization schedule/budget identity mismatch')
    require(identity['settings'] == dict(num_workers=0, persistent_workers=True,
            pin_memory=True, prefetch_factor=2, diagnostic_every=100,
            checkpoint_every=500), f'{path}: loader/checkpoint settings mismatch')
    return receipt


def verify_baseline_schedule(baseline, seed):
    import numpy as np
    from ..data import ft_schedule

    expected = ft_schedule(29773, EPOCHS, seed)
    require(expected.shape == (EPOCHS, 29773),
            f'FT{seed}: generated schedule shape differs from original budget')
    for arm in ARMS:
        path = baseline/f'finetune_seed{seed}'/arm/'schedule.npy'
        require(path.is_file(), f'FT{seed} {arm}: original schedule.npy is missing')
        recorded = np.load(path, allow_pickle=False)
        require(np.array_equal(recorded, expected),
                f'FT{seed} {arm}: recorded sampler schedule differs from seed mapping')


def audit(baseline, e3_ft0, stagea_run):
    selected = completed_stagea(stagea_run)
    e3_receipt = completed_training(e3_ft0/'finetune_seed0/E3', 0, 'E3',
                                    expected_seeds=(0,))
    e3_identity = e3_receipt['identity']
    require(e3_identity['source'] == source_identity()
            and e3_identity['StageA100_sha256'] == selected['sha256'],
            'E3 FT0 root source/protection/StageA identity is invalid')
    require(e3_identity['objective'] == dict(base='CE+0.05*KL+0.10*BCE_L',
            extra_BCE_weight=EXTRA_BCE_WEIGHT, C3T_k=3,
            C3T_weight=C3T_WEIGHT,
            C3T_normalization='mean over valid TRAIN-L triples'),
            'FT0 E3 objective differs from the frozen protocol')
    require(e3_identity['FT_seed'] == 0
            and e3_identity['schedule'] ==
                'ft_schedule(image_count=29773,epochs=20,seed=0)',
            'E3 FT0 seed initialization/sampler mapping differs')
    require(e3_identity['input_sha256'] == sha(e3_ft0/'INPUTS_READY.json'),
            'E3 FT0 input audit receipt changed')
    e3_training_hash = sha(PACKAGE/'improvements_e3/train.py')
    require(e3_identity['experiment_source'].get(
            'awa2_c3t_fast/improvements_e3/train.py') == e3_training_hash,
            'frozen FT0 E3 training implementation changed')

    baseline_result = read_json(baseline/'evaluation/RESULTS.json')
    baseline_complete = read_json(baseline/'evaluation/COMPLETE.json')
    require(baseline_complete['status'] == 'COMPLETE_ALL16_FIXED_FINAL_VAL'
            and sha(baseline/'evaluation/RESULTS.json') ==
                baseline_complete['RESULTS_sha256'],
            'original all-seed fixed-final B/C evaluation receipt is incomplete')
    e3_result = read_json(e3_ft0/'evaluation/RESULTS.json')
    e3_complete = read_json(e3_ft0/'evaluation/COMPLETE.json')
    require(e3_result['status'] == 'COMPLETE_E3_FIXED_FINAL_VAL'
            and e3_complete['status'] == e3_result['status']
            and sha(e3_ft0/'evaluation/RESULTS.json') ==
                e3_complete['results_sha256']
            and e3_complete['TEST_opened'] is False,
            'fixed-final E3 FT0 evaluation receipt is incomplete')
    require(float(e3_result['per_candidate'][0]['seed']) == 0
            and e3_result['concept_threshold'] == 0.5
            and e3_result['optimizer_updates'] == UPDATES,
            'E3 FT0 evaluation seed/threshold/budget mismatch')

    mappings = []
    for seed in SEEDS:
        verify_baseline_schedule(baseline, seed)
        receipts = {}
        for arm in ARMS:
            receipts[arm] = completed_training(
                baseline/f'finetune_seed{seed}'/arm, seed, arm)
        b_identity, c_identity = (receipts[arm]['identity'] for arm in ARMS)
        for arm, identity in (('B', b_identity), ('C', c_identity)):
            require(identity['StageA100_sha256'] == e3_identity['StageA100_sha256']
                    and identity['source'] == e3_identity['source']
                    and identity['protected'] == e3_identity['protected']
                    and identity['input_sha256'] == e3_identity['input_sha256']
                    and identity['cache_sha256'] == e3_identity['cache_sha256']
                    and identity['environment'] == e3_identity['environment']
                    and identity['settings'] == e3_identity['settings'],
                    f'FT{seed} {arm}: StageA/input/cache/seed schedule differs from E3')
            require(identity['arms'] == ['B', 'C', 'D', 'M'],
                    f'FT{seed} {arm}: original paired-arm identity changed')
        require(b_identity['input_sha256'] == c_identity['input_sha256']
                and b_identity['cache_sha256'] == c_identity['cache_sha256']
                and b_identity['environment'] == c_identity['environment']
                and b_identity['settings'] == c_identity['settings'],
                f'FT{seed}: original B/C training identities are not paired')
        expected_result_rows = [row for row in baseline_result['per_seed']
                                if int(row['seed']) == seed
                                and row['arm'] in ARMS]
        require(len(expected_result_rows) == 2,
                f'FT{seed}: existing B/C metrics are incomplete')
        mappings.append(dict(seed=seed,
            StageA100_sha256=e3_identity['StageA100_sha256'],
            B_updates=receipts['B']['optimizer_updates'],
            C_updates=receipts['C']['optimizer_updates'],
            input_sha256=b_identity['input_sha256'],
            cache_sha256=b_identity['cache_sha256'],
            baseline_schedule_verified=True))

    return mappings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--e3-ft0-run', type=Path, default=DEFAULT_E3_FT0)
    parser.add_argument('--stagea-run', type=Path, default=DEFAULT_STAGEA)
    args = parser.parse_args()
    result = audit(args.baseline_run.resolve(), args.e3_ft0_run.resolve(),
                   args.stagea_run.resolve())
    print('E3_FT1_FT3_STATIC_PREFLIGHT_PASS')
    for row in result:
        print('SEED_MAPPING_PASS', row)


if __name__ == '__main__':
    main()

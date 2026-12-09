import argparse
import os
import subprocess
from pathlib import Path

from run_problem6_experiments import PYTHON, build_seeded_final_eval_command, command_to_text


DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_METHODS = [
    "sscbm_finetune",
    "oversampling",
    "reweighting",
    "class_balanced_loss",
    "feature_mixup",
]

METHOD_NAMES = {
    "sscbm_finetune": "SSCBM finetune",
    "oversampling": "Oversampling",
    "reweighting": "Reweighting",
    "class_balanced_loss": "Class-balanced loss",
    "feature_mixup": "Feature mixup",
}


def model_summary_exists(result_dir):
    return (Path(result_dir) / "model_summary.csv").exists()


def run_command(command, run):
    print(command_to_text(command))
    if run:
        subprocess.run(command, check=True)


def run_setup(seed, run):
    baseline_dir = f"checkpoints/CUB-200-2011_seed{seed}"
    baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
    aux_dir = f"data/D-CGFS_Auxiliary_seed{seed}"
    pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")

    if not Path(baseline_checkpoint).exists():
        run_command(
            [
                PYTHON,
                "main.py",
                "--dataset",
                "CUB-200-2011",
                "--device",
                "cuda",
                "--image_encoder",
                "resnet34",
                "--seed",
                str(seed),
                "--fixed_save_dir",
                baseline_dir,
            ],
            run,
        )

    if not Path(pair_csv).exists():
        run_command(
            [
                PYTHON,
                "find_weak_classes.py",
                "--dataset",
                "CUB-200-2011",
                "--checkpoint",
                baseline_checkpoint,
                "--save-dir",
                aux_dir,
                "--seed",
                str(seed),
            ],
            run,
        )
        run_command(
            [
                PYTHON,
                "step1_generate_mapping.py",
                "--dataset",
                "CUB-200-2011",
                "--checkpoint",
                baseline_checkpoint,
                "--save-dir",
                aux_dir,
            ],
            run,
        )

    return baseline_checkpoint, pair_csv


def run_baseline_if_missing(method, seed, baseline_checkpoint, pair_csv, run):
    checkpoint = f"checkpoints/cub_seed{seed}_{method}.pt"
    eval_dir = f"final_evaluation_results/cub_seed{seed}_{method}"
    if model_summary_exists(eval_dir):
        print(f"SKIP CUB seed{seed} {method}: {eval_dir}/model_summary.csv exists")
        return

    if not Path(checkpoint).exists():
        run_command(
            [
                PYTHON,
                "step3_balance_training.py",
                "--method",
                method,
                "--dataset",
                "CUB-200-2011",
                "--checkpoint",
                baseline_checkpoint,
                "--pair-csv",
                pair_csv,
                "--output-checkpoint",
                checkpoint,
                "--seed",
                str(seed),
            ],
            run,
        )

    run_command(
        build_seeded_final_eval_command(
            checkpoint=checkpoint,
            candidate_name=f"{METHOD_NAMES[method]} CUB seed{seed}",
            save_dir=eval_dir,
            dataset="CUB-200-2011",
            pair_csv=pair_csv,
            baseline_checkpoint=baseline_checkpoint,
            seed=seed,
        ),
        run,
    )


def main():
    parser = argparse.ArgumentParser(description="Run only missing CUB broad-baseline seed sweep results.")
    parser.add_argument("--run", action="store_true", help="Execute commands. Default prints missing commands.")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    args = parser.parse_args()

    for seed in args.seeds:
        print(f"\n[CUB seed{seed}]")
        baseline_checkpoint, pair_csv = run_setup(seed, args.run)
        for method in args.methods:
            run_baseline_if_missing(method, seed, baseline_checkpoint, pair_csv, args.run)

    run_command([PYTHON, "summarize_cub_broad_baseline_seeds.py"], args.run)


if __name__ == "__main__":
    main()

import argparse
import os
import subprocess
from pathlib import Path

from dcgfs_config import METHOD_ACRONYM
from run_problem6_experiments import (
    PYTHON,
    build_dcgfs_train_command,
    build_pair_topk_synthesis_command,
    build_seeded_final_eval_command,
    command_to_text,
)


DEFAULT_DATASETS = ["AwA2", "PBC", "7pt"]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


def dataset_tag(dataset):
    return dataset.lower().replace("-", "_")


def model_summary_exists(result_dir):
    return (Path(result_dir) / "model_summary.csv").exists()


def run_command(command, run):
    print(command_to_text(command))
    if run:
        subprocess.run(command, check=True)


def run_setup(dataset, seed, run):
    tag = dataset_tag(dataset)
    baseline_dir = f"checkpoints/{tag}_seed{seed}"
    baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
    aux_dir = f"data/D-CGFS_Auxiliary_{tag}_seed{seed}"
    pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")

    if not Path(baseline_checkpoint).exists():
        run_command(
            [
                PYTHON,
                "main.py",
                "--dataset",
                dataset,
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
                dataset,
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
                dataset,
                "--checkpoint",
                baseline_checkpoint,
                "--save-dir",
                aux_dir,
            ],
            run,
        )

    return baseline_checkpoint, aux_dir, pair_csv


def run_reweighting_if_missing(dataset, seed, baseline_checkpoint, pair_csv, run):
    tag = dataset_tag(dataset)
    checkpoint = f"checkpoints/{tag}_seed{seed}_reweighting.pt"
    eval_dir = f"final_evaluation_results/{tag}_seed{seed}_reweighting"
    if model_summary_exists(eval_dir):
        print(f"SKIP {dataset} seed{seed} reweighting: {eval_dir}/model_summary.csv exists")
        return

    if not Path(checkpoint).exists():
        run_command(
            [
                PYTHON,
                "step3_balance_training.py",
                "--method",
                "reweighting",
                "--dataset",
                dataset,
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
            candidate_name=f"Reweighting {dataset} seed{seed}",
            save_dir=eval_dir,
            dataset=dataset,
            pair_csv=pair_csv,
            baseline_checkpoint=baseline_checkpoint,
            seed=seed,
        ),
        run,
    )


def run_dcgfs_if_missing(dataset, seed, baseline_checkpoint, aux_dir, pair_csv, run):
    tag = dataset_tag(dataset)
    gen_dir = f"generated_data/{tag}_seed{seed}_target_score_w015"
    checkpoint = f"checkpoints/{tag}_seed{seed}_dcgfs_target_score_w015.pt"
    eval_dir = f"final_evaluation_results/{tag}_seed{seed}_dcgfs_target_score_w015"
    metadata_path = Path(gen_dir) / "synthesized_metadata.csv"

    if model_summary_exists(eval_dir):
        print(f"SKIP {dataset} seed{seed} D-CGFS: {eval_dir}/model_summary.csv exists")
        return

    if not metadata_path.exists():
        run_command(
            build_pair_topk_synthesis_command(
                output_dir=gen_dir,
                dataset=dataset,
                aux_dir=aux_dir,
            )
            + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
            run,
        )

    if not Path(checkpoint).exists():
        run_command(
            build_dcgfs_train_command(
                checkpoint=checkpoint,
                gen_dir=gen_dir,
                dataset=dataset,
                pair_csv=pair_csv,
            )
            + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
            run,
        )

    run_command(
        build_seeded_final_eval_command(
            checkpoint=checkpoint,
            candidate_name=f"{METHOD_ACRONYM} {dataset} seed{seed} main",
            save_dir=eval_dir,
            dataset=dataset,
            pair_csv=pair_csv,
            baseline_checkpoint=baseline_checkpoint,
            seed=seed,
        ),
        run,
    )


def main():
    parser = argparse.ArgumentParser(description="Run only missing Reweighting vs D-CGFS seed-sweep results.")
    parser.add_argument("--run", action="store_true", help="Execute commands. Default prints the missing commands.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    args = parser.parse_args()

    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"\n[{dataset} seed{seed}]")
            baseline_checkpoint, aux_dir, pair_csv = run_setup(dataset, seed, args.run)
            run_reweighting_if_missing(dataset, seed, baseline_checkpoint, pair_csv, args.run)
            run_dcgfs_if_missing(dataset, seed, baseline_checkpoint, aux_dir, pair_csv, args.run)

    run_command([PYTHON, "summarize_reweight_dcgfs_seed_sweeps.py"], args.run)


if __name__ == "__main__":
    main()

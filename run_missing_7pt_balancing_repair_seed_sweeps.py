import argparse
import subprocess
from pathlib import Path

from dcgfs_config import METHOD_ACRONYM
from run_missing_reweight_dcgfs_seed_sweeps import dataset_tag, model_summary_exists, run_setup
from run_problem6_experiments import (
    PYTHON,
    build_dcgfs_train_command,
    build_pair_topk_synthesis_command,
    build_seeded_final_eval_command,
    command_to_text,
)


DATASET = "7pt"
DEFAULT_SEEDS = [0, 1, 2, 3, 4]

VARIANTS = {
    "class_balanced_loss": {
        "suffix": "cb",
        "extra_args": ["--enable-class-balanced-task-loss"],
        "candidate_suffix": "class-balanced task loss",
    },
    "target_weight_w15": {
        "suffix": "tw15",
        "extra_args": ["--enable-target-class-weighted-loss", "--target-class-loss-weight", "1.5"],
        "candidate_suffix": "target-class weight 1.5",
    },
    "target_weight_w20": {
        "suffix": "tw20",
        "extra_args": ["--enable-target-class-weighted-loss", "--target-class-loss-weight", "2.0"],
        "candidate_suffix": "target-class weight 2.0",
    },
}


def run_command(command, run):
    print(command_to_text(command))
    if run:
        subprocess.run(command, check=True)


def ensure_synthetic_data(seed, baseline_checkpoint, aux_dir, run):
    tag = dataset_tag(DATASET)
    gen_dir = f"generated_data/{tag}_seed{seed}_target_score_w015"
    metadata_path = Path(gen_dir) / "synthesized_metadata.csv"
    if metadata_path.exists():
        return gen_dir

    run_command(
        build_pair_topk_synthesis_command(
            output_dir=gen_dir,
            dataset=DATASET,
            aux_dir=aux_dir,
        )
        + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
        run,
    )
    return gen_dir


def run_variant_if_missing(seed, variant_key, baseline_checkpoint, aux_dir, pair_csv, run):
    variant = VARIANTS[variant_key]
    tag = dataset_tag(DATASET)
    suffix = variant["suffix"]
    gen_dir = ensure_synthetic_data(seed, baseline_checkpoint, aux_dir, run)
    checkpoint = f"checkpoints/{tag}_seed{seed}_dcgfs_target_score_w015_{suffix}.pt"
    eval_dir = f"final_evaluation_results/{tag}_seed{seed}_dcgfs_target_score_w015_{suffix}"

    if model_summary_exists(eval_dir):
        print(f"SKIP {DATASET} seed{seed} {variant_key}: {eval_dir}/model_summary.csv exists")
        return

    if not Path(checkpoint).exists():
        run_command(
            build_dcgfs_train_command(
                checkpoint=checkpoint,
                gen_dir=gen_dir,
                dataset=DATASET,
                pair_csv=pair_csv,
                extra_args=variant["extra_args"],
            )
            + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
            run,
        )

    run_command(
        build_seeded_final_eval_command(
            checkpoint=checkpoint,
            candidate_name=f"{METHOD_ACRONYM} {DATASET} seed{seed} {variant['candidate_suffix']}",
            save_dir=eval_dir,
            dataset=DATASET,
            pair_csv=pair_csv,
            baseline_checkpoint=baseline_checkpoint,
            seed=seed,
        ),
        run,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run missing 7pt D-CGFS balancing-repair seed-sweep variants."
    )
    parser.add_argument("--run", action="store_true", help="Execute commands. Default prints missing commands.")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANTS),
        default=["class_balanced_loss"],
        help="Repair variants to run. Default runs only the minimal class-balanced repair.",
    )
    args = parser.parse_args()

    for seed in args.seeds:
        print(f"\n[{DATASET} seed{seed}]")
        baseline_checkpoint, aux_dir, pair_csv = run_setup(DATASET, seed, args.run)
        for variant_key in args.variants:
            run_variant_if_missing(
                seed=seed,
                variant_key=variant_key,
                baseline_checkpoint=baseline_checkpoint,
                aux_dir=aux_dir,
                pair_csv=pair_csv,
                run=args.run,
            )

    run_command([PYTHON, "summarize_7pt_balancing_repair_sweeps.py"], args.run)


if __name__ == "__main__":
    main()

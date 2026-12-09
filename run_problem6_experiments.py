# ==========================================================================================
# D-CGFS Problem 6 experiment scheduler
#
# Current project policy:
# - The paper main method is `dcgfs_target_score_w015`.
# - Feature refinement, retrieval residual, model-aware D, and hybrid pair refinement are
#   archived diagnostic branches. They are intentionally not exposed as runnable groups here.
# - This script keeps only the reproducible main line, strong baselines, paper ablations,
#   reporting, and second-dataset readiness checks.
# ==========================================================================================

import argparse
import os
import subprocess

import pandas as pd

from dcgfs_config import (
    BASE_PRESERVATION_WEIGHT,
    METHOD_ACRONYM,
    PAIR_SCORE_BASE_WEIGHT,
    PAIR_SCORE_TARGET_WEIGHT,
)


PYTHON = ".venv/bin/python"
SAVE_DIR = "problem6_experiment_protocol"

MAIN_NAME = "dcgfs_target_score_w015"
MAIN_GEN_DIR = "generated_data/problem6_target_score_w015"
MAIN_CHECKPOINT = "checkpoints/problem6_dcgfs_target_score_w015.pt"
MAIN_FINAL_DIR = "final_evaluation_results/problem6_dcgfs_target_score_w015"
MAIN_EXPLAIN_DIR = "explainability_results/problem6_dcgfs_target_score_w015"
PAIR_TOPK = "500"

AWA2_AUX_DIR = "data/D-CGFS_Auxiliary_AwA2"
AWA2_NAME = "awa2_dcgfs_target_score_w015"
AWA2_GEN_DIR = "generated_data/awa2_target_score_w015"
AWA2_CHECKPOINT = "checkpoints/awa2_dcgfs_target_score_w015.pt"
AWA2_FINAL_DIR = "final_evaluation_results/awa2_dcgfs_target_score_w015"

PBC_AUX_DIR = "data/D-CGFS_Auxiliary_PBC"
PBC_NAME = "pbc_dcgfs_target_score_w015"
PBC_GEN_DIR = "generated_data/pbc_target_score_w015"
PBC_CHECKPOINT = "checkpoints/pbc_dcgfs_target_score_w015.pt"
PBC_FINAL_DIR = "final_evaluation_results/pbc_dcgfs_target_score_w015"

SEVEN_PT_AUX_DIR = "data/D-CGFS_Auxiliary_7pt"
SEVEN_PT_NAME = "7pt_dcgfs_target_score_w015"
SEVEN_PT_GEN_DIR = "generated_data/7pt_target_score_w015"
SEVEN_PT_CHECKPOINT = "checkpoints/7pt_dcgfs_target_score_w015.pt"
SEVEN_PT_FINAL_DIR = "final_evaluation_results/7pt_dcgfs_target_score_w015"


def build_pair_topk_synthesis_command(
    output_dir=MAIN_GEN_DIR,
    pair_topk=PAIR_TOPK,
    target_weight=PAIR_SCORE_TARGET_WEIGHT,
    base_weight=PAIR_SCORE_BASE_WEIGHT,
    dataset=None,
    aux_dir=None,
    extra_args=None,
):
    """Build the official D-CGFS synthesis command."""
    command = [
        PYTHON,
        "step2_synthesize_data.py",
        "--ablation-mode",
        "pair_topk_filter",
        "--output-dir",
        output_dir,
        "--pair-topk",
        str(pair_topk),
        "--no-enable-quality-fallback",
        "--pair-score-target-weight",
        str(target_weight),
        "--pair-score-base-weight",
        str(base_weight),
    ]
    if dataset:
        command.extend(["--dataset", dataset])
    if aux_dir:
        command.extend(["--aux-dir", aux_dir])
    if extra_args:
        command.extend(extra_args)
    return command


def build_dcgfs_train_command(
    checkpoint,
    gen_dir=MAIN_GEN_DIR,
    enable_base_preservation=True,
    base_preservation_weight=BASE_PRESERVATION_WEIGHT,
    dataset=None,
    pair_csv=None,
    extra_args=None,
):
    """Build a D-CGFS training command."""
    command = [
        PYTHON,
        "step3_balance_training.py",
        "--method",
        "dcgfs",
        "--gen-data-dir",
        gen_dir,
        "--output-checkpoint",
        checkpoint,
    ]
    if dataset:
        command.extend(["--dataset", dataset])
    if pair_csv:
        command.extend(["--pair-csv", pair_csv])
    if enable_base_preservation:
        command.extend(
            [
                "--enable-base-preservation",
                "--base-preservation-weight",
                str(base_preservation_weight),
            ]
        )
    if extra_args:
        command.extend(extra_args)
    return command


def build_final_eval_command(checkpoint, candidate_name, save_dir):
    """Build the final classification evaluation command."""
    return [
        PYTHON,
        "step4_final_evaluation.py",
        "--candidate-checkpoint",
        checkpoint,
        "--candidate-name",
        candidate_name,
        "--save-dir",
        save_dir,
    ]


def build_final_eval_command_for_dataset(checkpoint, candidate_name, save_dir, dataset=None, pair_csv=None):
    command = build_final_eval_command(checkpoint, candidate_name, save_dir)
    if dataset:
        command.extend(["--dataset", dataset])
    if pair_csv:
        command.extend(["--pair-csv", pair_csv])
    return command


def build_seeded_final_eval_command(checkpoint, candidate_name, save_dir, dataset, pair_csv, baseline_checkpoint, seed):
    command = build_final_eval_command_for_dataset(
        checkpoint=checkpoint,
        candidate_name=candidate_name,
        save_dir=save_dir,
        dataset=dataset,
        pair_csv=pair_csv,
    )
    command.extend(["--baseline-checkpoint", baseline_checkpoint, "--seed", str(seed)])
    return command


def build_explain_eval_command(checkpoint, candidate_name, save_dir):
    """Build the concept/explainability evaluation command."""
    return [
        PYTHON,
        "step5_explainability_evaluation.py",
        "--candidate-checkpoint",
        checkpoint,
        "--candidate-name",
        candidate_name,
        "--save-dir",
        save_dir,
    ]


def build_baseline_train_command(method, checkpoint):
    return [
        PYTHON,
        "step3_balance_training.py",
        "--method",
        method,
        "--output-checkpoint",
        checkpoint,
    ]


def build_record(group, name, commands, checkpoint="", eval_dir="", explain_dir=""):
    return {
        "group": group,
        "name": name,
        "commands": commands,
        "checkpoint": checkpoint,
        "eval_dir": eval_dir,
        "explain_dir": explain_dir,
    }


def build_main_records():
    return [
        build_record(
            group="main",
            name=MAIN_NAME,
            commands=[
                [PYTHON, "step1_generate_mapping.py"],
                build_pair_topk_synthesis_command(MAIN_GEN_DIR),
                [PYTHON, "check_synthetic_data.py", "--gen-data-dir", MAIN_GEN_DIR, "--num-samples", "5"],
                build_dcgfs_train_command(MAIN_CHECKPOINT, MAIN_GEN_DIR),
                build_final_eval_command(MAIN_CHECKPOINT, f"{METHOD_ACRONYM} target_score_w015", MAIN_FINAL_DIR),
                build_explain_eval_command(MAIN_CHECKPOINT, f"{METHOD_ACRONYM} target_score_w015", MAIN_EXPLAIN_DIR),
            ],
            checkpoint=MAIN_CHECKPOINT,
            eval_dir=MAIN_FINAL_DIR,
            explain_dir=MAIN_EXPLAIN_DIR,
        )
    ]


def build_awa2_main_records():
    pair_csv = os.path.join(AWA2_AUX_DIR, "target_base_pairs.csv")
    return [
        build_record(
            group="awa2_main",
            name=AWA2_NAME,
            commands=[
                [PYTHON, "find_weak_classes.py", "--dataset", "AwA2", "--save-dir", AWA2_AUX_DIR],
                [PYTHON, "step1_generate_mapping.py", "--dataset", "AwA2", "--save-dir", AWA2_AUX_DIR],
                build_pair_topk_synthesis_command(
                    output_dir=AWA2_GEN_DIR,
                    dataset="AwA2",
                    aux_dir=AWA2_AUX_DIR,
                ),
                [PYTHON, "check_synthetic_data.py", "--dataset", "AwA2", "--gen-data-dir", AWA2_GEN_DIR, "--num-samples", "5"],
                build_dcgfs_train_command(
                    checkpoint=AWA2_CHECKPOINT,
                    gen_dir=AWA2_GEN_DIR,
                    dataset="AwA2",
                    pair_csv=pair_csv,
                ),
                build_final_eval_command_for_dataset(
                    checkpoint=AWA2_CHECKPOINT,
                    candidate_name=f"{METHOD_ACRONYM} AwA2 target_score_w015",
                    save_dir=AWA2_FINAL_DIR,
                    dataset="AwA2",
                    pair_csv=pair_csv,
                ),
            ],
            checkpoint=AWA2_CHECKPOINT,
            eval_dir=AWA2_FINAL_DIR,
        )
    ]


def build_dataset_main_record(dataset, aux_dir, name, gen_dir, checkpoint, final_dir):
    pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")
    return build_record(
        group=f"{dataset.lower()}_main",
        name=name,
        commands=[
            [PYTHON, "find_weak_classes.py", "--dataset", dataset, "--save-dir", aux_dir],
            [PYTHON, "step1_generate_mapping.py", "--dataset", dataset, "--save-dir", aux_dir],
            build_pair_topk_synthesis_command(
                output_dir=gen_dir,
                dataset=dataset,
                aux_dir=aux_dir,
            ),
            [PYTHON, "check_synthetic_data.py", "--dataset", dataset, "--gen-data-dir", gen_dir, "--num-samples", "5"],
            build_dcgfs_train_command(
                checkpoint=checkpoint,
                gen_dir=gen_dir,
                dataset=dataset,
                pair_csv=pair_csv,
            ),
            build_final_eval_command_for_dataset(
                checkpoint=checkpoint,
                candidate_name=f"{METHOD_ACRONYM} {dataset} target_score_w015",
                save_dir=final_dir,
                dataset=dataset,
                pair_csv=pair_csv,
            ),
        ],
        checkpoint=checkpoint,
        eval_dir=final_dir,
    )


def build_pbc_main_records():
    return [
        build_dataset_main_record(
            dataset="PBC",
            aux_dir=PBC_AUX_DIR,
            name=PBC_NAME,
            gen_dir=PBC_GEN_DIR,
            checkpoint=PBC_CHECKPOINT,
            final_dir=PBC_FINAL_DIR,
        )
    ]


def build_7pt_main_records():
    return [
        build_dataset_main_record(
            dataset="7pt",
            aux_dir=SEVEN_PT_AUX_DIR,
            name=SEVEN_PT_NAME,
            gen_dir=SEVEN_PT_GEN_DIR,
            checkpoint=SEVEN_PT_CHECKPOINT,
            final_dir=SEVEN_PT_FINAL_DIR,
        )
    ]


def build_7pt_seed_sweep_records():
    records = []
    for seed in [0, 1, 2, 3, 4]:
        baseline_dir = f"checkpoints/7pt_seed{seed}"
        baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
        aux_dir = f"data/D-CGFS_Auxiliary_7pt_seed{seed}"
        pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")
        gen_dir = f"generated_data/7pt_seed{seed}_target_score_w015"
        checkpoint = f"checkpoints/7pt_seed{seed}_dcgfs_target_score_w015.pt"
        final_dir = f"final_evaluation_results/7pt_seed{seed}_dcgfs_target_score_w015"
        records.append(
            build_record(
                group="7pt_seed_sweep",
                name=f"7pt_seed{seed}_dcgfs_target_score_w015",
                commands=[
                    [
                        PYTHON,
                        "main.py",
                        "--dataset",
                        "7pt",
                        "--device",
                        "cuda",
                        "--image_encoder",
                        "resnet34",
                        "--seed",
                        str(seed),
                        "--fixed_save_dir",
                        baseline_dir,
                    ],
                    [
                        PYTHON,
                        "find_weak_classes.py",
                        "--dataset",
                        "7pt",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--save-dir",
                        aux_dir,
                        "--seed",
                        str(seed),
                    ],
                    [
                        PYTHON,
                        "step1_generate_mapping.py",
                        "--dataset",
                        "7pt",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--save-dir",
                        aux_dir,
                    ],
                    build_pair_topk_synthesis_command(
                        output_dir=gen_dir,
                        dataset="7pt",
                        aux_dir=aux_dir,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    [
                        PYTHON,
                        "check_synthetic_data.py",
                        "--dataset",
                        "7pt",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--gen-data-dir",
                        gen_dir,
                        "--num-samples",
                        "5",
                    ],
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=gen_dir,
                        dataset="7pt",
                        pair_csv=pair_csv,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_seeded_final_eval_command(
                        checkpoint=checkpoint,
                        candidate_name=f"{METHOD_ACRONYM} 7pt seed{seed} target_score_w015",
                        save_dir=final_dir,
                        dataset="7pt",
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=seed,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=final_dir,
            )
        )
    return records


def build_cub_seed_sweep_extra_records():
    records = []
    for seed in [0, 1, 3, 4]:
        baseline_dir = f"checkpoints/CUB-200-2011_seed{seed}"
        baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
        aux_dir = f"data/D-CGFS_Auxiliary_seed{seed}"
        pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")
        gen_dir = f"generated_data/problem6_seed{seed}_target_score_w015"
        checkpoint = f"checkpoints/problem6_seed{seed}_dcgfs_target_score_w015.pt"
        final_dir = f"final_evaluation_results/problem6_seed{seed}_dcgfs_target_score_w015"
        records.append(
            build_record(
                group="cub_seed_sweep_extra",
                name=f"cub_seed{seed}_dcgfs_target_score_w015",
                commands=[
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
                    build_pair_topk_synthesis_command(
                        output_dir=gen_dir,
                        dataset="CUB-200-2011",
                        aux_dir=aux_dir,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    [
                        PYTHON,
                        "check_synthetic_data.py",
                        "--dataset",
                        "CUB-200-2011",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--gen-data-dir",
                        gen_dir,
                        "--num-samples",
                        "5",
                    ],
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=gen_dir,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_seeded_final_eval_command(
                        checkpoint=checkpoint,
                        candidate_name=f"{METHOD_ACRONYM} CUB seed{seed} target_score_w015",
                        save_dir=final_dir,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=seed,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=final_dir,
            )
        )
    return records


def build_cub_three_method_seed_sweep_records():
    """
    Run the decisive CUB 5-seed comparison after target-push diagnostics.

    Methods:
    - Reweighting: strongest simple imbalance baseline.
    - D-CGFS main: conservative paper-line method.
    - D-CGFS best v4: current best complementary variant for macro-F1 / target-to-base tradeoff.
    """
    records = []
    for seed in [0, 1, 2, 3, 4]:
        baseline_dir = f"checkpoints/CUB-200-2011_seed{seed}"
        baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
        aux_dir = f"data/D-CGFS_Auxiliary_seed{seed}"
        pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")

        main_gen_dir = f"generated_data/problem6_seed{seed}_target_score_w015"
        main_checkpoint = f"checkpoints/problem6_seed{seed}_dcgfs_target_score_w015.pt"
        main_eval_dir = f"final_evaluation_results/problem6_seed{seed}_dcgfs_target_score_w015"

        reweight_checkpoint = f"checkpoints/cub_seed{seed}_reweighting.pt"
        reweight_eval_dir = f"final_evaluation_results/cub_seed{seed}_reweighting"

        best_gen_dir = f"generated_data/cub_seed{seed}_target_push_v3_aligned_pred_disc_synth"
        best_checkpoint = f"checkpoints/cub_seed{seed}_dcgfs_best_v4.pt"
        best_eval_dir = f"final_evaluation_results/cub_seed{seed}_dcgfs_best_v4"
        best_train_args = [
            "--disable-teacher-consistency",
            "--synthetic-task-concept-source",
            "predicted_disc_mix",
            "--allow-synthetic-task-concept-grad",
            "--synthetic-loss-weight",
            "1.0",
            "--enable-target-class-weighted-loss",
            "--target-class-loss-weight",
            "2.0",
        ]

        records.append(
            build_record(
                group="cub_three_method_seed_sweep",
                name=f"cub_seed{seed}_three_method",
                commands=[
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
                    [
                        PYTHON,
                        "step3_balance_training.py",
                        "--method",
                        "reweighting",
                        "--dataset",
                        "CUB-200-2011",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--pair-csv",
                        pair_csv,
                        "--output-checkpoint",
                        reweight_checkpoint,
                        "--seed",
                        str(seed),
                    ],
                    build_seeded_final_eval_command(
                        checkpoint=reweight_checkpoint,
                        candidate_name=f"Reweighting CUB seed{seed}",
                        save_dir=reweight_eval_dir,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=seed,
                    ),
                    build_pair_topk_synthesis_command(
                        output_dir=main_gen_dir,
                        dataset="CUB-200-2011",
                        aux_dir=aux_dir,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_dcgfs_train_command(
                        checkpoint=main_checkpoint,
                        gen_dir=main_gen_dir,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_seeded_final_eval_command(
                        checkpoint=main_checkpoint,
                        candidate_name=f"{METHOD_ACRONYM} CUB seed{seed} main",
                        save_dir=main_eval_dir,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=seed,
                    ),
                    build_pair_topk_synthesis_command(
                        output_dir=best_gen_dir,
                        dataset="CUB-200-2011",
                        aux_dir=aux_dir,
                        extra_args=[
                            "--fusion-mode",
                            "aligned_pool",
                            "--synthesis-task-concept-source",
                            "predicted_disc_mix",
                        ],
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_dcgfs_train_command(
                        checkpoint=best_checkpoint,
                        gen_dir=best_gen_dir,
                        enable_base_preservation=False,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                        extra_args=best_train_args,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_seeded_final_eval_command(
                        checkpoint=best_checkpoint,
                        candidate_name=f"{METHOD_ACRONYM} CUB seed{seed} best v4",
                        save_dir=best_eval_dir,
                        dataset="CUB-200-2011",
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=seed,
                    ),
                ],
                checkpoint=best_checkpoint,
                eval_dir=best_eval_dir,
            )
        )

    records.append(
        build_record(
            group="cub_three_method_seed_sweep",
            name="cub_three_method_seed_summary",
            commands=[[PYTHON, "summarize_cub_three_method_seeds.py"]],
            eval_dir="paper_tables/cub_three_method_seed_summary.csv",
        )
    )
    return records


def build_7pt_labeled_ratio_sweep_records():
    records = []
    for ratio_tag, ratio in [("r005", "0.05"), ("r020", "0.2")]:
        baseline_dir = f"checkpoints/7pt_{ratio_tag}"
        baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
        aux_dir = f"data/D-CGFS_Auxiliary_7pt_{ratio_tag}"
        pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")
        gen_dir = f"generated_data/7pt_{ratio_tag}_target_score_w015"
        checkpoint = f"checkpoints/7pt_{ratio_tag}_dcgfs_target_score_w015.pt"
        final_dir = f"final_evaluation_results/7pt_{ratio_tag}_dcgfs_target_score_w015"
        records.append(
            build_record(
                group="7pt_labeled_ratio_sweep",
                name=f"7pt_{ratio_tag}_dcgfs_target_score_w015",
                commands=[
                    [
                        PYTHON,
                        "main.py",
                        "--dataset",
                        "7pt",
                        "--device",
                        "cuda",
                        "--image_encoder",
                        "resnet34",
                        "--labeled_ratio",
                        ratio,
                        "--seed",
                        "42",
                        "--fixed_save_dir",
                        baseline_dir,
                    ],
                    [
                        PYTHON,
                        "find_weak_classes.py",
                        "--dataset",
                        "7pt",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--save-dir",
                        aux_dir,
                        "--seed",
                        "42",
                    ],
                    [
                        PYTHON,
                        "step1_generate_mapping.py",
                        "--dataset",
                        "7pt",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--save-dir",
                        aux_dir,
                    ],
                    build_pair_topk_synthesis_command(
                        output_dir=gen_dir,
                        dataset="7pt",
                        aux_dir=aux_dir,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", "42"],
                    [
                        PYTHON,
                        "check_synthetic_data.py",
                        "--dataset",
                        "7pt",
                        "--checkpoint",
                        baseline_checkpoint,
                        "--gen-data-dir",
                        gen_dir,
                        "--num-samples",
                        "5",
                    ],
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=gen_dir,
                        dataset="7pt",
                        pair_csv=pair_csv,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--labeled-ratio", ratio, "--seed", "42"],
                    build_seeded_final_eval_command(
                        checkpoint=checkpoint,
                        candidate_name=f"{METHOD_ACRONYM} 7pt {ratio_tag} target_score_w015",
                        save_dir=final_dir,
                        dataset="7pt",
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=42,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=final_dir,
            )
        )
    return records


def build_dataset_seed_sweep_records(dataset, group, seed_values):
    records = []
    dataset_tag = dataset.lower().replace("-", "_")
    for seed in seed_values:
        baseline_dir = f"checkpoints/{dataset_tag}_seed{seed}"
        baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
        aux_dir = f"data/D-CGFS_Auxiliary_{dataset_tag}_seed{seed}"
        pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")
        gen_dir = f"generated_data/{dataset_tag}_seed{seed}_target_score_w015"
        checkpoint = f"checkpoints/{dataset_tag}_seed{seed}_dcgfs_target_score_w015.pt"
        final_dir = f"final_evaluation_results/{dataset_tag}_seed{seed}_dcgfs_target_score_w015"
        records.append(
            build_record(
                group=group,
                name=f"{dataset_tag}_seed{seed}_dcgfs_target_score_w015",
                commands=[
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
                    build_pair_topk_synthesis_command(
                        output_dir=gen_dir,
                        dataset=dataset,
                        aux_dir=aux_dir,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    [
                        PYTHON,
                        "check_synthetic_data.py",
                        "--dataset",
                        dataset,
                        "--checkpoint",
                        baseline_checkpoint,
                        "--gen-data-dir",
                        gen_dir,
                        "--num-samples",
                        "5",
                    ],
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=gen_dir,
                        dataset=dataset,
                        pair_csv=pair_csv,
                    )
                    + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                    build_seeded_final_eval_command(
                        checkpoint=checkpoint,
                        candidate_name=f"{METHOD_ACRONYM} {dataset} seed{seed} target_score_w015",
                        save_dir=final_dir,
                        dataset=dataset,
                        pair_csv=pair_csv,
                        baseline_checkpoint=baseline_checkpoint,
                        seed=seed,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=final_dir,
            )
        )
    return records


def build_awa2_seed_sweep_records():
    return build_dataset_seed_sweep_records("AwA2", "awa2_seed_sweep", [0, 1, 2, 3, 4])


def build_pbc_seed_sweep_records():
    return build_dataset_seed_sweep_records("PBC", "pbc_seed_sweep", [0, 1, 2, 3, 4])


def build_cross_dataset_reweight_dcgfs_seed_sweep_records():
    """
    Run the paper-critical strong-baseline comparison on non-CUB datasets.

    This mirrors the CUB three-method seed sweep but keeps only the two methods
    needed for the deadline table:
    - Reweighting: strongest simple imbalance baseline.
    - D-CGFS main: official concept-guided feature synthesis method.
    """
    records = []
    for dataset in ["AwA2", "PBC", "7pt"]:
        dataset_tag = dataset.lower().replace("-", "_")
        for seed in [0, 1, 2, 3, 4]:
            baseline_dir = f"checkpoints/{dataset_tag}_seed{seed}"
            baseline_checkpoint = os.path.join(baseline_dir, "SemiSupervisedConceptEmbeddingModel.pt")
            aux_dir = f"data/D-CGFS_Auxiliary_{dataset_tag}_seed{seed}"
            pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")

            reweight_checkpoint = f"checkpoints/{dataset_tag}_seed{seed}_reweighting.pt"
            reweight_eval_dir = f"final_evaluation_results/{dataset_tag}_seed{seed}_reweighting"

            gen_dir = f"generated_data/{dataset_tag}_seed{seed}_target_score_w015"
            dcgfs_checkpoint = f"checkpoints/{dataset_tag}_seed{seed}_dcgfs_target_score_w015.pt"
            dcgfs_eval_dir = f"final_evaluation_results/{dataset_tag}_seed{seed}_dcgfs_target_score_w015"

            records.append(
                build_record(
                    group="cross_dataset_reweight_dcgfs_seed_sweep",
                    name=f"{dataset_tag}_seed{seed}_reweight_vs_dcgfs",
                    commands=[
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
                            reweight_checkpoint,
                            "--seed",
                            str(seed),
                        ],
                        build_seeded_final_eval_command(
                            checkpoint=reweight_checkpoint,
                            candidate_name=f"Reweighting {dataset} seed{seed}",
                            save_dir=reweight_eval_dir,
                            dataset=dataset,
                            pair_csv=pair_csv,
                            baseline_checkpoint=baseline_checkpoint,
                            seed=seed,
                        ),
                        build_pair_topk_synthesis_command(
                            output_dir=gen_dir,
                            dataset=dataset,
                            aux_dir=aux_dir,
                        )
                        + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                        build_dcgfs_train_command(
                            checkpoint=dcgfs_checkpoint,
                            gen_dir=gen_dir,
                            dataset=dataset,
                            pair_csv=pair_csv,
                        )
                        + ["--checkpoint", baseline_checkpoint, "--seed", str(seed)],
                        build_seeded_final_eval_command(
                            checkpoint=dcgfs_checkpoint,
                            candidate_name=f"{METHOD_ACRONYM} {dataset} seed{seed} main",
                            save_dir=dcgfs_eval_dir,
                            dataset=dataset,
                            pair_csv=pair_csv,
                            baseline_checkpoint=baseline_checkpoint,
                            seed=seed,
                        ),
                    ],
                    checkpoint=dcgfs_checkpoint,
                    eval_dir=dcgfs_eval_dir,
                )
            )

    records.append(
        build_record(
            group="cross_dataset_reweight_dcgfs_seed_sweep",
            name="cross_dataset_reweight_dcgfs_seed_summary",
            commands=[[PYTHON, "summarize_reweight_dcgfs_seed_sweeps.py"]],
            eval_dir="paper_tables/reweight_dcgfs_seed_summary.csv",
        )
    )
    return records


def build_strong_baseline_records():
    records = []
    for method in [
        "sscbm_finetune",
        "oversampling",
        "reweighting",
        "class_balanced_loss",
        "feature_mixup",
    ]:
        checkpoint = f"checkpoints/problem6_{method}.pt"
        eval_dir = f"final_evaluation_results/problem6_{method}"
        records.append(
            build_record(
                group="strong_baseline",
                name=method,
                commands=[
                    build_baseline_train_command(method, checkpoint),
                    build_final_eval_command(checkpoint, method, eval_dir),
                ],
                checkpoint=checkpoint,
                eval_dir=eval_dir,
            )
        )
    return records


def build_strong_combo_records():
    """
    Test whether D-CGFS can absorb strong imbalance-learning losses.

    The critical comparison is against `reweighting` / `class_balanced_loss` in
    `build_strong_baseline_records`. These variants reuse the official D-CGFS
    synthetic feature set and add task-loss reweighting during step3 training.
    """
    variants = [
        {
            "name": "dcgfs_class_balanced_loss",
            "checkpoint": "checkpoints/problem6_dcgfs_class_balanced_loss.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_class_balanced_loss",
            "extra_args": ["--enable-class-balanced-task-loss"],
            "candidate_name": f"{METHOD_ACRONYM} + class-balanced loss",
        },
        {
            "name": "dcgfs_target_class_w15",
            "checkpoint": "checkpoints/problem6_dcgfs_target_class_w15.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_target_class_w15",
            "extra_args": ["--enable-target-class-weighted-loss", "--target-class-loss-weight", "1.5"],
            "candidate_name": f"{METHOD_ACRONYM} + target-class weight 1.5",
        },
        {
            "name": "dcgfs_target_class_w20",
            "checkpoint": "checkpoints/problem6_dcgfs_target_class_w20.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_target_class_w20",
            "extra_args": ["--enable-target-class-weighted-loss", "--target-class-loss-weight", "2.0"],
            "candidate_name": f"{METHOD_ACRONYM} + target-class weight 2.0",
        },
        {
            "name": "dcgfs_target_class_w25",
            "checkpoint": "checkpoints/problem6_dcgfs_target_class_w25.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_target_class_w25",
            "extra_args": ["--enable-target-class-weighted-loss", "--target-class-loss-weight", "2.5"],
            "candidate_name": f"{METHOD_ACRONYM} + target-class weight 2.5",
        },
    ]
    records = []
    for variant in variants:
        records.append(
            build_record(
                group="strong_combo",
                name=variant["name"],
                commands=[
                    build_dcgfs_train_command(
                        checkpoint=variant["checkpoint"],
                        gen_dir=MAIN_GEN_DIR,
                        extra_args=variant["extra_args"],
                    ),
                    build_final_eval_command(
                        variant["checkpoint"],
                        variant["candidate_name"],
                        variant["eval_dir"],
                    ),
                ],
                checkpoint=variant["checkpoint"],
                eval_dir=variant["eval_dir"],
            )
        )
    return records


def build_target_base_tradeoff_records():
    """
    Sweep the target/base operating point of D-CGFS.

    These variants deliberately relax base preservation and/or increase synthetic
    supervision. The goal is not to replace the conservative main method, but to
    test whether D-CGFS can approach reweighting's target recovery while retaining
    better selected-base accuracy.
    """
    variants = []
    for base_weight in [0.0, 0.05, 0.10]:
        for syn_weight in [0.75, 1.0]:
            base_tag = f"bp{int(base_weight * 100):02d}"
            syn_tag = f"sw{int(syn_weight * 100):03d}"
            name = f"dcgfs_tradeoff_{base_tag}_{syn_tag}"
            extra_args = ["--synthetic-loss-weight", str(syn_weight)]
            variants.append(
                {
                    "name": name,
                    "checkpoint": f"checkpoints/problem6_{name}.pt",
                    "eval_dir": f"final_evaluation_results/problem6_{name}",
                    "base_weight": base_weight,
                    "extra_args": extra_args,
                    "candidate_name": (
                        f"{METHOD_ACRONYM} tradeoff base={base_weight:g} syn={syn_weight:g}"
                    ),
                }
            )

    records = []
    for variant in variants:
        records.append(
            build_record(
                group="target_base_tradeoff",
                name=variant["name"],
                commands=[
                    build_dcgfs_train_command(
                        checkpoint=variant["checkpoint"],
                        gen_dir=MAIN_GEN_DIR,
                        enable_base_preservation=variant["base_weight"] > 0,
                        base_preservation_weight=variant["base_weight"],
                        extra_args=variant["extra_args"],
                    ),
                    build_final_eval_command(
                        variant["checkpoint"],
                        variant["candidate_name"],
                        variant["eval_dir"],
                    ),
                ],
                checkpoint=variant["checkpoint"],
                eval_dir=variant["eval_dir"],
            )
        )
    return records


def build_target_push_v2_records():
    """
    Diagnose whether the weak target recovery comes from the synthetic task-concept path.

    These variants reuse the fixed official synthetic features and change only step3
    training. They remove teacher consistency to reduce conservative pressure, then
    compare direct target-discriminative concept injection with predicted synthetic
    discriminative concepts that are allowed to receive task-loss gradients.
    """
    variants = [
        {
            "name": "dcgfs_target_push_v2_target_disc_mix_no_teacher",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "target_disc_mix",
                "--synthetic-loss-weight",
                "1.0",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v2 target-disc",
        },
        {
            "name": "dcgfs_target_push_v2_pred_disc_mix_grad_no_teacher",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "predicted_disc_mix",
                "--allow-synthetic-task-concept-grad",
                "--synthetic-loss-weight",
                "1.0",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v2 pred-disc-grad",
        },
        {
            "name": "dcgfs_target_push_v2_target_disc_mix_cb_no_teacher",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "target_disc_mix",
                "--synthetic-loss-weight",
                "1.0",
                "--enable-class-balanced-task-loss",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v2 target-disc + CB",
        },
        {
            "name": "dcgfs_target_push_v2_pred_disc_mix_grad_cb_no_teacher",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "predicted_disc_mix",
                "--allow-synthetic-task-concept-grad",
                "--synthetic-loss-weight",
                "1.0",
                "--enable-class-balanced-task-loss",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v2 pred-disc-grad + CB",
        },
    ]

    records = []
    for variant in variants:
        checkpoint = f"checkpoints/problem6_{variant['name']}.pt"
        eval_dir = f"final_evaluation_results/problem6_{variant['name']}"
        records.append(
            build_record(
                group="target_push_v2",
                name=variant["name"],
                commands=[
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=MAIN_GEN_DIR,
                        enable_base_preservation=False,
                        extra_args=variant["extra_args"],
                    ),
                    build_final_eval_command(
                        checkpoint,
                        variant["candidate_name"],
                        eval_dir,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=eval_dir,
            )
        )
    return records


def build_target_push_v3_records():
    """
    Regenerate synthetic features with a more target-aware synthesis path.

    V2 showed that target-aware task concepts in step3 improve weak-target recovery.
    V3 tests the next bottleneck: whether step2 should also select synthesized
    features using aligned pooling and target-aware task-concept scoring.
    """
    variants = [
        {
            "name": "dcgfs_target_push_v3_aligned_target_disc_synth_cb",
            "gen_dir": "generated_data/problem6_target_push_v3_aligned_target_disc_synth",
            "synth_extra_args": [
                "--fusion-mode",
                "aligned_pool",
                "--synthesis-task-concept-source",
                "target_disc_mix",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v3 aligned target-disc synth + CB",
        },
        {
            "name": "dcgfs_target_push_v3_aligned_pred_disc_synth_cb",
            "gen_dir": "generated_data/problem6_target_push_v3_aligned_pred_disc_synth",
            "synth_extra_args": [
                "--fusion-mode",
                "aligned_pool",
                "--synthesis-task-concept-source",
                "predicted_disc_mix",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v3 aligned pred-disc synth + CB",
        },
    ]
    train_extra_args = [
        "--disable-teacher-consistency",
        "--synthetic-task-concept-source",
        "target_disc_mix",
        "--synthetic-loss-weight",
        "1.0",
        "--enable-class-balanced-task-loss",
    ]

    records = []
    for variant in variants:
        checkpoint = f"checkpoints/problem6_{variant['name']}.pt"
        eval_dir = f"final_evaluation_results/problem6_{variant['name']}"
        records.append(
            build_record(
                group="target_push_v3",
                name=variant["name"],
                commands=[
                    build_pair_topk_synthesis_command(
                        output_dir=variant["gen_dir"],
                        extra_args=variant["synth_extra_args"],
                    ),
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=variant["gen_dir"],
                        enable_base_preservation=False,
                        extra_args=train_extra_args,
                    ),
                    build_final_eval_command(
                        checkpoint,
                        variant["candidate_name"],
                        eval_dir,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=eval_dir,
            )
        )
    return records


def build_target_push_v4_records():
    """
    Sweep cheap step3-only training variants on the best v3 synthetic feature set.

    This reuses `problem6_target_push_v3_aligned_pred_disc_synth`, avoiding another
    expensive synthesis pass. The goal is to see whether stronger target-directed
    training can close the remaining target-accuracy gap to reweighting.
    """
    gen_dir = "generated_data/problem6_target_push_v3_aligned_pred_disc_synth"
    variants = [
        {
            "name": "dcgfs_target_push_v4_pred_disc_grad_cb",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "predicted_disc_mix",
                "--allow-synthetic-task-concept-grad",
                "--synthetic-loss-weight",
                "1.0",
                "--enable-class-balanced-task-loss",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v4 pred-disc-grad + CB",
        },
        {
            "name": "dcgfs_target_push_v4_target_disc_tw15",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "target_disc_mix",
                "--synthetic-loss-weight",
                "1.0",
                "--enable-target-class-weighted-loss",
                "--target-class-loss-weight",
                "1.5",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v4 target-disc + TW1.5",
        },
        {
            "name": "dcgfs_target_push_v4_target_disc_tw20",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "target_disc_mix",
                "--synthetic-loss-weight",
                "1.0",
                "--enable-target-class-weighted-loss",
                "--target-class-loss-weight",
                "2.0",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v4 target-disc + TW2.0",
        },
        {
            "name": "dcgfs_target_push_v4_pred_disc_grad_tw20",
            "extra_args": [
                "--disable-teacher-consistency",
                "--synthetic-task-concept-source",
                "predicted_disc_mix",
                "--allow-synthetic-task-concept-grad",
                "--synthetic-loss-weight",
                "1.0",
                "--enable-target-class-weighted-loss",
                "--target-class-loss-weight",
                "2.0",
            ],
            "candidate_name": f"{METHOD_ACRONYM} target-push v4 pred-disc-grad + TW2.0",
        },
    ]

    records = []
    for variant in variants:
        checkpoint = f"checkpoints/problem6_{variant['name']}.pt"
        eval_dir = f"final_evaluation_results/problem6_{variant['name']}"
        records.append(
            build_record(
                group="target_push_v4",
                name=variant["name"],
                commands=[
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=gen_dir,
                        enable_base_preservation=False,
                        extra_args=variant["extra_args"],
                    ),
                    build_final_eval_command(
                        checkpoint,
                        variant["candidate_name"],
                        eval_dir,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=eval_dir,
            )
        )
    return records


def build_target_push_v5_records():
    """
    Sweep step2 synthetic-selection strength with the best current training recipe.

    V4 showed step3-only changes are near saturation. V5 changes pair-topk and
    target score weight to select more target-like synthetic features, then trains
    with the best v4 recipe.
    """
    variants = []
    for pair_topk in [300, 500]:
        for target_weight in [0.20, 0.30]:
            topk_tag = f"topk{pair_topk}"
            tw_tag = f"tw{int(target_weight * 100):02d}"
            name = f"dcgfs_target_push_v5_{topk_tag}_{tw_tag}"
            variants.append(
                {
                    "name": name,
                    "gen_dir": f"generated_data/problem6_target_push_v5_{topk_tag}_{tw_tag}",
                    "pair_topk": pair_topk,
                    "target_weight": target_weight,
                    "candidate_name": (
                        f"{METHOD_ACRONYM} target-push v5 topk={pair_topk} target_w={target_weight:g}"
                    ),
                }
            )

    train_extra_args = [
        "--disable-teacher-consistency",
        "--synthetic-task-concept-source",
        "predicted_disc_mix",
        "--allow-synthetic-task-concept-grad",
        "--synthetic-loss-weight",
        "1.0",
        "--enable-target-class-weighted-loss",
        "--target-class-loss-weight",
        "2.0",
    ]
    synth_extra_args = [
        "--fusion-mode",
        "aligned_pool",
        "--synthesis-task-concept-source",
        "predicted_disc_mix",
    ]

    records = []
    for variant in variants:
        checkpoint = f"checkpoints/problem6_{variant['name']}.pt"
        eval_dir = f"final_evaluation_results/problem6_{variant['name']}"
        records.append(
            build_record(
                group="target_push_v5",
                name=variant["name"],
                commands=[
                    build_pair_topk_synthesis_command(
                        output_dir=variant["gen_dir"],
                        pair_topk=variant["pair_topk"],
                        target_weight=variant["target_weight"],
                        base_weight=PAIR_SCORE_BASE_WEIGHT,
                        extra_args=synth_extra_args,
                    ),
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=variant["gen_dir"],
                        enable_base_preservation=False,
                        extra_args=train_extra_args,
                    ),
                    build_final_eval_command(
                        checkpoint,
                        variant["candidate_name"],
                        eval_dir,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=eval_dir,
            )
        )
    return records


def build_target_push_v6_records():
    """
    Add hard-negative suppression for selected target fine-grained confusions.

    V5 showed target-to-base confusion is already low; the remaining gap is mainly
    California_Gull being spread across similar gull classes. V6 reads the target
    prediction breakdown and adds a synthetic target-vs-hard-negative margin loss.
    """
    gen_dir = "generated_data/problem6_target_push_v5_topk500_tw30"
    breakdown_csv = (
        "final_evaluation_results/"
        "problem6_dcgfs_target_push_v5_topk500_tw30/"
        "target_prediction_breakdown.csv"
    )
    base_train_args = [
        "--disable-teacher-consistency",
        "--synthetic-task-concept-source",
        "predicted_disc_mix",
        "--allow-synthetic-task-concept-grad",
        "--synthetic-loss-weight",
        "1.0",
        "--enable-target-class-weighted-loss",
        "--target-class-loss-weight",
        "2.0",
        "--enable-synthetic-hard-negative-loss",
        "--hard-negative-breakdown-csv",
        breakdown_csv,
        "--hard-negative-margin",
        "0.5",
        "--hard-negative-loss-weight",
        "0.5",
    ]
    variants = [
        {
            "name": "dcgfs_target_push_v6_hn_top3_m05",
            "top_k": 3,
            "candidate_name": f"{METHOD_ACRONYM} target-push v6 hard-neg top3 m0.5",
        },
        {
            "name": "dcgfs_target_push_v6_hn_top5_m05",
            "top_k": 5,
            "candidate_name": f"{METHOD_ACRONYM} target-push v6 hard-neg top5 m0.5",
        },
    ]

    records = []
    for variant in variants:
        checkpoint = f"checkpoints/problem6_{variant['name']}.pt"
        eval_dir = f"final_evaluation_results/problem6_{variant['name']}"
        records.append(
            build_record(
                group="target_push_v6",
                name=variant["name"],
                commands=[
                    build_dcgfs_train_command(
                        checkpoint=checkpoint,
                        gen_dir=gen_dir,
                        enable_base_preservation=False,
                        extra_args=base_train_args + [
                            "--hard-negative-top-k",
                            str(variant["top_k"]),
                        ],
                    ),
                    build_final_eval_command(
                        checkpoint,
                        variant["candidate_name"],
                        eval_dir,
                    ),
                ],
                checkpoint=checkpoint,
                eval_dir=eval_dir,
            )
        )
    return records


def build_target_push_v7_records():
    """
    Regenerate D-CGFS with target-vs-multiple-hard-negative concept masks.

    This is the algorithmic follow-up to v6: instead of only penalizing hard-negative
    logits, v7 rebuilds pair definitions so each weak target is contrasted against
    its top confused classes from the prediction breakdown.
    """
    aux_dir = "data/D-CGFS_Auxiliary_v7_multihard_top3"
    pair_csv = os.path.join(aux_dir, "target_base_pairs.csv")
    gen_dir = "generated_data/problem6_target_push_v7_multihard_top3"
    checkpoint = "checkpoints/problem6_dcgfs_target_push_v7_multihard_top3.pt"
    eval_dir = "final_evaluation_results/problem6_dcgfs_target_push_v7_multihard_top3"
    breakdown_csv = (
        "final_evaluation_results/"
        "problem6_dcgfs_target_push_v5_topk500_tw30/"
        "target_prediction_breakdown.csv"
    )
    train_extra_args = [
        "--disable-teacher-consistency",
        "--synthetic-task-concept-source",
        "predicted_disc_mix",
        "--allow-synthetic-task-concept-grad",
        "--synthetic-loss-weight",
        "1.0",
        "--enable-target-class-weighted-loss",
        "--target-class-loss-weight",
        "2.0",
    ]

    return [
        build_record(
            group="target_push_v7",
            name="dcgfs_target_push_v7_multihard_top3",
            commands=[
                [
                    PYTHON,
                    "build_multihard_pairs.py",
                    "--breakdown-csv",
                    breakdown_csv,
                    "--output-csv",
                    pair_csv,
                    "--hard-negative-top-k",
                    "3",
                    "--disc-top-k",
                    "10",
                ],
                [
                    PYTHON,
                    "step1_generate_mapping.py",
                    "--save-dir",
                    aux_dir,
                    "--pair-csv",
                    pair_csv,
                ],
                build_pair_topk_synthesis_command(
                    output_dir=gen_dir,
                    pair_topk=500,
                    target_weight=0.30,
                    base_weight=PAIR_SCORE_BASE_WEIGHT,
                    aux_dir=aux_dir,
                    extra_args=[
                        "--fusion-mode",
                        "aligned_pool",
                        "--synthesis-task-concept-source",
                        "predicted_disc_mix",
                    ],
                ),
                build_dcgfs_train_command(
                    checkpoint=checkpoint,
                    gen_dir=gen_dir,
                    enable_base_preservation=False,
                    extra_args=train_extra_args,
                ),
                build_final_eval_command(
                    checkpoint,
                    f"{METHOD_ACRONYM} target-push v7 multi-hard top3",
                    eval_dir,
                ),
            ],
            checkpoint=checkpoint,
            eval_dir=eval_dir,
        )
    ]


def build_ablation_records():
    """Keep only ablations needed to support the paper method claim."""
    variants = [
        {
            "name": "dcgfs_no_conf_filter",
            "gen_dir": "generated_data/problem6_no_conf_filter",
            "checkpoint": "checkpoints/best_sscbm_dcgfs_no_conf_filter.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_no_conf_filter",
            "synth_cmd": [
                PYTHON,
                "step2_synthesize_data.py",
                "--ablation-mode",
                "no_conf_filter",
                "--output-dir",
                "generated_data/problem6_no_conf_filter",
            ],
            "train_base_preservation": False,
        },
        {
            "name": "dcgfs_pair_topk_no_bp",
            "gen_dir": "generated_data/problem6_pair_topk",
            "checkpoint": "checkpoints/best_sscbm_dcgfs_pair_topk.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_pair_topk",
            "synth_cmd": build_pair_topk_synthesis_command(
                output_dir="generated_data/problem6_pair_topk",
                target_weight=0.05,
                base_weight=0.05,
            ),
            "train_base_preservation": False,
        },
        {
            "name": "dcgfs_previous_main_w005_bp",
            "gen_dir": "generated_data/problem6_pair_topk_base_w005",
            "checkpoint": "checkpoints/best_sscbm_dcgfs_pair_topk_base_w005.pt",
            "eval_dir": "final_evaluation_results/problem6_dcgfs_pair_topk_base_w005",
            "synth_cmd": build_pair_topk_synthesis_command(
                output_dir="generated_data/problem6_pair_topk_base_w005",
                target_weight=0.05,
                base_weight=0.05,
            ),
            "train_base_preservation": True,
        },
    ]

    records = []
    for variant in variants:
        records.append(
            build_record(
                group="ablation",
                name=variant["name"],
                commands=[
                    [PYTHON, "step1_generate_mapping.py"],
                    variant["synth_cmd"],
                    [PYTHON, "check_synthetic_data.py", "--gen-data-dir", variant["gen_dir"], "--num-samples", "5"],
                    build_dcgfs_train_command(
                        checkpoint=variant["checkpoint"],
                        gen_dir=variant["gen_dir"],
                        enable_base_preservation=variant["train_base_preservation"],
                    ),
                    build_final_eval_command(variant["checkpoint"], variant["name"], variant["eval_dir"]),
                ],
                checkpoint=variant["checkpoint"],
                eval_dir=variant["eval_dir"],
            )
        )
    return records


def build_report_records():
    return [
        build_record(
            group="report",
            name="paper_results_summary",
            commands=[
                [
                    PYTHON,
                    "summarize_problem6_results.py",
                    "--output-dir",
                    "paper_tables",
                ]
            ],
            eval_dir="paper_tables",
        ),
        build_record(
            group="report",
            name="cub_global_analysis",
            commands=[
                [
                    PYTHON,
                    "analyze_cub_global_results.py",
                    "--output-dir",
                    "paper_tables",
                ]
            ],
            eval_dir="paper_tables",
        )
    ]


def build_seed_report_records():
    return [
        build_record(
            group="seed_report",
            name="collect_cub_seed_sweep",
            commands=[
                [
                    PYTHON,
                    "collect_seed_sweep_results.py",
                    "--dataset",
                    "CUB",
                    "--result",
                    "42:final_evaluation_results/problem6_dcgfs_target_score_w015",
                    "--result",
                    "0:final_evaluation_results/problem6_seed0_dcgfs_target_score_w015",
                    "--result",
                    "1:final_evaluation_results/problem6_seed1_dcgfs_target_score_w015",
                    "--result",
                    "3:final_evaluation_results/problem6_seed3_dcgfs_target_score_w015",
                    "--result",
                    "4:final_evaluation_results/problem6_seed4_dcgfs_target_score_w015",
                    "--detail-output",
                    "paper_tables/cub_seed_sweep_detail.csv",
                    "--summary-output",
                    "paper_tables/cub_seed_sweep_summary.csv",
                    "--ci-output",
                    "paper_tables/cub_seed_sweep_ci.csv",
                ]
            ],
            eval_dir="paper_tables/cub_seed_sweep_summary.csv",
        ),
        build_record(
            group="seed_report",
            name="collect_awa2_seed_sweep",
            commands=[
                [
                    PYTHON,
                    "collect_seed_sweep_results.py",
                    "--dataset",
                    "AwA2",
                    "--result",
                    "0:final_evaluation_results/awa2_seed0_dcgfs_target_score_w015",
                    "--result",
                    "1:final_evaluation_results/awa2_seed1_dcgfs_target_score_w015",
                    "--result",
                    "2:final_evaluation_results/awa2_seed2_dcgfs_target_score_w015",
                    "--result",
                    "3:final_evaluation_results/awa2_seed3_dcgfs_target_score_w015",
                    "--result",
                    "4:final_evaluation_results/awa2_seed4_dcgfs_target_score_w015",
                    "--detail-output",
                    "paper_tables/awa2_seed_sweep_detail.csv",
                    "--summary-output",
                    "paper_tables/awa2_seed_sweep_summary.csv",
                    "--ci-output",
                    "paper_tables/awa2_seed_sweep_ci.csv",
                ]
            ],
            eval_dir="paper_tables/awa2_seed_sweep_summary.csv",
        ),
        build_record(
            group="seed_report",
            name="collect_pbc_seed_sweep",
            commands=[
                [
                    PYTHON,
                    "collect_seed_sweep_results.py",
                    "--dataset",
                    "PBC",
                    "--result",
                    "0:final_evaluation_results/pbc_seed0_dcgfs_target_score_w015",
                    "--result",
                    "1:final_evaluation_results/pbc_seed1_dcgfs_target_score_w015",
                    "--result",
                    "2:final_evaluation_results/pbc_seed2_dcgfs_target_score_w015",
                    "--result",
                    "3:final_evaluation_results/pbc_seed3_dcgfs_target_score_w015",
                    "--result",
                    "4:final_evaluation_results/pbc_seed4_dcgfs_target_score_w015",
                    "--detail-output",
                    "paper_tables/pbc_seed_sweep_detail.csv",
                    "--summary-output",
                    "paper_tables/pbc_seed_sweep_summary.csv",
                    "--ci-output",
                    "paper_tables/pbc_seed_sweep_ci.csv",
                ]
            ],
            eval_dir="paper_tables/pbc_seed_sweep_summary.csv",
        ),
        build_record(
            group="seed_report",
            name="collect_7pt_seed_sweep",
            commands=[
                [
                    PYTHON,
                    "collect_seed_sweep_results.py",
                    "--dataset",
                    "7pt",
                    "--result",
                    "0:final_evaluation_results/7pt_seed0_dcgfs_target_score_w015",
                    "--result",
                    "1:final_evaluation_results/7pt_seed1_dcgfs_target_score_w015",
                    "--result",
                    "2:final_evaluation_results/7pt_seed2_dcgfs_target_score_w015",
                    "--result",
                    "3:final_evaluation_results/7pt_seed3_dcgfs_target_score_w015",
                    "--result",
                    "4:final_evaluation_results/7pt_seed4_dcgfs_target_score_w015",
                    "--detail-output",
                    "paper_tables/7pt_seed_sweep_detail.csv",
                    "--summary-output",
                    "paper_tables/7pt_seed_sweep_summary.csv",
                    "--ci-output",
                    "paper_tables/7pt_seed_sweep_ci.csv",
                ]
            ],
            eval_dir="paper_tables/7pt_seed_sweep_summary.csv",
        ),
        build_record(
            group="seed_report",
            name="merge_seed_statistics",
            commands=[
                [
                    PYTHON,
                    "summarize_seed_statistics.py",
                    "--output",
                    "paper_tables/seed_statistics_with_ci.csv",
                    "--inputs",
                    "CUB:paper_tables/cub_seed_sweep_detail.csv",
                    "AwA2:paper_tables/awa2_seed_sweep_detail.csv",
                    "PBC:paper_tables/pbc_seed_sweep_detail.csv",
                    "7pt:paper_tables/7pt_seed_sweep_detail.csv",
                ]
            ],
            eval_dir="paper_tables/seed_statistics_with_ci.csv",
        ),
    ]


def build_second_dataset_check_records():
    records = []
    for dataset in ["AwA2", "PBC", "7pt"]:
        records.append(
            build_record(
                group="second_dataset_check",
                name=f"{dataset}_readiness",
                commands=[
                    [
                        PYTHON,
                        "check_second_dataset_readiness.py",
                        "--dataset",
                        dataset,
                    ]
                ],
                eval_dir="paper_tables/second_dataset_plan.md",
            )
        )
    return records


def build_experiments():
    records = []
    records.extend(build_main_records())
    records.extend(build_awa2_main_records())
    records.extend(build_pbc_main_records())
    records.extend(build_7pt_main_records())
    records.extend(build_7pt_seed_sweep_records())
    records.extend(build_cub_seed_sweep_extra_records())
    records.extend(build_cub_three_method_seed_sweep_records())
    records.extend(build_7pt_labeled_ratio_sweep_records())
    records.extend(build_awa2_seed_sweep_records())
    records.extend(build_pbc_seed_sweep_records())
    records.extend(build_cross_dataset_reweight_dcgfs_seed_sweep_records())
    records.extend(build_strong_baseline_records())
    records.extend(build_strong_combo_records())
    records.extend(build_target_base_tradeoff_records())
    records.extend(build_target_push_v2_records())
    records.extend(build_target_push_v3_records())
    records.extend(build_target_push_v4_records())
    records.extend(build_target_push_v5_records())
    records.extend(build_target_push_v6_records())
    records.extend(build_target_push_v7_records())
    records.extend(build_ablation_records())
    records.extend(build_report_records())
    records.extend(build_seed_report_records())
    records.extend(build_second_dataset_check_records())
    return records


def command_to_text(command):
    return " ".join(str(item) for item in command)


def save_protocol(records):
    os.makedirs(SAVE_DIR, exist_ok=True)
    rows = []
    for record in records:
        for step_idx, command in enumerate(record["commands"], start=1):
            rows.append(
                {
                    "group": record["group"],
                    "name": record["name"],
                    "step": step_idx,
                    "command": command_to_text(command),
                    "checkpoint": record.get("checkpoint", ""),
                    "eval_dir": record.get("eval_dir", ""),
                    "explain_dir": record.get("explain_dir", ""),
                }
            )
    out_path = os.path.join(SAVE_DIR, "problem6_commands.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate or run the cleaned D-CGFS Problem 6 protocol.")
    parser.add_argument("--run", action="store_true", help="Execute commands. Default only writes the protocol CSV.")
    parser.add_argument(
        "--only-group",
        default=None,
        help=(
            "Run only one group: main, awa2_main, pbc_main, 7pt_main, 7pt_seed_sweep, "
            "cub_seed_sweep_extra, cub_three_method_seed_sweep, 7pt_labeled_ratio_sweep, awa2_seed_sweep, "
            "pbc_seed_sweep, cross_dataset_reweight_dcgfs_seed_sweep, strong_baseline, strong_combo, target_base_tradeoff, "
            "target_push_v2, target_push_v3, target_push_v4, target_push_v5, "
            "target_push_v6, target_push_v7, ablation, report, seed_report, or second_dataset_check."
        ),
    )
    args = parser.parse_args()

    records = build_experiments()
    if args.only_group:
        records = [record for record in records if record["group"] == args.only_group]
        if not records:
            raise SystemExit(f"未知实验组: {args.only_group}")

    protocol_path = save_protocol(records)
    print(f"实验协议已保存到: {protocol_path}")

    for record in records:
        print(f"\n[{record['group']}] {record['name']}")
        for command in record["commands"]:
            print(command_to_text(command))
            if args.run:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

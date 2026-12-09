"""Owner-run entry point: fixed FM and FI, followed by one final unified VAL evaluation."""
import sys
sys.dont_write_bytecode = True

import argparse
import json
from pathlib import Path
import time
import traceback
import zipfile

from .common import (
    ROOT, PACKAGE, require, load_protocol, source_hashes, snapshot_sources,
    configure_output, AccessGuard, json_new, sha)


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


def matched_budget(output, config, source, sources, plan_hash, budgets, receipts):
    equal = ("initial_state_sha256", "scope_sha256", "plan_sha256", "epochs", "steps_per_epoch",
             "optimizer_steps", "physical_image_exposures", "augmented_view_exposures",
             "concept_element_exposures", "legal_L_image_exposures")
    require(len(budgets) == 2 and all(b["status"] == "COMPLETE" for b in budgets),
            "Both fixed epoch20 arms must finish before opening VAL")
    require(all(budgets[0][key] == budgets[1][key] for key in equal) and len(receipts) == 1500,
            "Paired training budgets differ")
    require(sha(output / "supervision_plan.npz") == plan_hash and source_hashes() == sources,
            "Frozen inputs or code changed during training")
    value = dict(
        status="PASS_BOTH_EPOCH20_COMPLETE", protocol=config["protocol"], seed=0,
        initialization_checkpoint_sha256=source["checkpoint_sha256"],
        supervision_plan_sha256=plan_hash, source_sha256=sources,
        train_manifest_sha256=sha(output / "train_manifest.csv"),
        supervision_audit_sha256=sha(output / "supervision_audit.json"),
        checkpoints={arm: sha(output / arm / "model_epoch20.pt") for arm in config["arms"]},
        budgets=budgets, paired_batch_receipts=1500,
        same_actual_image_pixels_and_augmentation_seeds=True, same_CPU_and_used_CUDA_RNG_stream=True,
        same_permission_mask_effective_elements_and_steps=True, target_definition_only_difference=True,
        VAL_opened=False, TEST_opened=False)
    json_new(output / "paired_training_audit.json", value)
    return value


def execute(config, source, output, requested_device):
    guard = AccessGuard(config, source, output)
    require((ROOT / config["historical_F0"]["checkpoint"]).is_file(),
            "Real historical F0 reference is missing; no substitution or automatic retraining")
    sources = source_hashes()
    snapshot_sources(output, sources)
    json_new(output / "resolved_protocol.json", config)
    from .annotations import concept_mapping, prepare_supervision
    from .training import train_arm, configure_numeric
    import torch
    import torchvision

    require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
    device = torch.device(requested_device)
    require(device.type == "cuda", "This fixed training command requires CUDA")
    index = device.index if device.index is not None else 0
    require(0 <= index < torch.cuda.device_count(), "Invalid CUDA device")
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    configure_numeric(0)
    mapping = concept_mapping()
    started = time.perf_counter()
    rows, labels, permission, names, plan, supervision = prepare_supervision(config, source, guard, output, mapping)
    print(f"TRAIN-L certified={int(permission.sum())}; effective concept elements/epoch={int(plan['mask'].sum())}; "
          "75 steps/epoch, 1500 total per arm; no VAL opened", flush=True)
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import verify_state
    teacher, original = restore_clean(config, source, 0, device)
    budgets = []
    reference_receipts = None
    for arm in config["arms"]:
        budget, actual_receipts = train_arm(arm, config, source, teacher, original, rows, labels, permission,
                                            plan, output, device, expected_receipts=reference_receipts)
        budgets.append(budget)
        if reference_receipts is None:
            reference_receipts = actual_receipts
        else:
            require(actual_receipts == reference_receipts, "Final full paired batch/RNG receipts differ")
    verify_state(teacher, original)
    matched_budget(output, config, source, sources, sha(output / "supervision_plan.npz"), budgets, reference_receipts)
    guard.clean()
    guard.phase = "EVALUATION_ONLY"
    from .export import evaluate_final
    decision = evaluate_final(config, source, output, output / "evaluation", guard, device,
                              teacher=teacher, original=original, train_rows=rows, names=names, mapping=mapping)
    require(source_hashes() == sources, "Source changed during final evaluation")
    require(sha(ROOT / config["train"]) == config["train_sha256"]
            and sha(ROOT / config["val"]) == config["val_sha256"]
            and sha(ROOT / source["checkpoint"]) == source["checkpoint_sha256"], "Original source input changed")
    verify_state(teacher, original)
    guard.clean()
    json_new(output / "protocol_audit.json", dict(
        status="COMPLETE", protocol=config["protocol"], seed=0,
        environment=dict(python=sys.version, torch=str(torch.__version__), torchvision=torchvision.__version__,
            CUDA=torch.version.cuda, device=str(device), GPU=torch.cuda.get_device_name(device),
            CPU_threads=torch.get_num_threads(), cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
            AMP=False, gradient_clipping=False),
        source_sha256=sources, supervision_plan_sha256=sha(output / "supervision_plan.npz"),
        native_checkpoints_started_from_C0_only=True, teacher_and_BN_bitwise_unchanged=True,
        shared_metadata_policy="Filter image ID before interpreting labels; TRAIN-L only until both checkpoints complete",
        annotation_access_receipts=guard.annotation_receipts, access_violations=guard.events,
        TRAIN_U_concept_GT_extracted=0, TEST_opened=False, VAL_used_for_training=False,
        no_pair_or_D_files_used=True, no_synthesis_or_sample_reweighting=True,
        elapsed_seconds=time.perf_counter() - started, decision=decision,
        no_auto_retry_or_hyperparameter_search=True))
    print("PILOT_COMPLETE", decision["verdict"], flush=True)


def make_return_bundle(output):
    target = output / "REPORT_BUNDLE.zip"
    included = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path != target and ".cache" not in path.relative_to(output).parts \
                and path.name not in {"model_epoch20.pt", "artifact_sha256.json"}:
            included.append(path)
    json_new(output / "artifact_sha256.json", {p.relative_to(output).as_posix(): sha(p) for p in included})
    included.append(output / "artifact_sha256.json")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in included:
            archive.write(path, path.relative_to(output).as_posix())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-tag", help="New output-directory suffix only; no resume or protocol change")
    args = parser.parse_args()
    if args.run_tag:
        require(len(args.run_tag) <= 64 and all(c.isascii() and (c.isalnum() or c in "_-") for c in args.run_tag),
                "run-tag must be simple ASCII")
    config, source = load_protocol()
    folder = "seed0" + ("_" + args.run_tag if args.run_tag else "")
    output = configure_output(PACKAGE / "runs" / folder)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    failed = False
    with (output / "execution.log").open("x", encoding="utf-8", buffering=1) as log:
        sys.stdout, sys.stderr = Tee(old_stdout, log), Tee(old_stderr, log)
        try:
            print("OWNER_EXECUTION_ONLY", output, flush=True)
            execute(config, source, output, args.device)
        except BaseException as error:
            failed = True
            traceback.print_exc()
            json_new(output / "failure.json", dict(status="STOPPED", error=repr(error),
                     traceback=traceback.format_exc(), no_auto_resume_or_retry=True))
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = old_stdout, old_stderr
    bundle = make_return_bundle(output)
    print("RETURN_FILE", bundle, flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

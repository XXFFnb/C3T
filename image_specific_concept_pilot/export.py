"""Final evaluation/report export only; never trains or selects an epoch."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np
import torch

from .common import (ROOT, PACKAGE, DATA, require, sha, read_json, json_new, csv_new, npz_new,
                     load_protocol, source_hashes, AccessGuard, number_or_none)
from .annotations import image_labels, concept_mapping
from concept_consistent_reweight.audit import verify_state
from concept_consistent_reweight.native import restore_clean
from concept_consistent_reweight.data import load_val_for_evaluation
from concept_consistent_reweight.evaluation import task_metrics, infer, verify_c0_replay


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def concept_scores(p, truth, valid, scope):
    require(p.shape == truth.shape == valid.shape and np.isfinite(p).all(), "Concept evaluation shape/value mismatch")
    require(np.isfinite(truth[valid]).all() and np.isin(truth[valid], [0, 1]).all(), "Invalid reporting concept labels")
    positive, actual = p >= .5, truth == 1
    tp, tn = (positive & actual & valid).sum(0), (~positive & ~actual & valid).sum(0)
    fp, fn = (positive & ~actual & valid).sum(0), (~positive & actual & valid).sum(0)
    support = valid.sum(0)
    f1 = np.divide(2. * tp, 2 * tp + fp + fn, out=np.zeros(112), where=2 * tp + fp + fn > 0)
    perconcept = [dict(scope=scope, model_slot=j, valid_elements=int(support[j]), TP=int(tp[j]), TN=int(tn[j]),
        FP=int(fp[j]), FN=int(fn[j]), accuracy=ratio(int(tp[j] + tn[j]), int(support[j])),
        F1=float(f1[j]) if support[j] else None) for j in range(112)]
    summary = dict(scope=scope, accuracy=ratio(int((tp + tn).sum()), int(support.sum())),
        macro_F1=float(f1[support > 0].mean()) if (support > 0).any() else None,
        positive_recall=ratio(int(tp.sum()), int((tp + fn).sum())),
        negative_recall=ratio(int(tn.sum()), int((tn + fp).sum())),
        valid_elements=int(support.sum()), supported_slots=int((support > 0).sum()),
        images_with_valid_labels=int(valid.any(1).sum()), images_without_valid_labels=int((~valid.any(1)).sum()))
    return summary, perconcept


def mcnemar(corrected, added):
    total = corrected + added
    if not total:
        return 1.
    tail = sum(math.comb(total, i) for i in range(min(corrected, added) + 1))
    return min(1., 2 * tail / (1 << total))


def training_gate(run_dir, config):
    marker = read_json(run_dir / "paired_training_audit.json")
    require(marker["status"] == "PASS_BOTH_EPOCH20_COMPLETE" and marker["protocol"] == config["protocol"]
            and marker["seed"] == 0 and marker["paired_batch_receipts"] == 1500,
            "No completed matched FM/FI training proof; VAL cannot be opened")
    require(sha(run_dir / "supervision_plan.npz") == marker["supervision_plan_sha256"], "Frozen supervision plan changed")
    require(sha(run_dir / "train_manifest.csv") == marker["train_manifest_sha256"], "TRAIN identity manifest changed")
    require(sha(run_dir / "supervision_audit.json") == marker["supervision_audit_sha256"], "TRAIN supervision audit changed")
    for arm in ("FM", "FI"):
        require(sha(run_dir / arm / "model_epoch20.pt") == marker["checkpoints"][arm], "Final checkpoint bytes changed")
        audit = read_json(run_dir / arm / "training_audit.json")
        require(audit["status"] == "COMPLETE" and audit["optimizer_steps"] == 1500 and audit["epochs"] == 20
                and audit["plan_sha256"] == marker["supervision_plan_sha256"]
                and audit["frozen_parameters_and_BN_bitwise_unchanged"]
                and audit["teacher_all_tensors_bitwise_unchanged"], "Incomplete training audit")
    # Reporting code can be repaired without redoing training; all training/annotation code remains frozen.
    current = source_hashes()
    for name, expected in marker["source_sha256"].items():
        if name not in {"image_specific_concept_pilot/export.py", "image_specific_concept_pilot/README.md"}:
            require(current.get(name) == expected, "Training source/config changed since optimization: " + name)
    return marker


def train_manifest(run_dir, guard):
    rows = []
    with (run_dir / "train_manifest.csv").open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            rows.append(dict(global_index=int(raw["global_index"]), image_id=raw["image_id"],
                label=int(raw["label"]), physical_key=raw["physical_key"], class_name=raw["class_name"],
                path=raw["path"], concept_L=raw["concept_L"] == "True", image_sha256=raw["image_sha256"]))
    require(len(rows) == 4796 and sum(row["concept_L"] for row in rows) == 600, "Invalid bound TRAIN manifest")
    guard.images = {Path(row["path"]).resolve() for row in rows}
    names = {c: next(row["class_name"] for row in rows if row["label"] == c) for c in range(200)}
    return rows, names


def load_final_model(name, config, source, run_dir, marker, original, device):
    model, initial = restore_clean(config, source, 0, device)
    del initial
    ref = config["historical_F0"]
    path = ROOT / ref["checkpoint"] if name == "F0" else run_dir / name / "model_epoch20.pt"
    expected = ref["checkpoint_sha256"] if name == "F0" else marker["checkpoints"][name]
    require(sha(path) == expected, f"{name} checkpoint identity mismatch")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(packed["arm"] == name and packed["seed"] == 0 and packed["epoch"] == 20
            and packed["global_step"] == 1500 and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"],
            f"{name} checkpoint metadata mismatch")
    require(packed["protocol"] == (ref["protocol"] if name == "F0" else config["protocol"]), "Wrong checkpoint protocol")
    if name != "F0":
        require(packed["supervision_plan_sha256"] == marker["supervision_plan_sha256"], "Wrong concept supervision binding")
    model.load_state_dict(packed["state_dict"], strict=True)
    verify_state(model, packed["state_dict"])
    verify_state(model, original, frozen_only=True)
    model.eval().requires_grad_(False)
    return model, packed, dict(path=str(path.relative_to(ROOT)), sha256=expected, strict=True,
                              missing_keys=[], unexpected_keys=[], historical_F0_evaluation_only=name == "F0")


def F0_cache_audit(outputs, rows, config):
    ref = config["historical_F0"]
    path = ROOT / ref["predictions"]
    if not path.is_file():
        return dict(status="REFERENCE_CACHE_ABSENT", actual_checkpoint_re_evaluated=True)
    require(sha(path) == ref["predictions_sha256"], "Historical F0 prediction-cache identity changed")
    with np.load(path, allow_pickle=False) as cached:
        ids = [str(v) for v in cached["image_ids"]]
        require(len(ids) == len(set(ids)) == len(rows), "Invalid historical F0 prediction IDs")
        index = {value: i for i, value in enumerate(ids)}
        require(set(index) == {row["image_id"] for row in rows}, "Historical F0 VAL identities differ")
        order = [index[row["image_id"]] for row in rows]
        labels = np.asarray([row["label"] for row in rows])
        require(np.array_equal(labels, cached["labels"][order]), "Historical F0 label alignment differs")
        old = cached["logits"][order]
        same = outputs["logits"].argmax(1) == old.argmax(1)
        return dict(status="RECORDED_NO_METRIC_SUBSTITUTION", top1_agreement_images=int(same.sum()),
            total_images=len(rows), max_abs_logit_error=float(np.abs(outputs["logits"] - old).max()),
            historical_cache_sha256=ref["predictions_sha256"],
            policy="Report current unified F0 checkpoint evaluation; never tune rules to recover rounded historical figures")



def evaluate_final(config, source, run_dir, report_dir, guard, device, teacher=None, original=None,
                   train_rows=None, names=None, mapping=None):
    require(guard.phase == "EVALUATION_ONLY", "VAL must stay closed until all training completes")
    marker = training_gate(run_dir, config)
    report_dir.mkdir(parents=True, exist_ok=False)
    if train_rows is None:
        train_rows, names = train_manifest(run_dir, guard)
    if mapping is None:
        mapping = concept_mapping()
    if teacher is None:
        teacher, original = restore_clean(config, source, 0, device)
    rows, class_truth, limitation = load_val_for_evaluation(config, source, train_rows, names, guard)
    labels = np.asarray([r["label"] for r in rows], np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    guard.val_ids = {int(row["image_id"]) for row in rows}
    image_truth, image_valid, annotation_audit = image_labels(rows, mapping, "VAL_REPORTING", guard)
    predictions, inference_audit, checkpoint_audit = {}, {}, {}
    predictions["C0"], inference_audit["C0"] = infer(teacher, rows, config, device)
    verify_state(teacher, original)
    c0_replay = verify_c0_replay(predictions["C0"], rows, config, source, report_dir)
    for arm in ("F0", "FM", "FI"):
        model, packed, checkpoint_audit[arm] = load_final_model(
            arm, config, source, run_dir, marker, original, device)
        predictions[arm], inference_audit[arm] = infer(model, rows, config, device)
        verify_state(model, packed["state_dict"])
        del model, packed
        torch.cuda.empty_cache()
    reference_audit = F0_cache_audit(predictions["F0"], rows, config)
    scores, class_rows, concepts, metric_rows, image_rows = {}, [], [], [], []
    class_details, concept_details = {}, {}
    all_valid = np.ones_like(image_valid)
    for arm, output in predictions.items():
        task, per_class, matrix = task_metrics(labels, output["logits"])
        scores[arm] = task
        class_details[arm] = per_class
        class_score, class_concepts = concept_scores(output["p"], class_truth, all_valid, "ClassLevel")
        image_score, image_concepts = concept_scores(output["p"], image_truth, image_valid, "ImageHighConfidence")
        concept_details[arm] = dict(ClassLevel=class_score, ImageHighConfidence=image_score)
        for item in class_concepts + image_concepts:
            concepts.append(dict(model=arm, **mapping[item["model_slot"]], **{k: v for k, v in item.items() if k != "model_slot"}))
        metrics = dict(model=arm, reference_role="historical_checkpoint_reference_only" if arm == "F0" else
                       "clean_initialization_context_only" if arm == "C0" else "paired_masked_training_arm",
                       images=len(rows), correct=task["correct"],
                       **{key + "_pct": 100 * task[key] for key in ("Overall", "Macro_F1", "Balanced", "Worst")})
        for prefix, values in (("ClassLevel", class_score), ("ImageHighConfidence", image_score)):
            for metric in ("accuracy", "macro_F1", "positive_recall", "negative_recall"):
                metrics[prefix + "_concept_" + metric + "_pct"] = (
                    100 * values[metric] if values[metric] is not None else None)
            for metric in ("valid_elements", "supported_slots", "images_with_valid_labels", "images_without_valid_labels"):
                metrics[prefix + "_" + metric] = values[metric]
        metric_rows.append(metrics)
        pred = output["logits"].argmax(1)
        correct_class = (output["p"] >= .5) == class_truth
        correct_image = ((output["p"] >= .5) == image_truth) & image_valid
        for item in per_class:
            c, subset = item["class_id"], labels == item["class_id"]
            image_count = int(image_valid[subset].sum())
            class_rows.append(dict(
                model=arm, class_name=names[c], **item,
                ClassLevel_concept_accuracy=float(correct_class[subset].mean()),
                ImageHighConfidence_concept_accuracy=ratio(int(correct_image[subset].sum()), image_count),
                ImageHighConfidence_valid_elements=image_count,
                ImageHighConfidence_images_without_valid_labels=int((~image_valid[subset].any(1)).sum())))
        for i, row in enumerate(rows):
            valid_count = int(image_valid[i].sum())
            image_rows.append(dict(model=arm, image_id=row["image_id"], class_id=int(labels[i]),
                physical_key=row["physical_key"], prediction=int(pred[i]), correct=bool(pred[i] == labels[i]),
                ClassLevel_concept_accuracy=float(correct_class[i].mean()),
                ImageHighConfidence_valid_concepts=valid_count,
                ImageHighConfidence_concept_accuracy=ratio(int(correct_image[i].sum()), valid_count),
                ImageHighConfidence_diagnostic_status="AVAILABLE" if valid_count else "NO_VALID_IMAGE_CONCEPTS",
                ImageHighConfidence_concept_errors=int(valid_count - correct_image[i].sum()) if valid_count else None))
    deltas, changes, class_deltas = [], [], []
    for candidate, reference in (("FI", "FM"), ("FI", "F0"), ("FM", "F0")):
        old = predictions[reference]["logits"].argmax(1)
        new = predictions[candidate]["logits"].argmax(1)
        before, after = old == labels, new == labels
        repaired, damaged = ~before & after, before & ~after
        corrected, added = int(repaired.sum()), int(damaged.sum())
        primary = candidate == "FI"
        pvalue = mcnemar(corrected, added)
        delta = dict(candidate=candidate, reference=reference, comparison_scope="primary" if primary else "mask_budget_context",
            **{key + "_delta_pp": 100 * (scores[candidate][key] - scores[reference][key])
               for key in ("Overall", "Macro_F1", "Balanced", "Worst")},
            corrected=corrected, added_errors=added, net_corrected=corrected - added,
            both_correct=int((before & after).sum()), both_wrong=int((~before & ~after).sum()),
            mcnemar_exact_p=pvalue, mcnemar_bonferroni_two_primary_p=min(1., 2 * pvalue) if primary else None)
        for scope in ("ClassLevel", "ImageHighConfidence"):
            a, b = concept_details[candidate][scope]["accuracy"], concept_details[reference][scope]["accuracy"]
            delta[scope + "_concept_accuracy_delta_pp"] = 100 * (a - b) if a is not None and b is not None else None
        deltas.append(delta)
        for c in range(200):
            subset = labels == c
            class_deltas.append(dict(candidate=candidate, reference=reference, class_id=c, class_name=names[c],
                support=int(subset.sum()), previous_correct=int(before[subset].sum()), current_correct=int(after[subset].sum()),
                accuracy_delta_pp=100 * float(after[subset].mean() - before[subset].mean()),
                corrected=int(repaired[subset].sum()), added_errors=int(damaged[subset].sum())))
        for i, row in enumerate(rows):
            changes.append(dict(candidate=candidate, reference=reference, image_id=row["image_id"], class_id=int(labels[i]),
                physical_key=row["physical_key"], previous_prediction=int(old[i]), current_prediction=int(new[i]),
                previous_correct=bool(before[i]), current_correct=bool(after[i]),
                change="corrected" if repaired[i] else "added_error" if damaged[i] else
                       "still_correct" if after[i] else "still_wrong"))
    threshold = config["clear_gain_min_pp"]  # Existing F0 experiment protocol's 1pp descriptive threshold; fixed before this pilot.
    supported = all(row["Overall_delta_pp"] >= threshold and row["Macro_F1_delta_pp"] >= threshold
                    and row["mcnemar_bonferroni_two_primary_p"] < config["decision_alpha"] for row in deltas[:2])
    decision = dict(
        verdict="IMAGE_SPECIFIC_SUPERVISION_SUPPORTED_IN_THIS_FIXED_SEED0_SETTING" if supported else
                "NO_VERIFIED_TASK_BENEFIT_STOP_NO_SEARCH",
        decision_rule=f"FI-FM and FI-F0 both >= {threshold:g}pp Overall and Macro-F1, and two-primary exact-McNemar adjusted p < .05",
        paired_test_scope="Overall correctness on the same1198 images, not a significance test for Macro-F1 or across seeds",
        label_definition_control="FI-FM isolates labels on the identical mask; FI-F0 includes mask/normalization budget differences",
        generalization_scope="One clean StageA seed0 and fixed20epoch fine-tuning; not multi-seed confirmation",
        D_CGFS_synthesis_success_claim=False, no_followup_parameter_search=True,
        primary_comparisons=deltas[:2])
    csv_new(report_dir / "metrics.csv", metric_rows)
    csv_new(report_dir / "all_200_class_metrics.csv", class_rows)
    csv_new(report_dir / "all_200_class_deltas.csv", class_deltas)
    csv_new(report_dir / "all_112_concept_metrics.csv", concepts)
    csv_new(report_dir / "VAL_image_predictions.csv", image_rows)
    csv_new(report_dir / "paired_deltas.csv", deltas)
    csv_new(report_dir / "paired_image_changes.csv", changes)
    arrays = dict(image_ids=ids, labels=labels, ClassLevel_truth=class_truth,
                  ImageHighConfidence_truth=image_truth, ImageHighConfidence_mask=image_valid)
    for arm, output in predictions.items():
        arrays[arm + "_native_p"], arrays[arm + "_logits"] = output["p"], output["logits"]
    npz_new(report_dir / "VAL_predictions.npz", **arrays)
    json_new(report_dir / "decision.json", decision)
    json_new(report_dir / "evaluation_audit.json", dict(
        status="COMPLETE", only_final_epoch20=True, all_training_completed_before_VAL=True,
        no_GT_in_forward=True, no_intervention=True, TEST_opened=False, actual_unified_evaluation_models=["C0", "F0", "FM", "FI"],
        F0_reference_checkpoint=checkpoint_audit["F0"], final_checkpoints=checkpoint_audit,
        original_C0_replay=c0_replay, historical_F0_cache_comparison=reference_audit,
        native_inference=inference_audit, image_annotation_audit=annotation_audit,
        inherited_split_limitation=limitation, access_violations=guard.events,
        evaluation_source_sha256=source_hashes(), named_concept_scopes=concept_details))
    write_results(report_dir, metric_rows, deltas, decision, read_json(run_dir / "supervision_audit.json"), annotation_audit)
    guard.clean()
    return decision


def write_results(report_dir, metrics, deltas, decision, train_audit, val_audit):
    lines = ["# Fixed Image-Specific Concept Supervision Pilot", "",
        "状态：固定epoch20统一评价完成。判定：" + decision["verdict"], "",
        "FM/FI均从同一clean StageA seed0 epoch100独立初始化；F0仅为历史真实checkpoint的统一推理参考。",
        "每臂20轮，每轮75步，共1500次Adam更新；未选择最佳epoch，未训练新StageA。", "",
        "| 模型 | Overall% | Macro-F1% | Balanced% | Worst% | 类级概念Acc% | 图片级高置信概念Acc% |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in metrics:
        values = [row[k] for k in ("Overall_pct", "Macro_F1_pct", "Balanced_pct", "Worst_pct",
                                  "ClassLevel_concept_accuracy_pct", "ImageHighConfidence_concept_accuracy_pct")]
        formatted = ["N/A" if v is None else f"{v:.4f}" for v in values]
        lines.append("| " + row["model"] + " | " + " | ".join(formatted) + " |")
    lines += ["", "| 比较 | ΔOverall pp | ΔMacro-F1 pp | ΔBalanced pp | ΔWorst pp | 纠正 | 新增错误 | 净纠错 | 校正McNemar p |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in deltas:
        p = row["mcnemar_bonferroni_two_primary_p"]
        lines.append(f"| {row['candidate']}-{row['reference']} | {row['Overall_delta_pp']:.4f} | "
                     f"{row['Macro_F1_delta_pp']:.4f} | {row['Balanced_delta_pp']:.4f} | {row['Worst_delta_pp']:.4f} | "
                     f"{row['corrected']} | {row['added_errors']} | {row['net_corrected']} | "
                     + ("N/A" if p is None else f"{p:.6g}") + " |")
    if decision["verdict"].startswith("IMAGE_SPECIFIC_SUPERVISION_SUPPORTED"):
        lines += ["", "结论：图片级概念监督在该固定设置下获得任务收益证据。"
                  "这不是跨seed确认，不代表D-CGFS合成机制成功。"]
    else:
        lines += ["", "结论：监督定义改动没有验证出相对于FM和已有F0的明确任务性能收益。"
                  "停止本pilot，不继续参数搜索、损失改动或选择其他epoch。"]
    annotations = train_audit["annotations"]
    lines += ["", "判定规则在运行前固定，采用F0所在历史实验协议中的1pp描述性门槛；具体规则：" + decision["decision_rule"],
        "McNemar仅检验配对任务正确性；不能将它解释为Macro-F1显著性或跨训练seed稳定性。",
        "FI-FM才是相同mask下的标签定义对照；FI-F0包含mask及归一化预算变化，不能全部归因于图片级标签。", "",
        f"合法TRAIN-L为{train_audit['legal_L_images']}张；有效监督元素/轮 {train_audit['valid_elements_per_epoch']}，"
        f"20轮总元素暴露 {train_audit['valid_elements_over20epochs']}；"
        f"无有效维度的L图片 {annotations['zero_valid_images']}，比例 {100 * train_audit['excluded_L_image_fraction']:.4f}%。",
        f"相同有效mask上：FM正/负={train_audit['FM_positive']}/{train_audit['FM_negative']}；"
        f"FI正/负={train_audit['FI_positive']}/{train_audit['FI_negative']}；"
        f"标签一致率={100 * train_audit['label_agreement_on_same_valid_elements']:.4f}%。",
        f"VAL图片级概念有效元素 {val_audit['valid_elements']}；无有效标注图片 {val_audit['zero_valid_images']}。"
        "这类图片的图片级概念指标为空，仍保留任务评价；类级与图片级指标不得混称。",
        "高置信标签是原图MTurk报告，非无噪声裁剪后真值；两臂使用同一固定CenterCrop及同一mask。",
        "保留原VAL1198及已知TRAIN3340/VAL3310同内容重复的历史局限，未声称内容完全独立。",
        "全部200类、逐图纠错/新增错误、112概念及两种概念监督定义分别见本目录CSV；"
        "初始化、实际像素/随机流/有效维度预算、梯度和冻结BN证明见上级paired_training_audit及FM/FI训练审计。", ""]
    (report_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")



def main():
    """Recovery export: requires both completed checkpoints; never resumes training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PACKAGE / "runs/seed0")
    parser.add_argument("--report-tag", default="evaluation_reexport",
                        help="New report subdirectory only; cannot select a model/epoch or tune a rule")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    require(run_dir.is_relative_to((PACKAGE / "runs").resolve())
            and run_dir != (PACKAGE / "runs").resolve(), "Not a pilot run directory")
    require(0 < len(args.report_tag) <= 64 and args.report_tag not in {".", ".."}
            and all(c.isascii() and (c.isalnum() or c in "_-") for c in args.report_tag), "Invalid report directory name")
    config, source = load_protocol()
    require(read_json(run_dir / "resolved_protocol.json") == config, "Training configuration changed")
    for variable, folder in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                             ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                             ("TMPDIR", "tmp")):
        path = run_dir / ".cache" / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    if str(ROOT / "cem") not in sys.path:
        sys.path.insert(1, str(ROOT / "cem"))
    guard = AccessGuard(config, source, run_dir)
    training_gate(run_dir, config)
    require(torch.cuda.is_available(), "CUDA required")
    device = torch.device(args.device)
    require(device.type == "cuda", "CUDA device required")
    torch.cuda.set_device(device)
    from concept_consistent_reweight.run import configure_numeric
    configure_numeric(0)
    guard.phase = "EVALUATION_ONLY"
    report = run_dir / args.report_tag
    decision = evaluate_final(config, source, run_dir, report, guard, device)
    guard.clean()
    json_new(report / "export_access_audit.json", dict(status="COMPLETE",
        classification_training_executed=False, annotation_access_receipts=guard.annotation_receipts,
        violations=guard.events, source_sha256=source_hashes()))
    print("RETURN_DIRECTORY", report)
    print("VERDICT", decision["verdict"])


if __name__ == "__main__":
    main()

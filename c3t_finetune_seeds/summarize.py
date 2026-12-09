"""Owner-only CSV/JSON summary after fixed VAL evaluation; no model, CUDA or image reads."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import statistics
import time
import traceback

from .method import (PROTOCOL,require,sha,read_json,json_new,csv_new,setup,config,init_run,
    sources,Guard,training_sources,seed_dir)


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def mean_sd(values):
    require(len(values)>=2,"sample standard deviation requires at least two seeds")
    return statistics.mean(values),statistics.stdev(values)


def markdown(columns,rows):
    lines = ["| "+" | ".join(label for _,label in columns)+" |",
             "| "+" | ".join("---" for _ in columns)+" |"]
    for row in rows:
        parts = []
        for key,_ in columns:
            value = row[key]
            parts.append("" if value is None else "%.6f"%value if isinstance(value,float) else str(value))
        lines.append("| "+" | ".join(parts)+" |")
    return "\n".join(lines)


def execute(output,c,source,plan):
    guard = Guard(c,source,output,plan)
    require(training_sources(sources(plan))==read_json(output/"RUN.json")["training_source_sha256"],
        "training source identity changed")
    complete = read_json(output/"FINAL_VAL_COMPLETE.json")
    require(complete["status"]=="COMPLETE" and complete["stagea_seed"]==0
        and complete["finetune_seeds"]==[0,1,2,3] and not complete["TEST_opened"],"final VAL evaluation incomplete")
    report = output/complete["report_directory"]
    for name,digest in complete["artifact_sha256"].items():
        require(sha(report/name)==digest,"completed VAL artifact changed: "+name)
    marker = output/"SUMMARY_COMPLETE.json"
    if marker.exists():
        saved = read_json(marker)
        directory = output/"summary"
        require(all(sha(directory/name)==digest for name,digest in saved["artifact_sha256"].items()),
            "completed summary changed")
        print("REUSE_COMPLETE_SUMMARY",directory,flush=True)
        return
    directory = output/"summary"
    require(not directory.exists(),"partial summary preserved; inspect failure without modifying algorithms")
    directory.mkdir()
    metrics = read_csv(report/"metrics.csv")
    deltas = read_csv(report/"paired_deltas.csv")
    norms = read_csv(report/"VAL_context_direction_norm_summary.csv")
    require(len(metrics)==12 and {(int(r["finetune_seed"]),r["arm"]) for r in metrics}==
        {(seed,arm) for seed in range(4) for arm in ("B","C","D")},"all four seeds and three arms required")
    require(all(r["stagea_seed"]=="0" and r["epoch"]=="20" and r["optimizer_updates"]=="1500"
        and r["images"]=="1198" for r in metrics),"mixed StageA/epoch/budget/split")
    require(len(deltas)==12 and {(int(r["finetune_seed"]),r["candidate"],r["reference"]) for r in deltas}==
        {(seed,candidate,reference) for seed in range(4) for candidate,reference in (("D","B"),("D","C"),("C","B"))},
        "missing paired comparisons")
    lookup = {(int(r["finetune_seed"]),r["arm"]):r for r in metrics}
    groups,paired_groups = [],[]
    for seeds in plan["summary"]["groups"]:
        group = "new_finetune_seeds123" if seeds==[1,2,3] else "development0_plus_finetune123"
        for arm in ("B","C","D"):
            for metric in plan["summary"]["metrics"]:
                mean,sd = mean_sd([float(lookup[(seed,arm)][metric]) for seed in seeds])
                groups.append(dict(group=group,seeds=",".join(map(str,seeds)),n=len(seeds),stagea_seed=0,
                    independent_StageA_seeds=1,arm=arm,metric=metric,mean=mean,sample_std=sd,
                    mean_percent=100*mean,sample_std_pp=100*sd,std_ddof=1))
        for candidate,reference in (("D","B"),("D","C"),("C","B")):
            selected = [r for r in deltas if int(r["finetune_seed"]) in seeds
                and r["candidate"]==candidate and r["reference"]==reference]
            require(len(selected)==len(seeds),"paired group incomplete")
            for metric in ("Overall_delta_pp","Macro_F1_delta_pp","Balanced_delta_pp",
                "ClassLevel_concept_accuracy_delta_pp","ClassLevel_concept_macro_F1_delta_pp"):
                mean,sd = mean_sd([float(r[metric]) for r in selected])
                paired_groups.append(dict(group=group,seeds=",".join(map(str,seeds)),n=len(seeds),
                    stagea_seed=0,candidate=candidate,reference=reference,metric=metric,
                    mean_delta_pp=mean,sample_std_delta_pp=sd,std_ddof=1,
                    positive_seeds=sum(float(r[metric])>0 for r in selected),
                    negative_seeds=sum(float(r[metric])<0 for r in selected),
                    zero_seeds=sum(float(r[metric])==0 for r in selected)))
    norm_rows = []
    for row in norms:
        if row["scope"]!="fixed_B_rival":
            continue
        seed = int(row["finetune_seed"])
        measured = lookup[(seed,row["model"])]
        norm_rows.append(dict(stagea_seed=0,finetune_seed=seed,arm=row["model"],
            context_difference_norm_mean=float(row["difference_norm_mean"]),
            selected_context_difference_norm_mean=float(row["selected_difference_norm_mean"])
                if row["selected_difference_norm_mean"] else None,
            signed_direction_cosine_mean=float(row["signed_cosine_mean"]) if row["signed_cosine_mean"] else None,
            aligned_fraction=float(row["aligned_fraction"]) if row["aligned_fraction"] else None,
            signed_q_mean=float(row["signed_q_mean"]) if row["signed_q_mean"] else None,
            diagnostic_softplus=float(row["C3T_diagnostic_softplus"]) if row["C3T_diagnostic_softplus"] else None,
            selected_W_difference_norm_mean=float(row["selected_W_difference_norm_mean"])
                if row["selected_W_difference_norm_mean"] else None,
            ClassLevel_concept_accuracy=float(measured["ClassLevel_concept_accuracy"]),
            ClassLevel_concept_macro_F1=float(measured["ClassLevel_concept_macro_F1"])))
    require(len(norm_rows)==12,"all per-seed B/C/D Context diagnostics required")
    pairing = []
    for seed in (1,2,3):
        for arm in ("C","D"):
            audit_path = seed_dir(output,seed)/arm/"training_audit.json"
            audit = read_json(audit_path)
            require(audit["status"]=="COMPLETE" and audit["B_matching_batch_rows"]==1500
                and audit["stagea_seed"]==0 and audit["finetune_seed"]==seed
                and audit["extra_weight"]==.1 and audit["optimizer_updates"]==1500
                and not audit["VAL_opened"] and not audit["TEST_opened"],
                "actual per-batch pairing not certified")
            pairing.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,
                actual_B_matched_batches=1500,initial_checkpoint_sha256=audit["initial_checkpoint_sha256"],
                B_reference_training_audit_sha256=audit["B_reference_training_audit_sha256"],
                training_audit_sha256=sha(audit_path),schedule_sha256=audit["schedule_sha256"],
                DINO_view_cache_sha256=audit["cache_sha256"],TRAIN_U_concept_GT_used=0))
    csv_new(directory/"all_four_finetune_seed_metrics.csv",metrics)
    csv_new(directory/"D_B_D_C_and_C_B_seedwise_deltas.csv",deltas)
    csv_new(directory/"group_mean_sample_std.csv",groups)
    csv_new(directory/"paired_delta_mean_sample_std.csv",paired_groups)
    csv_new(directory/"per_seed_context_norm_direction_and_concept_accuracy.csv",norm_rows)
    csv_new(directory/"B_C_D_actual_training_pairing.csv",pairing)
    compare_rows = read_csv(report/"context_scale_direction_comparisons.csv")
    csv_new(directory/"context_scale_direction_comparisons.csv",compare_rows)
    lines = ["# C3T 固定配对微调 Seed0–3 复现结果","",
        "所有模型来自同一 clean StageA Seed0 epoch100。Seed1–3仅改变微调随机性；独立StageA数量为1。",
        "Seed0是方法开发种子，另列新增Seed1–3和全部Seed0–3。末轮epoch20，1500次更新，原VAL1198；未读取TEST，未选择最佳种子或epoch。","",
        "## 每个微调种子的任务与概念结果","",
        markdown([("finetune_seed","FT seed"),("arm","Arm"),("Overall","Overall fraction"),
            ("Macro_F1","Macro-F1 fraction"),("Balanced","Balanced fraction"),
            ("ClassLevel_concept_accuracy","Class concept accuracy fraction")],metrics),"",
        "## 配对任务变化","",
        markdown([("finetune_seed","FT seed"),("candidate","Candidate"),("reference","Reference"),
            ("Overall_delta_pp","Overall pp"),("Macro_F1_delta_pp","Macro-F1 pp"),
            ("Balanced_delta_pp","Balanced pp"),("corrected","Corrected"),("added_errors","Worsened"),
            ("net_correct","Net")],deltas),"",
        "## 各组均值与样本标准差","",
        markdown([("group","Group"),("arm","Arm"),("metric","Metric"),
            ("mean_percent","Mean percent"),("sample_std_pp","Sample SD pp"),("n","n")],groups),"",
        "## 配对差值的均值与样本标准差","",
        markdown([("group","Group"),("candidate","Candidate"),("reference","Reference"),("metric","Metric"),
            ("mean_delta_pp","Mean pp"),("sample_std_delta_pp","Sample SD pp"),("positive_seeds","Positive seeds")],paired_groups),"",
        "## Context范数与归一化方向","",
        markdown([("finetune_seed","FT seed"),("arm","Arm"),("context_difference_norm_mean","Mean norm ||e+−e−||"),
            ("selected_context_difference_norm_mean","Eligible norm"),("signed_direction_cosine_mean","Signed cosine"),
            ("aligned_fraction","Aligned fraction"),("diagnostic_softplus","Diagnostic softplus"),
            ("ClassLevel_concept_accuracy","Class concept accuracy fraction")],norm_rows),"",
        "方向余弦为 t·(W_y−W_r)·(e+−e−)/(||W_y−W_r||·||e+−e−||)。每个种子固定其B的竞争类及相同TRAIN-L类别属性掩码。",
        "同一块的纯正比例缩放不改变余弦；范数、方向、分类头协同变化及样本间非均匀缩放仍可能共同作用。即使平均余弦改善，也不能据此完全排除范数放大贡献。",
        "context_scale_direction_comparisons.csv 仅描述损失下降、范数上升但平均方向未改善的兼容模式，不作独立因果判定。跨种子竞争类可不同。",
        "TRAIN_final_epoch_context_diagnostics.csv 使用训练时各模型自身的动态竞争类；不能与固定B竞争类的VAL诊断直接当成同一个损失。",
        "原类级概念指标是代理属性一致性，不是图片级概念忠实性。主指标保留1198张；1197张已知重复内容剔除敏感性单列。",
        "C/D新增项的有效槽位和梯度量级沿用Seed0的不同定义；0.1同权重不代表相同梯度尺度，原始训练审计同时保留。","",
        "逐图、全部200类、逐概念及Context详细数据位于 ../"+complete["report_directory"]+"/。",
        "本报告只汇总冻结实验，不授权根据VAL修改C3T超参数、数据筛选或模型，也不触及已冻结TEST结果。",""]
    with (directory/"SUMMARY.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    guard.clean()
    json_new(directory/"summary_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,
        stagea_seed=0,finetune_seeds=[0,1,2,3],new_finetune_seeds=[1,2,3],independent_StageA_seeds=1,
        metrics_unit="fractions; explicit percentage/pp columns for aggregates",std_ddof=1,
        seed0_is_development_seed=True,no_best_seed_or_epoch_selection=True,no_model_or_image_or_CUDA_calls=True,
        TEST_opened=False,source_sha256=sources(plan),evaluation_artifact_sha256=complete["artifact_sha256"],
        norm_scaling_not_causally_ruled_out=True,access_violations=guard.events))
    artifacts = {path.name:sha(path) for path in directory.iterdir() if path.is_file()}
    json_new(marker,dict(status="COMPLETE",artifact_sha256=artifacts,TEST_opened=False))
    print("SUMMARY_DIRECTORY",directory,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag",help="same output-only tag as train/evaluate")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,plan = config()
        init_run(output,c,plan)
        execute(output,c,source,plan)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_summary_"+str(time.time_ns())+".json"),
            dict(status="FAIL_STOPPED",error=repr(error),traceback=traceback.format_exc(),no_auto_repair=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

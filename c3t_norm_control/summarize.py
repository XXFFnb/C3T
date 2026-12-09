"""Owner-only result summary from saved fixed endpoints. No model load, training, dataset read or TEST."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import statistics
import time
import traceback

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,csv_new,setup,config,init_run,
    Guard,sources,training_sources,verify_technical,seed_dir)


def csv_rows(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(columns,rows):
    lines = ["| "+" | ".join(label for _,label in columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for row in rows:
        lines.append("| "+" | ".join("" if row[key] is None else
            "%.6f"%row[key] if isinstance(row[key],float) else str(row[key]) for key,_ in columns)+" |")
    return "\n".join(lines)


def execute(output,c,source,repeat,p,tag):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    guard = Guard(c,source,output,repeat,p)
    verify_technical(output,p)
    require(training_sources(sources(p))==read_json(output/"RUN.json")["training_source_sha256"],"critical source changed")
    markers = {}
    for stage,filename in (("train","TRAIN_DIAGNOSTIC_COMPLETE.json"),("val","VAL_COMPLETE.json")):
        record = read_json(output/filename)
        require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL and not record["TEST_opened"],
            "complete both final collections first")
        directory = output/record["directory"]
        require(all(sha(directory/name)==digest for name,digest in record["artifact_sha256"].items()),
            "fixed collection artifacts changed")
        markers[stage] = record
    marker = output/"SUMMARY_COMPLETE.json"
    if marker.exists():
        record = read_json(marker)
        directory = output/record["directory"]
        require(all(sha(directory/name)==digest for name,digest in record["artifact_sha256"].items()),"completed summary changed")
        print("REUSE_COMPLETE_SUMMARY",directory,flush=True)
        return
    require(tag and len(tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in tag),"simple output-only summary tag")
    directory = output/tag
    require(not directory.exists(),"partial summary preserved; use output-only --summary-tag to repair export")
    directory.mkdir()
    val_dir = output/markers["val"]["directory"]
    train_dir = output/markers["train"]["directory"]
    rows = csv_rows(val_dir/"image_manifest.csv")
    with np.load(val_dir/"predictions_and_geometry.npz",allow_pickle=False) as data:
        ids,labels,truth,R = data["image_ids"],data["labels"],data["concept_truth"],data["C0_radius"]
        predictions = {seed:{name:{key:data["seed"+str(seed)+"_"+name+"_"+key] for key in ("p","logits")}
            for name in p["evaluation"]["four_groups"]} for seed in p["finetune_seeds"]}
        geometry = {seed:{name:{key:data["seed"+str(seed)+"_"+name+"_"+key] for key in ("raw_rho","rho","midpoint_norm")}
            for name in p["evaluation"]["four_groups"]} for seed in p["finetune_seeds"]}
    np.testing.assert_array_equal(ids,[r["image_id"] for r in rows])
    np.testing.assert_array_equal(labels,[int(r["class_id"]) for r in rows])
    require(len(rows)==1198 and truth.shape==(1198,112) and R.shape==(1198,112),"not the fixed VAL cohort")
    metrics,classes,concepts,paired,changes,class_deltas,interactions,norm_rows = [],[],[],[],[],[],[],[]
    scores_all = {}
    for seed in p["finetune_seeds"]:
        scores,cs,perclass = {},{},{}
        for name,values in predictions[seed].items():
            scores[name],perclass[name],_ = task_metrics(labels,values["logits"])
            cs[name],detail = concept_metrics(values["p"],truth)
            record = dict(stagea_seed=0,finetune_seed=seed,model=name,epoch=20,optimizer_updates=1500,
                **{k:v for k,v in scores[name].items() if k!="worst_class_ids"},
                ClassLevel_concept_accuracy=cs[name]["accuracy"],ClassLevel_concept_macro_F1=cs[name]["macro_F1"])
            metrics.append(record)
            classes.extend(dict(stagea_seed=0,finetune_seed=seed,model=name,**r) for r in perclass[name])
            concepts.extend(dict(stagea_seed=0,finetune_seed=seed,model=name,
                GT_scope="CLASS_LEVEL_VAL_REPORTING_ONLY",**r) for r in detail)
            g = geometry[seed][name]
            norm_rows.append(dict(stagea_seed=0,finetune_seed=seed,model=name,
                actual_half_difference_norm_mean=float(g["rho"].mean()),raw_half_difference_norm_mean=float(g["raw_rho"].mean()),
                midpoint_norm_mean=float(g["midpoint_norm"].mean()),reference_R_mean=float(R.mean()),
                actual_radius_max_abs_error=float(np.abs(g["rho"]-R).max()) if name.endswith("_fixed") else None))
        scores_all[seed] = scores
        for candidate,reference in (("D_free","B_free"),("D_fixed","B_fixed"),("B_fixed","B_free"),("D_fixed","D_free")):
            delta,detail = compare(candidate,reference,predictions[seed],labels,rows,scores,cs)
            delta["ClassLevel_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
            delta["ClassLevel_concept_macro_F1_delta_pp"] = 100*(cs[candidate]["macro_F1"]-cs[reference]["macro_F1"])
            paired.append(dict(stagea_seed=0,finetune_seed=seed,**delta))
            changes.extend(dict(stagea_seed=0,finetune_seed=seed,**r) for r in detail)
            class_deltas.extend(dict(stagea_seed=0,finetune_seed=seed,candidate=candidate,reference=reference,
                class_id=k,accuracy_delta_pp=100*(perclass[candidate][k]["accuracy"]-perclass[reference][k]["accuracy"]),
                F1_delta_pp=100*(perclass[candidate][k]["F1"]-perclass[reference][k]["F1"]),
                net_correct=perclass[candidate][k]["correct"]-perclass[reference][k]["correct"]) for k in range(200))
        for metric in ("Overall","Macro_F1","Balanced"):
            free = 100*(scores["D_free"][metric]-scores["B_free"][metric])
            fixed = 100*(scores["D_fixed"][metric]-scores["B_fixed"][metric])
            interactions.append(dict(stagea_seed=0,finetune_seed=seed,metric=metric,
                Delta_free_pp=free,Delta_fixed_pp=fixed,interaction_pp=fixed-free,
                B_fixed_minus_B_free_pp=100*(scores["B_fixed"][metric]-scores["B_free"][metric])))
        active = R>0
        left,right = geometry[seed]["B_fixed"]["rho"],geometry[seed]["D_fixed"]["rho"]
        require((left[~active]==0).all() and (right[~active]==0).all()
            and (np.abs(left[active]-right[active])<=2*p["projection"]["norm_rtol"]*R[active]).all(),
            "paired fixed arms do not have identical registered radii")
    means,effects = [],[]
    for name in p["evaluation"]["four_groups"]:
        for metric in ("Overall","Macro_F1","Balanced","Worst","ClassLevel_concept_accuracy","ClassLevel_concept_macro_F1"):
            values = [r[metric] for r in metrics if r["model"]==name]
            require(len(values)==4,"all seeds required")
            means.append(dict(model=name,metric=metric,n=4,mean_percent=100*statistics.mean(values),
                sample_std_pp=100*statistics.stdev(values),std_ddof=1,independent_StageA_seeds=1))
    for metric in ("Overall","Macro_F1","Balanced"):
        for field in ("Delta_free_pp","Delta_fixed_pp","interaction_pp","B_fixed_minus_B_free_pp"):
            selected = [r[field] for r in interactions if r["metric"]==metric]
            effects.append(dict(metric=metric,effect=field,n=4,mean_pp=statistics.mean(selected),
                sample_std_pp=statistics.stdev(selected),positive_seeds=sum(v>0 for v in selected),std_ddof=1))
    train_stats = []
    with np.load(train_dir/"C0_fixed_coordinate.npz",allow_pickle=False) as data:
        mask = data["mask"]
        train_ids = data["image_ids"]
        train_rivals = data["rival"]
    with np.load(train_dir/"predictions_and_geometry.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],train_ids)
        require(len(train_ids)==600,"only certified TRAIN-L geometry")
        train_R = data["C0_radius"]
        train_labels = data["labels"]
        for seed in p["finetune_seeds"]:
            for name in p["evaluation"]["four_groups"]:
                key = "seed"+str(seed)+"_"+name+"_"
                defined = data[key+"fixed_C0_cosine_defined"]
                cosine = data[key+"fixed_C0_cosine"]
                actual,raw = data[key+"rho"],data[key+"raw_rho"]
                valid = mask&defined
                scales = np.divide(train_R,raw,out=np.zeros_like(raw),where=raw>0)
                train_logits = data[key+"logits"].astype(np.float64)
                margin = train_logits[np.arange(600),train_labels]-train_logits[np.arange(600),train_rivals]
                train_stats.append(dict(stagea_seed=0,finetune_seed=seed,model=name,TRAIN_L_images=600,
                    common_eligible_slots=int(mask.sum()),defined_slots=int(valid.sum()),
                    missing_direction_slots=int((mask&~defined).sum()),
                    fixed_C0_signed_cosine_mean=float(cosine[valid].mean()) if valid.any() else None,
                    actual_half_difference_norm_mean=float(actual.mean()),raw_half_difference_norm_mean=float(raw.mean()),
                    midpoint_norm_mean=float(data[key+"midpoint_norm"].mean()),
                    native_margin_mean_vs_fixed_C0_rival=float(margin.mean()),
                    selected_current_head_difference_norm_mean=float(data[key+"current_head_difference_norm"][mask].mean()) if mask.any() else None,
                    native_p_saturation_fraction_le01_ge99=float(((data[key+"p"]<=.01)|(data[key+"p"]>=.99)).mean()),
                    R_to_raw_rho_min=float(scales[train_R>0].min()) if (train_R>0).any() else None,
                    R_to_raw_rho_max=float(scales[train_R>0].max()) if (train_R>0).any() else None,
                    no_generalization_claim=True))
    curves = []
    for seed in p["finetune_seeds"]:
        for arm in p["arms"]:
            curve = csv_rows(seed_dir(output,seed)/arm/"epoch_curves.csv")[-1]
            require(curve["epoch"]=="20" and curve["optimizer_updates"]=="1500","not fixed epoch20 training curve")
            curves.append(dict(stagea_seed=0,finetune_seed=seed,**curve))
    for filename,records in (("VAL_metrics_all_four_groups.csv",metrics),("VAL_all_200_class_metrics.csv",classes),
        ("VAL_all_200_class_deltas.csv",class_deltas),("VAL_class_level_concept_metrics.csv",concepts),
        ("VAL_paired_deltas.csv",paired),("VAL_paired_image_changes.csv",changes),
        ("seedwise_factorial_effects.csv",interactions),("group_mean_sample_std.csv",means),
        ("paired_effect_mean_sample_std.csv",effects),("VAL_radius_statistics.csv",norm_rows),
        ("TRAIN_L600_fixed_C0_coordinate_geometry.csv",train_stats),("fixed_controls_final_epoch_curves.csv",curves)):
        csv_new(directory/filename,records)
    lines = ["# C3T固定范数训练期机制对照","",
        "技术验证与性能验证分开：TECHNICAL_CHECK_COMPLETE在训练前只用解析张量及Seed0 TRAIN小样本，0更新、未用VAL/TEST。",
        "本报告来自全部8个新固定epoch20端点和8个冻结原B/D端点。相同StageA Seed0、四个微调Seed0–3；不是四个独立StageA。",
        "原B/D未重新训练；没有访问TEST、最佳epoch/seed选择或超参数搜索。","",
        table([("finetune_seed","FT seed"),("model","Group"),("Overall","Overall fraction"),
            ("Macro_F1","Macro-F1 fraction"),("Balanced","Balanced fraction"),
            ("ClassLevel_concept_accuracy","Class concept accuracy fraction")],metrics),"",
        table([("model","Group"),("metric","Metric"),("mean_percent","Mean %"),("sample_std_pp","Sample SD pp")],means),"",
        table([("finetune_seed","FT seed"),("metric","Metric"),("Delta_free_pp","Dfree-Bfree pp"),
            ("Delta_fixed_pp","Dfixed-Bfixed pp"),("interaction_pp","Interaction pp"),
            ("B_fixed_minus_B_free_pp","Constraint effect on B pp")],interactions),"",
        table([("metric","Metric"),("effect","Effect"),("mean_pp","Mean pp"),("sample_std_pp","Sample SD pp"),
            ("positive_seeds","Positive seeds")],effects),"",
        "固定范数仅允许方向变化，概率与全部损失都从同一受控Contexts计算。R来自冻结C0的同图同视图，不是当前学生关残差分支。",
        "实际d是(e+−e−)/2；完整差异范数为其两倍。原始未受控rho可以漂移，R/rho会改变有效梯度尺度，不能因参数数目相同宣称容量和难度完全相同。",
        "TRAIN_L600_FIXED_C0坐标仅为训练内方向诊断；共同mask和未定义方向数量必须一起读，不能当成未见泛化。",
        "若Delta_fixed保留正向信号，支持相同实际范数下C3T仍可能有效；不证明原收益主要来自方向。",
        "若Delta_fixed消失，也可能来自约束容量、梯度条件、训练难度或竞争类变化；不能单独证明原收益主要来自范数放大。",
        "分类头、m、p可以补偿；当前头余弦改善不等于Context独立转向。请同时读TRAIN固定C0坐标、head范数、半径误差、梯度和训练曲线。",
        "禁止将Delta_fixed/Delta_free解释为方向贡献比例，也不将交互量当成唯一范数因果效应。四种子均值/样本SD不证明跨StageA泛化或统计等效。",
        "VAL类级概念指标是代理属性一致性。既有TRAIN/VAL同字节重复如实保留在划分审计，不声称内容完全独立。",
        "任何性能结果均不用于改变半径、epsilon、权重、学习率、模型或训练轮次；不再读取TEST。",""]
    with (directory/"SUMMARY.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    guard.clean()
    json_new(directory/"summary_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,
        stagea_seed=0,finetune_seeds=[0,1,2,3],independent_StageA_seeds=1,
        no_model_load_or_original_dataset_read=True,TEST_opened=False,
        original_B_D_retrained=False,no_best_seed_or_epoch_selection=True,
        norm_direction_percentage_attribution=False,source_sha256=sources(p),
        technical_gate_sha256=sha(output/"TECHNICAL_CHECK_COMPLETE.json"),
        input_markers=markers,access_violations=guard.events))
    artifacts = {path.name:sha(path) for path in directory.iterdir() if path.is_file()}
    json_new(marker,dict(status="COMPLETE",directory=tag,artifact_sha256=artifacts,TEST_opened=False))
    print("SUMMARY_DIRECTORY",directory,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag")
    parser.add_argument("--summary-tag",default="summary",help="output-only repair of export, not a new experiment")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,repeat,p = config()
        init_run(output,c,p)
        execute(output,c,source,repeat,p,args.summary_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_summary_"+str(time.time_ns())+".json"),dict(status="STOPPED",
            error=repr(error),traceback=traceback.format_exc(),no_automatic_training_or_evaluation=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

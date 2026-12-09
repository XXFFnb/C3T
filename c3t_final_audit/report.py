"""Owner-only result exports from saved predictions; no raw dataset access, model loading or training."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .common import (ROOT,PROTOCOL,require,sha,read_json,read_csv,json_new,csv_new,npz_new,
    setup,plan,Guard,completed,assert_metrics)


def table(columns,rows):
    lines = ["| "+" | ".join(label for _,label in columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for row in rows:
        lines.append("| "+" | ".join("" if row[key] is None else
            "%.6f"%row[key] if isinstance(row[key],float) else str(row[key]) for key,_ in columns)+" |")
    return "\n".join(lines)


def export_norm(report,output,values,labels,rows,fixed_rival,p):
    import numpy as np
    with np.load(output/"VAL_context_norm_blocks.npz",allow_pickle=False) as data:
        norms = {name:{key:data[name+"_"+key] for key in ("m","d","positive","negative","native_z")}
                 for name in p["norm"]["conditions"]}
    with np.load(output/"VAL_matching_blocks.npz",allow_pickle=False) as data:
        matching = {name:{key:data[name+"_"+key] for key in (
            "source_d_norm","target_d_norm","matched_d_norm","scale","source_zero","target_zero","source_near_zero",
            "zero_source_positive_target_unmatchable","direction_cosine","direction_defined","target_minus_actual_norm")}
            for name in ("D_DNORM_TO_B","B_DNORM_TO_D")}
    n = len(labels)
    stats,concepts,matching_summary,special,margin_summary,margin_images = [],[],[],[],[],[]
    for condition,arrays in norms.items():
        for component,blocks in arrays.items():
            require(blocks.shape==(1198,112) and np.isfinite(blocks).all(),"invalid norm block array")
            stats.append(dict(condition=condition,component=component,slots=blocks.size,
                mean=float(blocks.mean()),std_population=float(blocks.std()),
                minimum=float(blocks.min()),p05=float(np.quantile(blocks,.05)),median=float(np.median(blocks)),
                p95=float(np.quantile(blocks,.95)),maximum=float(blocks.max())))
        concepts.extend(dict(condition=condition,concept_index=k,
            mean_d_norm=float(arrays["d"][:,k].mean()),std_d_norm=float(arrays["d"][:,k].std()),
            mean_m_norm=float(arrays["m"][:,k].mean()),mean_positive_norm=float(arrays["positive"][:,k].mean()),
            mean_negative_norm=float(arrays["negative"][:,k].mean())) for k in range(112))
    np.testing.assert_array_equal(fixed_rival.shape,(n,))
    require(np.all((fixed_rival>=0)&(fixed_rival<200)&(fixed_rival!=labels)),"bad fixed pre-intervention rival")
    competitor = values["B_NATIVE"]["logits"].copy()
    competitor[np.arange(n),labels] = -np.inf
    np.testing.assert_array_equal(fixed_rival,competitor.argmax(1))
    for condition,source in (("D_DNORM_TO_B","D_NATIVE"),("B_DNORM_TO_D","B_NATIVE")):
        audit = matching[condition]
        np.testing.assert_array_equal(values[condition]["p"],values[source]["p"])
        np.testing.assert_allclose(norms[condition]["m"],norms[source]["m"],atol=1e-10,rtol=1e-10)
        for key,array in audit.items():
            require(array.shape==(1198,112) and np.isfinite(array).all(),"bad saved matching diagnostics")
        gap = audit["target_minus_actual_norm"]
        valid = audit["direction_defined"]
        matching_summary.append(dict(condition=condition,source=source,slots=gap.size,eps=p["norm"]["eps"],
            source_zero_slots=int(audit["source_zero"].sum()),target_zero_slots=int(audit["target_zero"].sum()),
            zero_source_positive_target_unmatchable_slots=int(audit["zero_source_positive_target_unmatchable"].sum()),
            source_nonzero_norm_le_eps_slots=int(audit["source_near_zero"].sum()),
            target_norm_mean=float(audit["target_d_norm"].mean()),actual_matched_norm_mean=float(audit["matched_d_norm"].mean()),
            target_minus_actual_mean=float(gap.mean()),target_minus_actual_abs_max=float(np.abs(gap).max()),
            scale_min=float(audit["scale"].min()),scale_median=float(np.median(audit["scale"])),scale_max=float(audit["scale"].max()),
            defined_direction_slots=int(valid.sum()),
            max_abs_direction_cosine_minus1=float(np.abs(audit["direction_cosine"][valid]-1).max()) if valid.any() else None,
            exact_zero_source_direction_not_fabricated=True,images_excluded=0))
        selected = audit["source_zero"]|audit["target_zero"]|audit["source_near_zero"]
        for i,k in zip(*np.where(selected)):
            special.append(dict(condition=condition,image_id=rows[i]["image_id"],concept_index=int(k),
                source_d_norm=float(audit["source_d_norm"][i,k]),target_d_norm=float(audit["target_d_norm"][i,k]),
                matched_d_norm=float(audit["matched_d_norm"][i,k]),source_zero=bool(audit["source_zero"][i,k]),
                target_zero=bool(audit["target_zero"][i,k]),source_near_zero=bool(audit["source_near_zero"][i,k]),
                unmatchable=bool(audit["zero_source_positive_target_unmatchable"][i,k])))
        original_logits = values[source]["logits"].astype(np.float64)
        matched_logits = values[condition]["logits"].astype(np.float64)
        before = original_logits[np.arange(n),labels]-original_logits[np.arange(n),fixed_rival]
        after = matched_logits[np.arange(n),labels]-matched_logits[np.arange(n),fixed_rival]
        change = after-before
        margin_summary.append(dict(condition=condition,source=source,images=n,
            rival="unmodified_B_highest_nontrue_fixed_for_all_conditions",original_margin_mean=float(before.mean()),
            matched_margin_mean=float(after.mean()),signed_margin_delta_mean=float(change.mean()),
            abs_margin_delta_mean=float(np.abs(change).mean()),positive_changes=int((change>0).sum()),
            negative_changes=int((change<0).sum()),zero_changes=int((change==0).sum())))
        for i in range(n):
            margin_images.append(dict(condition=condition,source=source,image_id=rows[i]["image_id"],
                true_class=int(labels[i]),fixed_B_native_rival=int(fixed_rival[i]),original_margin=float(before[i]),
                matched_margin=float(after[i]),margin_delta=float(change[i]),
                original_correct=bool(values[source]["logits"][i].argmax()==labels[i]),
                matched_correct=bool(values[condition]["logits"][i].argmax()==labels[i]),
                original_d_norm_mean=float(audit["source_d_norm"][i].mean()),
                target_d_norm_mean=float(audit["target_d_norm"][i].mean()),
                matched_d_norm_mean=float(audit["matched_d_norm"][i].mean())))
    csv_new(report/"VAL_context_norm_statistics.csv",stats)
    csv_new(report/"VAL_all_112_concept_norm_statistics.csv",concepts)
    csv_new(report/"VAL_matching_zero_eps_statistics.csv",matching_summary)
    csv_new(report/"VAL_zero_or_near_zero_slots.csv",special,fields=(
        "condition","image_id","concept_index","source_d_norm","target_d_norm","matched_d_norm",
        "source_zero","target_zero","source_near_zero","unmatchable"))
    csv_new(report/"VAL_fixed_rival_margin_summary.csv",margin_summary)
    csv_new(report/"VAL_fixed_rival_margin_per_image.csv",margin_images)
    return stats,matching_summary,margin_summary


def export(task,report_tag="report",active_guard=None,run_tag=None):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    require(task in ("test_review","val_norm_match"),"only the requested two result types")
    require(report_tag and len(report_tag)<=64 and all(x.isascii() and (x.isalnum() or x in "_-") for x in report_tag),
        "simple output-only report tag required")
    output = setup(task,run_tag)
    p = plan()
    guard = active_guard or Guard(p,output,task,export_only=True)
    require(completed(output),"saved fixed predictions incomplete; do not recompute models in export")
    complete = read_json(output/"PREDICTIONS_COMPLETE.json")
    require(complete["task"]==task,"mixed result directory")
    require(sha(ROOT/"concept_consistent_reweight/evaluation.py")==p["base_source_pins"]["concept_consistent_reweight/evaluation.py"],
        "original metric formulas changed")
    marker = output/"REPORT_COMPLETE.json"
    if marker.exists():
        record = read_json(marker)
        report = output/record["report_directory"]
        require(all(sha(report/name)==digest for name,digest in record["artifact_sha256"].items()),"completed report changed")
        print("REUSE_SAVED_REPORT additional_dataset_reads=0 additional_model_forwards=0",report,flush=True)
        return report
    report = output/report_tag
    require(not report.exists(),"partial report preserved; use another output-only report tag, never rerun inference")
    report.mkdir()
    is_test = task=="test_review"
    prefix = "TEST" if is_test else "VAL"
    models = ["B","D"] if is_test else p["norm"]["conditions"]
    rows = read_csv(output/(prefix+"_manifest.csv"))
    with np.load(output/(prefix+"_predictions.npz"),allow_pickle=False) as data:
        ids,labels,truth = data["image_ids"],data["labels"],data["concept_truth"]
        values = {name:{key:data[name+"_"+key] for key in ("p","logits")} for name in models}
        rival = None if is_test else data["fixed_B_native_rival"]
    np.testing.assert_array_equal(ids,[r["image_id"] for r in rows])
    np.testing.assert_array_equal(labels,[int(r["class_id"]) for r in rows])
    count = 5794 if is_test else 1198
    require(len(rows)==count and len(set(ids))==count and truth.shape==(count,112)
        and np.isin(truth,[0,1]).all(),"bad saved ID/label/concept schema")
    scores,concept_scores,perclass,matrices = {},{},{},{}
    metrics,classes,concepts,image_rows = [],[],[],[]
    for name,prediction in values.items():
        require(prediction["p"].shape==(count,112) and prediction["logits"].shape==(count,200)
            and all(np.isfinite(v).all() for v in prediction.values()),"bad saved native arrays")
        scores[name],perclass[name],matrices[name] = task_metrics(labels,prediction["logits"])
        concept_scores[name],detail = concept_metrics(prediction["p"],truth)
        metrics.append(dict(model=name,**{k:v for k,v in scores[name].items() if k!="worst_class_ids"},
            ClassLevel_concept_accuracy=concept_scores[name]["accuracy"],
            ClassLevel_concept_macro_F1=concept_scores[name]["macro_F1"]))
        classes.extend(dict(model=name,class_name=complete["class_names"][str(r["class_id"])],**r) for r in perclass[name])
        concepts.extend(dict(model=name,GT_scope=prefix+"_CLASS_LEVEL_REPORT_ONLY",**r) for r in detail)
        image_rows.extend(dict(model=name,index=i,image_id=r["image_id"],class_id=int(labels[i]),
            physical_key=r["physical_key"],image_sha256=r["image_sha256"],
            prediction=int(prediction["logits"][i].argmax()),correct=bool(prediction["logits"][i].argmax()==labels[i]))
            for i,r in enumerate(rows))
    if is_test:
        assert_metrics(next(r for r in metrics if r["model"]=="B"),p["test"]["expected_B_metrics"])
        comparisons = [("D","B")]
    else:
        for name in ("B","D"):
            assert_metrics(next(r for r in metrics if r["model"]==name+"_NATIVE"),p["norm"]["expected_seed0_metrics"][name])
        comparisons = [("D_DNORM_TO_B","D_NATIVE"),("B_DNORM_TO_D","B_NATIVE")]
    deltas,changes,class_deltas = [],[],[]
    for candidate,reference in comparisons:
        delta,details = compare(candidate,reference,values,labels,rows,scores,concept_scores)
        delta["ClassLevel_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        delta["ClassLevel_concept_macro_F1_delta_pp"] = 100*(concept_scores[candidate]["macro_F1"]-concept_scores[reference]["macro_F1"])
        deltas.append(delta)
        changes.extend(details)
        class_deltas.extend(dict(candidate=candidate,reference=reference,class_id=k,
            class_name=complete["class_names"][str(k)],
            accuracy_delta_pp=100*(perclass[candidate][k]["accuracy"]-perclass[reference][k]["accuracy"]),
            F1_delta_pp=100*(perclass[candidate][k]["F1"]-perclass[reference][k]["F1"]),
            net_corrected=perclass[candidate][k]["correct"]-perclass[reference][k]["correct"]) for k in range(200))
    for name,records in (("metrics.csv",metrics),("paired_deltas.csv",deltas),("paired_image_changes.csv",changes),
        ("all_200_class_metrics.csv",classes),("all_200_class_deltas.csv",class_deltas),
        ("class_level_112_concept_metrics.csv",concepts),("image_predictions.csv",image_rows)):
        csv_new(report/(prefix+"_"+name),records)
    npz_new(report/(prefix+"_confusion_matrices.npz"),**matrices)
    lines = ["# "+("C3T Seed0 固定模型TEST复核" if is_test else "C3T / B Seed0 冻结模型Context范数匹配"),"",
        "全部使用已冻结epoch20权重；没有训练、分类头重拟合、最佳epoch选择或参数搜索。",""]
    display = [dict(model=r["model"],**{k:100*r[k] for k in
        ("Overall","Macro_F1","Balanced","Worst","ClassLevel_concept_accuracy")}) for r in metrics]
    lines += [table([("model","Condition"),("Overall","Overall %"),("Macro_F1","Macro-F1 %"),
        ("Balanced","Balanced %"),("Worst","Worst %"),("ClassLevel_concept_accuracy","Class concept accuracy %")],display),"",
        table([("candidate","Candidate"),("reference","Reference"),("Overall_delta_pp","Overall pp"),
            ("Macro_F1_delta_pp","Macro-F1 pp"),("corrected","Corrected"),("added_errors","New errors"),("net_correct","Net")],deltas),""]
    if is_test:
        gain = deltas[0]
        status = ("DESCRIPTIVE_FIXED_TEST_ADVANTAGE" if gain["Overall_delta_pp"]>0 and gain["Macro_F1_delta_pp"]>0
            else "ADVANTAGE_NOT_SUPPORTED_BY_BOTH_OVERALL_AND_MACRO_F1")
        lines += ["**本项目历史上已经访问过TEST。本次是冻结模型的TEST复核，不是全新盲测。**",
            "原B预测作为比较基准；当前B回放要求5794张任务top1和全部概念二值预测一致。ID、原始顺序、标签、概念GT及图片字节清单严格相同，没有重排、取交集或补接数据。",
            "观察结果："+status+"。若不支持优势，原样报告；不更换模型、epoch或根据TEST修改任何设置。",
            "概念准确率针对预处理类级112维属性，不是图片级Oracle忠实性；GT只参与最后指标，不进入模型。",
            "全部5794张是固定主结果。重复内容审计见上级split_and_duplicate_audit.json；字节检查不能排除近重复及外部DINO预训练重叠。",
            "单个StageA Seed0的固定复核不构成统计显著性或独立StageA复现结论。",""]
        json_new(report/"TEST_interpretation.json",dict(status=status,
            Overall_delta_pp=gain["Overall_delta_pp"],Macro_F1_delta_pp=gain["Macro_F1_delta_pp"],
            historical_project_TEST_exposure=True,pristine_blind_TEST_claim_allowed=False,
            no_algorithm_or_model_selection_allowed_after_result=True))
        summary_name = "TEST_REVIEW_SUMMARY.md"
    else:
        stats,matching,margins = export_norm(report,output,values,labels,rows,rival,p)
        d_stats = [r for r in stats if r["component"]=="d"]
        lines += ["A = D_DNORM_TO_B：保留D自身m、p、d方向和分类头，d范数使用同位置B目标。",
            "B = B_DNORM_TO_D：保留B自身m、p、d方向和分类头，d范数使用同位置D目标。",
            "这里d=(e_positive−e_negative)/2；不能与此前完整Context差异范数混淆。","",
            table([("condition","Condition"),("mean","Mean norm(d)"),("std_population","SD"),
                ("minimum","Min"),("median","Median"),("maximum","Max")],d_stats),"",
            table([("condition","Condition"),("source_zero_slots","Zero source"),
                ("zero_source_positive_target_unmatchable_slots","Unmatchable"),
                ("source_nonzero_norm_le_eps_slots","Near-zero source"),
                ("target_minus_actual_abs_max","Max target norm gap")],matching),"",
            table([("condition","Condition"),("original_margin_mean","Original margin"),
                ("matched_margin_mean","Matched margin"),("signed_margin_delta_mean","Mean signed delta"),
                ("abs_margin_delta_mean","Mean absolute delta")],margins),"",
            "固定eps=1e-12；原始d为零时没有可保留方向，仍保持零，明确记录无法匹配的位置。目标为零时置零。0<原范数<=eps仍按固定公式计算，记录epsilon导致的目标范数差，不换eps、不丢弃样本。",
            "对非零源，实际目标范数为 target_norm*source_norm/(source_norm+eps)，因此不能把带eps公式称为数学上的完全等范数；误差逐位置保存。",
            "竞争类由未干预B的最高非真实类一次性确定；四个条件都不重新选择竞争类。真实标签仅用于事后margin及指标。",
            "**这是训练后敏感性分析，不能独立证明范数变化的因果贡献，也不能替代公平的训练期范数控制对照。**",
            "改变d幅度会改变z的分布及与既有分类头的配合；性能变化可能反映冻结模型对这些改变的敏感性。",
            "VAL原1198张全部保留；已知TRAIN/VAL同字节重复如实记录，不宣称内容完全独立。未读取TEST，也没有读取TRAIN图片或进行DINO新特征提取。",
            "m、p、方向保持及原生embedding公式的数值检查见上级native_formula_reconstruction_audit.csv与norm_match_audit.json。",""]
        summary_name = "VAL_NORM_MATCH_SUMMARY.md"
    with (report/summary_name).open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    guard.clean()
    json_new(report/"report_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,task=task,
        additional_raw_dataset_reads=0,additional_model_loads=0,additional_model_forwards=0,
        source_predictions_sha256=sha(output/(prefix+"_predictions.npz")),
        frozen_protocol_sha256=sha(output/"FROZEN_PROTOCOL.json"),report_source_sha256=sha(ROOT/"c3t_final_audit/report.py"),
        concepts_are_class_level_proxy=True,TEST_access_by_this_export=False,access_violations=guard.events))
    artifacts = {path.name:sha(path) for path in report.iterdir() if path.is_file()}
    json_new(marker,dict(status="COMPLETE",report_directory=report_tag,artifact_sha256=artifacts))
    print("RESULT_REPORT_DIRECTORY",report,flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=("test","norm"),required=True)
    parser.add_argument("--report-tag",default="report")
    parser.add_argument("--run-tag",help="VAL-only output tag; must match norm_match --run-tag")
    args = parser.parse_args()
    task = "test_review" if args.task=="test" else "val_norm_match"
    output = setup(task,args.run_tag)
    try:
        export(task,args.report_tag,run_tag=args.run_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_export_"+str(time.time_ns())+".json"),
            dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),automatic_model_or_data_retry=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

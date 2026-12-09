"""Owner-only VAL summary: new FT seeds1-3 and historical FT seed0, all under SAME StageA0."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import time
import traceback
import zipfile

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,csv_new,setup,config,init_run,Guard,seed_dir)


def rows_csv(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_archive(output,report):
    target = output/"BP1_STAGEA0_FINETUNE_SEEDS0123_RESULTS.zip"
    receipt_path = output/"DELIVERY_ARCHIVE.json"
    if target.exists():
        require(sha(target)==read_json(receipt_path)["sha256"],"delivery archive changed")
        return target
    paths = [output/name for name in ("RUN.json","resolved_protocol.json","TRAIN_manifest.csv","train_identity.json",
        "concept_order.json","environment.json","BORROWED_TRAIN_CACHES.json","ALL_TRAINING_COMPLETE.json",
        "FINAL_VAL_COMPLETE.json","SUMMARY_COMPLETE.json")]
    paths += [p for p in (output/"source_snapshot").rglob("*") if p.is_file()]
    for seed in (1,2,3):
        directory = seed_dir(output,seed)
        paths += [directory/"schedule_audit.json"]
        for arm in ("B","P1"):
            paths += [directory/arm/name for name in ("initialization_and_scope.json","parameter_audit.json",
                "training_audit.json","batch_receipts.csv","epoch_curves.csv","gradient_and_freeze_audit.json",
                "zero_adapter_C0_replay.json","TRAIN_200_class_exposures.csv")]
    eval_complete = read_json(output/"FINAL_VAL_COMPLETE.json")
    evaluation = output/eval_complete["report_directory"]
    paths += [p for p in evaluation.rglob("*") if p.is_file() and p.suffix in {".csv",".json",".py",".md"}]
    paths += [p for p in report.rglob("*") if p.is_file() and p.name!="bundle_input_sha256.json"]
    paths = sorted(set(paths),key=lambda p:p.relative_to(output).as_posix())
    entries = {p.relative_to(output).as_posix():sha(p) for p in paths}
    manifest = report/"bundle_input_sha256.json"
    if manifest.exists():
        require(read_json(manifest)==entries,"bundle inputs changed")
    else:
        json_new(manifest,entries)
    paths.append(manifest)
    temp = output/(target.name+".part_"+str(time.time_ns()))
    with zipfile.ZipFile(temp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as packed:
        for path in sorted(paths,key=lambda p:p.relative_to(output).as_posix()):
            info = zipfile.ZipInfo(path.relative_to(output).as_posix(),date_time=(1980,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            packed.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    temp.rename(target)
    receipt = dict(path=target.name,sha256=sha(target),size_bytes=target.stat().st_size,
        model_weights_and_image_feature_caches_included=False,TEST_opened=False,StageA_seed=0,finetune_seeds=[0,1,2,3])
    if receipt_path.exists():
        require(read_json(receipt_path)==receipt,"rebuilt archive changed")
    else:
        json_new(receipt_path,receipt)
    return target


def execute(output,plan,c,source,report_tag):
    import numpy as np
    guard = Guard(c,source,output,plan)
    # No dataset load, model load or inference. All inputs below are frozen VAL records.
    guard.phase = "EVALUATION_ONLY"
    complete = read_json(output/"FINAL_VAL_COMPLETE.json")
    evaluation = output/complete["report_directory"]
    require(sha(evaluation/"metrics.csv")==complete["metrics_sha256"]
        and sha(evaluation/"paired_deltas.csv")==complete["paired_deltas_sha256"]
        and sha(evaluation/"evaluation_audit.json")==complete["evaluation_audit_sha256"]
        and sha(evaluation/"native_inference_audit.json")==complete["inference_audit_sha256"],
        "new fixed VAL records changed")
    require(sha(evaluation/"VAL_predictions.npz")==complete["predictions_sha256"]
        and sha(evaluation/"paired_image_changes.csv")==complete["paired_image_changes_sha256"],
        "paired image/prediction evidence changed")
    audit = read_json(evaluation/"evaluation_audit.json")
    require(audit["stagea_seed"]==0 and audit["finetune_seeds"]==[1,2,3]
        and audit["all_six_epoch20_before_VAL"] and audit["VAL_images"]==1198 and not audit["TEST_opened"],
        "new evaluation is not the fixed same-StageA0 VAL-only protocol")
    gate = read_json(output/"ALL_TRAINING_COMPLETE.json")
    for seed in (1,2,3):
        for arm in ("B","P1"):
            training = seed_dir(output,seed)/arm/"training_audit.json"
            row = read_json(training)
            require(sha(training)==gate["endpoints"][str(seed)][arm]["training_audit_sha256"]
                and row["stagea_seed"]==0 and row["finetune_seed"]==seed and row["epoch"]==20
                and row["optimizer_updates"]==1500 and not row["TEST_opened"]
                and row["initial_checkpoint_sha256"]==source["checkpoint_sha256"],"new seed provenance/budget mismatch")
    historical = plan["historical_VAL_seed0"]
    for key in ("metrics","paired","audit"):
        require(sha(ROOT/historical[key])==historical[key+"_sha256"],"historical SEED0 VAL artifact changed")
    old_audit = read_json(ROOT/historical["audit"])
    require(old_audit["checkpoints"]["B"]["sha256"]==historical["B_checkpoint_sha256"]
        and old_audit["checkpoints"]["P1"]["sha256"]==historical["P1_checkpoint_sha256"],"wrong historical seed0 checkpoints")
    inputs = dict(new_metrics_sha256=complete["metrics_sha256"],new_paired_sha256=complete["paired_deltas_sha256"],
        historical_VAL_metrics_sha256=historical["metrics_sha256"],historical_VAL_paired_sha256=historical["paired_sha256"])
    done_path = output/"SUMMARY_COMPLETE.json"
    if done_path.exists():
        saved = read_json(done_path)
        require(saved["inputs"]==inputs and sha(output/saved["report_directory"]/"summary_audit.json")==saved["summary_audit_sha256"],
            "completed summary/input changed")
        guard.clean()
        target = write_archive(output,output/saved["report_directory"])
        print("REUSE_COMPLETE_SUMMARY",target,flush=True)
        return

    metrics = plan["summary"]["metrics"]
    cells,paired = {},{}
    for row in rows_csv(evaluation/"metrics.csv"):
        seed,arm = int(row["finetune_seed"]),row["arm"]
        require(seed in (1,2,3) and arm in ("B","P1") and int(row["stagea_seed"])==0
            and (seed,arm) not in cells and int(row["images"])==1198,"invalid/duplicate new seed cell")
        cells[(seed,arm)] = {name:float(row[name]) for name in metrics}
    for row in rows_csv(evaluation/"paired_deltas.csv"):
        seed = int(row["finetune_seed"])
        require(seed in (1,2,3) and row["candidate"]=="P1" and row["reference"]=="B" and seed not in paired,
            "invalid new paired record")
        paired[seed] = row
    for row in rows_csv(ROOT/historical["metrics"]):
        if row["model"] in ("B","P1"):
            require((0,row["model"]) not in cells and int(row["images"])==1198,"invalid historical VAL cell")
            cells[(0,row["model"])] = {name:float(row[name]) for name in metrics}
    old_pairs = [row for row in rows_csv(ROOT/historical["paired"]) if row["candidate"]=="P1" and row["reference"]=="B"]
    require(len(old_pairs)==1,"historical P1-B paired record absent/ambiguous")
    paired[0] = old_pairs[0]
    require(set(cells)=={(seed,arm) for seed in (0,1,2,3) for arm in ("B","P1")} and set(paired)=={0,1,2,3},
        "all four FT seeds required; partial/best-seed summary forbidden")
    individual,delta_rows = [],[]
    for seed in (0,1,2,3):
        for arm in ("B","P1"):
            require(all(np.isfinite(v) and 0<=v<=1 for v in cells[(seed,arm)].values()),"invalid metric")
            individual.append(dict(stagea_seed=0,finetune_seed=seed,arm=arm,
                source="historical_development_VAL_seed0" if seed==0 else "new_paired_finetune_repeat",
                **cells[(seed,arm)]))
        row = paired[seed]
        require(int(row["paired_images"])==1198,"paired image budget mismatch")
        corrected,worsened,net = (int(row[k]) for k in ("corrected","added_errors","net_correct"))
        require(net==corrected-worsened,"paired correction arithmetic mismatch")
        delta = {name+"_delta_pp":100*(cells[(seed,"P1")][name]-cells[(seed,"B")][name]) for name in metrics}
        require(abs(delta["Overall_delta_pp"]-float(row["Overall_delta_pp"]))<1e-9
            and abs(delta["Overall_delta_pp"]-100*net/1198)<1e-9
            and abs(delta["Macro_F1_delta_pp"]-float(row["Macro_F1_delta_pp"]))<1e-9
            and abs(delta["Balanced_delta_pp"]-float(row["Balanced_delta_pp"]))<1e-9
            and abs(delta["ClassLevel_native_concept_accuracy_delta_pp"]-float(row["ClassLevel_native_concept_accuracy_delta_pp"]))<1e-9,
            "unpaired/inconsistent seedwise differences")
        delta_rows.append(dict(stagea_seed=0,finetune_seed=seed,paired_images=1198,**delta,
            corrected=corrected,worsened=worsened,net_improved=net))
    aggregate,paired_aggregate = [],[]
    for group in ((1,2,3),(0,1,2,3)):
        label = "new_FT_seeds123" if len(group)==3 else "historical0_plus_new123"
        for arm in ("B","P1"):
            for metric in metrics:
                values = np.asarray([cells[(seed,arm)][metric] for seed in group],np.float64)
                aggregate.append(dict(group=label,stagea_seed=0,finetune_seeds=";".join(map(str,group)),
                    n=len(group),arm=arm,metric=metric,mean=float(values.mean()),sample_std=float(values.std(ddof=1)),
                    mean_percent=100*float(values.mean()),sample_std_pp=100*float(values.std(ddof=1)),ddof=1))
        for metric in metrics:
            values = np.asarray([next(r for r in delta_rows if r["finetune_seed"]==seed)[metric+"_delta_pp"] for seed in group])
            paired_aggregate.append(dict(group=label,stagea_seed=0,finetune_seeds=";".join(map(str,group)),n=len(group),
                comparison="P1-B",metric=metric,mean_delta_pp=float(values.mean()),sample_std_delta_pp=float(values.std(ddof=1)),ddof=1))
    require(report_tag and len(report_tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in report_tag),
        "simple output-only summary tag")
    report = output/report_tag
    require(not report.exists(),"partial summary preserved; use another output-only report-tag")
    report.mkdir()
    csv_new(report/"all_four_finetune_seed_metrics.csv",individual)
    csv_new(report/"P1_minus_B_seedwise_deltas.csv",delta_rows)
    csv_new(report/"group_mean_sample_std.csv",aggregate)
    csv_new(report/"paired_delta_mean_sample_std.csv",paired_aggregate)
    for key in ("metrics","paired","audit"):
        with (report/("historical_seed0_VAL_"+key+(".json" if key=="audit" else ".csv"))).open("xb") as stream:
            stream.write((ROOT/historical[key]).read_bytes())
    with (report/"summary_source_snapshot.py").open("xb") as stream:
        stream.write((ROOT/"bp1_finetune_seeds/summarize.py").read_bytes())
    lines = ["# B / P1 paired fine-tuning repeats under SAME StageA Seed0","",
        "**These are fine-tuning seeds, NOT independent StageA seeds.** All models start from the same clean StageA0 epoch100 checkpoint.",
        "TEST results and algorithms remain frozen; TEST is never reopened. Primary reproducibility group is new FT seeds1,2,3.",
        "The0-3 group also contains the historical development seed0; it is displayed separately, not substituted for new-seed confirmation.","",
        "| FT seed | Metric | B % | P1 % | P1-B pp |","|---:|---|---:|---:|---:|"]
    for seed in (0,1,2,3):
        for metric in metrics:
            old,new = cells[(seed,"B")][metric],cells[(seed,"P1")][metric]
            lines.append(f"| {seed} | {metric} | {100*old:.4f} | {100*new:.4f} | {100*(new-old):+.4f} |")
    lines += ["","| FT seed | Corrected P1 vs B | Worsened | Net |","|---:|---:|---:|---:|"]
    for row in delta_rows:
        lines.append(f'| {row["finetune_seed"]} | {row["corrected"]} | {row["worsened"]} | {row["net_improved"]:+d} |')
    lines += ["","| Group | Arm | Metric | Mean % | Sample SD pp | n |","|---|---|---|---:|---:|---:|"]
    for row in aggregate:
        lines.append(f'| {row["group"]} | {row["arm"]} | {row["metric"]} | {row["mean_percent"]:.4f} | {row["sample_std_pp"]:.4f} | {row["n"]} |')
    lines += ["","| Group | P1-B metric | Mean pp | Sample SD pp | n |","|---|---|---:|---:|---:|"]
    for row in paired_aggregate:
        lines.append(f'| {row["group"]} | {row["metric"]} | {row["mean_delta_pp"]:+.4f} | {row["sample_std_delta_pp"]:.4f} | {row["n"]} |')
    lines += ["","All sample standard deviations use ddof=1. Paired SD is computed from per-seed P1-B differences, not from independent arm variances.",
        "No best seed is selected. All new endpoints use20epochs/1500updates, original B/P1 architectures, original legal600L BCE, taskCE, C0 TeacherKL and frozen backbone/BN.",
        "The same historically used VAL1198 is a development/reproducibility set; this task adds no fresh TEST evidence or independent StageA variability.",
        "Concept accuracy is preprocessed class-level native112 accuracy, not image-level Oracle accuracy.",""]
    with (report/"SUMMARY.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    guard.clean()
    json_new(report/"summary_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,inputs=inputs,
        stagea_seed=0,finetune_seeds=[0,1,2,3],new_finetune_seeds=[1,2,3],independent_StageA_seeds=1,
        sample_std_ddof=1,best_seed_selected=False,TEST_opened=False,models_or_datasets_loaded=False,
        historical_seed0_is_development_seed=True,access_violations=guard.events))
    json_new(done_path,dict(status="COMPLETE",inputs=inputs,report_directory=report_tag,
        summary_audit_sha256=sha(report/"summary_audit.json")))
    target = write_archive(output,report)
    print("SUMMARY_DIRECTORY",report,flush=True)
    print("RETURN_FILE",target,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-tag",default="summary",help="output-only export repair; cannot change selected seeds")
    args = parser.parse_args()
    output = setup()
    try:
        plan,b,c,source = config()
        init_run(output,plan,b,c)
        execute(output,plan,c,source,args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_summary_"+str(time.time_ns())+".json"),
            dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),TEST_not_reopened=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

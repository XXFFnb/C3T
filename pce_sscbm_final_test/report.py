"""Reproducible export from saved TEST predictions only; no dataset/model access."""
import csv
from .common import ROOT,PACKAGE,PROTOCOL,require,sha,read_json,json_new,csv_new


def export(output,report_tag="report"):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics,compare
    require(report_tag and len(report_tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in report_tag),
            "simple export-only report tag required")
    done = read_json(output/"PREDICTIONS_COMPLETE.json")
    frozen = read_json(output/"FROZEN_BEFORE_TEST.json")
    require(sha(ROOT/"concept_consistent_reweight/evaluation.py") ==
        frozen["plan"]["source_pins"]["concept_consistent_reweight/evaluation.py"],"original metric formulas changed")
    require(done["status"] == "COMPLETE" and done["protocol"] == PROTOCOL
        and done["models"] == ["F0","B","P1"] and frozen["candidate"] == "P1"
        and done["checkpoints"] == frozen["checkpoints"]
        and sha(output/"TEST_predictions.npz") == done["predictions_sha256"]
        and sha(output/"TEST_manifest.csv") == done["TEST_manifest_sha256"],"saved one-shot prediction identity changed")
    with (output/"TEST_manifest.csv").open(newline="",encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(output/"TEST_predictions.npz",allow_pickle=False) as data:
        ids,labels,truth = data["image_ids"],data["labels"],data["concept_truth"]
        predictions = {name:{key:data[name+"_"+key] for key in ("p","logits")} for name in ("F0","B","P1")}
        masks = {key:data[key] for key in ("exclude_TRAIN_VAL_byte_matches","exclude_TRAIN_VAL_and_later_TEST_duplicates")}
    np.testing.assert_array_equal(ids,np.asarray([r["image_id"] for r in rows]))
    np.testing.assert_array_equal(labels,np.asarray([int(r["class_id"]) for r in rows]))
    require(len(rows) == done["TEST_images"] and truth.shape == (len(rows),112)
        and np.isin(truth,[0,1]).all(),"bad saved TEST label/shape")
    for values in predictions.values():
        require(values["p"].shape == (len(rows),112) and values["logits"].shape == (len(rows),200)
            and all(np.isfinite(v).all() for v in values.values()),"bad saved prediction arrays")
    report = output/report_tag
    require(not report.exists(),"report exists; use another output-only report-tag, never rerun TEST")
    report.mkdir()
    with (report/"report_source_snapshot.py").open("xb") as stream:
        stream.write((PACKAGE/"report.py").read_bytes())
    scores,concept_scores,classes,metrics,concepts,images,perclass,matrices = {},{},[],[],[],[],{},{}

    for name,values in predictions.items():
        scores[name],perclass[name],matrices[name] = task_metrics(labels,values["logits"])
        concept_scores[name],details = concept_metrics(values["p"],truth)
        # Reused metric formulas are identical to VAL reporting; the provenance label is explicitly TEST here.
        concept_scores[name]["GT_scope"] = "TEST_REPORTING_ONLY_FIXED_MODELS"
        metrics.append(dict(model=name,**{k:v for k,v in scores[name].items() if k!="worst_class_ids"},
            ClassLevel_native_concept_accuracy=concept_scores[name]["accuracy"],
            ClassLevel_native_concept_macro_F1=concept_scores[name]["macro_F1"]))
        for row in perclass[name]:
            subset = labels == row["class_id"]
            classes.append(dict(model=name,class_name=done["class_names"][str(row["class_id"])],
                ClassLevel_native_concept_accuracy=float(((values["p"][subset]>=.5)==truth[subset].astype(bool)).mean()),**row))
        concepts.extend(dict(model=name,GT_scope="PREPROCESSED_CLASS_LEVEL_TEST_ONLY",**row) for row in details)
        for i,row in enumerate(rows):
            prediction = int(values["logits"][i].argmax())
            images.append(dict(model=name,image_id=row["image_id"],class_id=int(labels[i]),physical_key=row["physical_key"],
                image_sha256=row["image_sha256"],prediction=prediction,correct=prediction==int(labels[i]),
                ClassLevel_native_concept_accuracy=float(((values["p"][i]>=.5)==truth[i].astype(bool)).mean())))
    deltas,changes,class_deltas = [],[],[]
    for candidate,reference in (("P1","B"),("P1","F0")):
        delta,details = compare(candidate,reference,predictions,labels,rows,scores,concept_scores)
        delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
        delta["ClassLevel_native_concept_macro_F1_delta_pp"] = 100*(concept_scores[candidate]["macro_F1"]-concept_scores[reference]["macro_F1"])
        deltas.append(delta)
        changes.extend(details)
        for cls in range(200):
            new,old = perclass[candidate][cls],perclass[reference][cls]
            class_deltas.append(dict(candidate=candidate,reference=reference,class_id=cls,
                class_name=done["class_names"][str(cls)],accuracy_delta_pp=100*(new["accuracy"]-old["accuracy"]),
                F1_delta_pp=100*(new["F1"]-old["F1"]),net_corrected=new["correct"]-old["correct"]))
    sensitivity,sensitivity_delta = [],[]
    for label,mask in masks.items():
        require(mask.dtype == bool and mask.shape == (len(rows),),"invalid prespecified duplicate mask")
        counts = np.bincount(labels[mask],minlength=200)
        if not mask.any() or not (counts>0).all():
            sensitivity.append(dict(scope=label,model="ALL",status="NOT_COMPUTED_ALL200_CLASS_SUPPORT_REQUIRED",
                images=int(mask.sum()),missing_classes=";".join(map(str,np.flatnonzero(counts==0))),
                Overall=None,Macro_F1=None,Balanced=None,Worst=None,
                ClassLevel_native_concept_accuracy=None,ClassLevel_native_concept_macro_F1=None))
            continue
        sub_scores,sub_concept,sub_predictions = {},{},{}
        sub_rows = [row for row,keep in zip(rows,mask) if keep]
        for name,values in predictions.items():
            sub_predictions[name] = {k:v[mask] for k,v in values.items()}
            score,_,_ = task_metrics(labels[mask],values["logits"][mask])
            cm,_ = concept_metrics(values["p"][mask],truth[mask])
            sub_scores[name],sub_concept[name] = score,cm
            sensitivity.append(dict(scope=label,model=name,status="COMPLETE",images=int(mask.sum()),missing_classes="",
                **{k:score[k] for k in ("Overall","Macro_F1","Balanced","Worst")},
                ClassLevel_native_concept_accuracy=cm["accuracy"],ClassLevel_native_concept_macro_F1=cm["macro_F1"]))
        for candidate,reference in (("P1","B"),("P1","F0")):
            delta,_ = compare(candidate,reference,sub_predictions,labels[mask],sub_rows,sub_scores,sub_concept)
            delta["ClassLevel_native_concept_accuracy_delta_pp"] = delta.pop("Concept_accuracy_delta_pp")
            sensitivity_delta.append(dict(scope=label,**delta))
    support = all(d["Overall_delta_pp"]>0 and d["Macro_F1_delta_pp"]>0 for d in deltas)
    p1b = next(d for d in deltas if d["reference"]=="B")
    decision = dict(
        verdict="FIXED_TEST_REEVALUATION_DESCRIPTIVE_P1_ADVANTAGE" if support else "P1_ADVANTAGE_NOT_SUPPORTED_STOP",
        candidate_always_P1=True,no_replacement_candidate_selected=True,P2_not_evaluated=True,
        P1_Overall_and_Macro_F1_exceed_both_controls=support,
        P1_Overall_exceeds_B=p1b["Overall_delta_pp"]>0,
        P1_Macro_F1_exceeds_B=p1b["Macro_F1_delta_pp"]>0,
        P1_class_concept_accuracy_declines_vs_B=p1b["ClassLevel_native_concept_accuracy_delta_pp"]<0,
        historical_project_TEST_exposure=True,pristine_independent_TEST_claim_allowed=False,
        current_P1_TEST_selection_evidence=frozen["plan"]["historical_TEST_exposure"]["current_F0_B_P1_TEST_selection_evidence"],
        one_StageA_seed_only=True,no_statistical_significance_claim=True,
        no_algorithm_or_epoch_or_hyperparameter_changes_after_TEST=True,no_followup_model_search=True)
    csv_new(report/"TEST_metrics.csv",metrics)
    csv_new(report/"TEST_paired_deltas.csv",deltas)
    csv_new(report/"TEST_paired_image_changes.csv",changes)
    csv_new(report/"TEST_image_predictions.csv",images)
    csv_new(report/"TEST_all_200_class_metrics.csv",classes)
    csv_new(report/"TEST_all_200_class_deltas.csv",class_deltas)
    csv_new(report/"TEST_class_level_112_concept_metrics.csv",concepts)
    # ALL rows share identical columns even when a prespecified subset loses a class.
    csv_new(report/"TEST_duplicate_sensitivity.csv",sensitivity)
    csv_new(report/"TEST_duplicate_sensitivity_deltas.csv",sensitivity_delta)
    with (report/"TEST_confusion_matrices.npz").open("xb") as stream:
        np.savez_compressed(stream,**matrices)
    json_new(report/"decision.json",decision)
    lines = ["# Fixed P1 / B / F0 final TEST re-evaluation","",
        "**This is not a globally pristine independent TEST: historical project evaluations already used this split.**",
        "Current clean F0/B/P1 receipts do not show TEST training/selection, but unlogged prior decisions cannot be excluded.",
        "P1 was frozen before this run. P2 is excluded. No checkpoint, epoch, preprocessing or parameter is selected using TEST.","",
        "| Model | Overall % | Task Macro-F1 % | Balanced % | Worst % | ClassConcept % |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        lines.append("| "+row["model"]+" | "+" | ".join(f"{100*row[k]:.4f}" for k in
            ("Overall","Macro_F1","Balanced","Worst","ClassLevel_native_concept_accuracy"))+" |")
    lines += ["","| Pair | Overall pp | Macro-F1 pp | Corrected | Added errors | Net |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
            f'{row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["","Decision: **"+decision["verdict"]+"**.","",
        "If P1 does not exceed B in both Overall and Macro-F1, this fixed result does not support a P1 advantage; stop without TEST-based model replacement or tuning.",
        "P1 uses actual final DINO patch means, the existing local768->512 adapter at scale.1, original frozen FC512->1000, native112x32 embeddings and the original3584->200 c2y.",
        "Concept accuracy is against PREPROCESSED CLASS-LEVEL112 attributes, not image-level Oracle truth. No concept GT enters model inference.",
        "Full original TEST is primary. Duplicate sensitivity masks were fixed before predictions and are shared by all three models; see TEST_duplicate_sensitivity*.csv.",
        "Byte SHA checks do not exclude perceptual near-duplicates or overlap with external DINO pretraining.",
        "Positive differences are descriptive at one clean StageA Seed0; they do not prove query semantics, independent seeds, statistical significance or a paper contribution.",""]
    with (report/"TEST_SUMMARY.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    audit = dict(status="COMPLETE",protocol=PROTOCOL,models=["F0","B","P1"],candidate="P1",
        source_predictions_sha256=done["predictions_sha256"],TEST_manifest_sha256=done["TEST_manifest_sha256"],
        original_frozen_protocol_sha256=sha(output/"FROZEN_BEFORE_TEST.json"),
        report_source_sha256=sha(PACKAGE/"report.py"),export_access_scope="saved predictions/metadata only",
        additional_TEST_data_reads=0,additional_model_forwards=0,pristine_independent_TEST_claim_allowed=False)
    json_new(report/"report_audit.json",audit)
    json_new(output/"COMPLETE.json",dict(status="COMPLETE",protocol=PROTOCOL,report_directory=report_tag,
        report_audit_sha256=sha(report/"report_audit.json"),predictions_sha256=done["predictions_sha256"],
        decision_sha256=sha(report/"decision.json")))
    print("TEST_RESULT_DIRECTORY",report,flush=True)
    print("FIXED_RESULT_DECISION",decision["verdict"],flush=True)
    return report

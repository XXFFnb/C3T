"""Owner-only frozen Context polarity decomposition; old B and all previous results remain read-only."""
import sys
sys.dont_write_bytecode = True
import argparse
import os
from pathlib import Path
import time
import traceback

from rced.method import sha,read_json,json_new,csv_new,npz_new
from b_mechanism_decomposition import audit as base
from .polarity import TERMS,DERIVED,groups,decompose,extended_contributions,summaries,saturation_analysis

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
FILES = ("audit.py","polarity.py","protocol.json","REPORT_TEMPLATE.md","README_RUN_BY_OWNER.md")
require = base.require


class Guard(base.ReadOnlyVALGuard):
    def __init__(self,c,base_plan,output,plan):
        super().__init__(c,base_plan,output)
        origin = ROOT/plan["previous_run"]
        self.allowed.add((origin/"COMPLETE.json").resolve())
        for name in plan["previous_artifact_sha256"]:
            self.allowed.add((origin/name).resolve())


def prepare_output(tag):
    require(not tag or len(tag)<=64 and all(
        x.isascii() and (x.isalnum() or x in "_-") for x in tag),"invalid output-only run tag")
    output = PACKAGE/"runs"/("seed0_val"+("_"+tag if tag else ""))
    require(not output.exists(),"output exists; no overwrite/resume of any result")
    output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def configuration(output):
    plan = read_json(PACKAGE/"protocol.json")
    require(plan["protocol"]=="frozen-B-context-polarity-seed0-VAL-fixed-v1"
            and plan["split"]=="VAL" and plan["images"]==1198 and plan["batch_size"]==64
            and plan["parameter_updates"]==0 and plan["TEST_access"] is False
            and plan["saturation"]["epsilon"]==.05
            and plan["saturation"]["lower_inclusive"]==.05 and plan["saturation"]["upper_inclusive"]==.95
            and plan["associations"]["correlation_minimum_images"]==3
            and plan["groups"]==["all","R_wrong","F_corrected","F_new_errors"],
            "fixed diagnostic contract changed")
    for name,digest in plan["source_pins"].items():
        require(sha(ROOT/name)==digest,"original dependency changed: "+name)
    base_plan = read_json(ROOT/plan["base_protocol"])
    require(base_plan["checkpoint"]==plan["checkpoint"]
            and base_plan["checkpoint_sha256"]==plan["checkpoint_sha256"],"not the original B Seed0 epoch20")
    c = read_json(ROOT/base_plan["B_config"])
    current = {name:sha(ROOT/name) for name in list(plan["source_pins"])+
               ["b_context_polarity/"+name for name in FILES]}
    json_new(output/"resolved_protocol.json",dict(polarity=plan,previous=base_plan,original_B=c))
    json_new(output/"source_sha256.json",current)
    for name in current:
        target = output/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    return c,base_plan,plan,current


def previous_results(plan,rows,labels):
    import numpy as np
    origin = ROOT/plan["previous_run"]
    complete = read_json(origin/"COMPLETE.json")
    require(complete["status"]=="COMPLETE","previous mechanism audit not complete")
    for name,digest in plan["previous_artifact_sha256"].items():
        require(complete["files_sha256"][name]==digest and sha(origin/name)==digest,
                "previous required artifact changed: "+name)
    previous_audit = read_json(origin/"audit.json")
    require(previous_audit["status"]=="COMPLETE" and previous_audit["checkpoint_sha256"]==plan["checkpoint_sha256"]
            and previous_audit["optimizer_updates"]==0 and previous_audit["TEST_opened"] is False
            and previous_audit["all_weights_and_BN_buffers_bitwise_unchanged"] is True,
            "previous result did not use the same frozen B")
    previous_sources = read_json(origin/"source_sha256.json")
    require(previous_sources==plan["source_pins"],"source identity differs from the completed previous audit")
    ids = np.asarray([r["image_id"] for r in rows])
    with np.load(origin/"predictions.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],ids)
        np.testing.assert_array_equal(data["labels"],labels)
        result = {key:data[key] for key in ("pR","pF","A_logits","D_logits","fixed_A_rival")}
    require(result["pR"].shape==result["pF"].shape==(1198,112)
            and result["A_logits"].shape==result["D_logits"].shape==(1198,200)
            and result["fixed_A_rival"].shape==(1198,)
            and np.issubdtype(result["fixed_A_rival"].dtype,np.integer)
            and np.all(result["fixed_A_rival"]!=labels)
            and all(np.isfinite(v).all() for v in result.values()),"invalid previous prediction/rival shapes")
    with np.load(origin/"fixed_rival_concept_contributions.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],ids)
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["fixed_A_rival"],result["fixed_A_rival"])
        result["terms"] = {key:data[key] for key in (
            "contexts_at_R_probability","probability_at_R_contexts","interaction","probability_symmetric","contexts_symmetric")}
    require(all(v.shape==(1198,112) and np.isfinite(v).all() for v in result["terms"].values()),
            "invalid previous continuous decomposition")
    return result,previous_audit


def infer(model,rows,labels,features,previous,c,plan,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.native import native_forward
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    names = ("pR","pF","R_logits","F_logits","marginR","marginF")
    values = {name:[] for name in names}
    slots = {name:[] for name in TERMS}
    norms = {name:[] for name in TERMS}
    probes = []
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            images = images.to(device)
            full = model(images,torch.from_numpy(features[ix]).to(device))
            parts = dict(F={k:full[k] for k in ("p","positive","negative")},R=base.R_parts(model.core,full["pooled"]))
            zR = model.core.compute_concept_embedding(parts["R"]["positive"],parts["R"]["negative"],parts["R"]["p"])
            flatR,logitsR = model.core.predict_task_from_concept_embedding(zR)
            flatF,logitsF = model.core.predict_task_from_concept_embedding(full["z"])
            require(flatR.shape==flatF.shape==(len(ix),3584)
                    and torch.equal(flatR,zR.flatten(1)) and torch.equal(flatF,full["z"].flatten(1)),
                    "not the original native112x32 bottleneck")
            torch.testing.assert_close(logitsF,full["logits"],atol=0,rtol=0)
            if step==0:
                p0,z0,s0 = native_forward(model.core,images)
                torch.testing.assert_close(parts["R"]["p"],p0,atol=c["replay_p_atol"],rtol=0)
                torch.testing.assert_close(zR,z0,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(logitsR,s0,atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
            y = torch.from_numpy(labels[ix]).to(device)
            rival = torch.from_numpy(previous["fixed_A_rival"][ix]).to(device)
            competitors = logitsR.clone()
            competitors.scatter_(1,y[:,None],float("-inf"))
            require(torch.equal(competitors.argmax(1),rival),"R strongest rival differs from the completed prior audit")
            components,l2,marginR,marginF,errors = decompose(
                model.core,parts,zR,full["z"],logitsR,logitsF,y,rival,c,plan)
            probes.append(dict(batch=step+1,images=len(ix),element_count=int(zR.numel()),**errors))
            current = dict(pR=parts["R"]["p"],pF=parts["F"]["p"],R_logits=logitsR,F_logits=logitsF,
                           marginR=marginR,marginF=marginF)
            for name,tensor in current.items():
                require(torch.isfinite(tensor).all() and not tensor.requires_grad,"invalid frozen output: "+name)
                values[name].append(tensor.cpu().numpy())
            for name in TERMS:
                slots[name].append(components[name].cpu().numpy())
                norms[name].append(l2[name].cpu().numpy())
            require(all(not p.requires_grad and p.grad is None for p in model.parameters()),"model not fully frozen")
            if (step+1)%5==0 or step+1==len(loader):
                print("FROZEN_CONTEXT_POLARITY",min((step+1)*64,len(rows)),"/1198 zero updates",flush=True)
    torch.cuda.synchronize(device)
    values = {key:np.concatenate(v) for key,v in values.items()}
    slots = {key:np.concatenate(v) for key,v in slots.items()}
    norms = {key:np.concatenate(v) for key,v in norms.items()}
    replay = {}
    for name,old_name in (("pR","pR"),("pF","pF"),("R_logits","A_logits"),("F_logits","D_logits")):
        is_p = name.startswith("p")
        np.testing.assert_allclose(values[name],previous[old_name],
            atol=c["replay_p_atol"] if is_p else c["replay_logits_atol"],rtol=0 if is_p else c["replay_logits_rtol"])
        replay[name+"_max_abs"] = float(np.max(np.abs(values[name]-previous[old_name])))
    for name,old_name in (("R_logits","A_logits"),("F_logits","D_logits")):
        np.testing.assert_array_equal(values[name].argmax(1),previous[old_name].argmax(1))
    mapped = dict(contexts_at_R_probability=slots["shared_midpoint"]+slots["context_polarity"],
        probability_at_R_contexts=slots["probability"],interaction=slots["interaction"],
        probability_symmetric=slots["probability"]+.5*slots["interaction"],
        contexts_symmetric=slots["shared_midpoint"]+slots["context_polarity"]+.5*slots["interaction"])
    for key,array in mapped.items():
        np.testing.assert_allclose(array,previous["terms"][key],
            atol=4*c["replay_logits_atol"],rtol=4*c["replay_logits_rtol"])
        replay["previous_"+key+"_max_abs"] = float(np.max(np.abs(array-previous["terms"][key])))
    native_delta = values["marginF"]-values["marginR"]
    algebra_delta = sum(a.sum(1) for a in slots.values())
    np.testing.assert_allclose(algebra_delta,native_delta,atol=4*c["replay_logits_atol"],rtol=4*c["replay_logits_rtol"])
    maxima = {key:max(probe[key] for probe in probes) for key in probes[0] if key.endswith("_max_abs")}
    audit = dict(status="PASS",all_checked_elementwise=True,total_elements=sum(p["element_count"] for p in probes),
        per_batch_checks=probes,max_errors=maxima,prior_replay=replay,tolerances=plan["tolerances"],
        direct_raw_positive_negative_contexts=True,division_by_probability_used=False,
        same_frozen_linear_head=True,head_bias_cancels_in_F_minus_R=True,
        fixed_previous_R_rival=True,original_B_head_reconstruction_every_batch=True,R_native_check_batches=1,
        original_weights_frozen=True,no_parameter_updates=True,elapsed_seconds=time.perf_counter()-started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)))
    return values,slots,norms,audit


def report(output,plan,metric_rows,term_rows,saturation_rows,check_audit):
    table = base.table
    template = (PACKAGE/"REPORT_TEMPLATE.md").read_text(encoding="utf-8")
    metrics = [dict(branch=r["branch"],Overall=100*r["Overall"],Macro_F1=100*r["Macro_F1"],Balanced=100*r["Balanced"])
               for r in metric_rows]
    main = [r for r in term_rows if r["component"] in TERMS]
    derived = [r for r in term_rows if r["component"]==DERIVED]
    replacements = {
        "{{STATUS}}":"COMPLETE_FROZEN_CONTEXT_POLARITY_AUDIT",
        "{{CHECKPOINT}}":plan["checkpoint"],"{{CHECKPOINT_SHA256}}":plan["checkpoint_sha256"],
        "{{OUTPUT_DIRECTORY}}":str(output),
        "{{METRICS_TABLE}}":table([("branch","路径"),("Overall","Overall %"),("Macro_F1","Macro-F1 %"),
                                   ("Balanced","Balanced %")],metrics),
        "{{TERM_TABLE}}":table([("group","图片组"),("component","四项分量"),("images","图片数"),
            ("signed_mean","有符号均值"),("mean_absolute_image_contribution","平均逐图绝对值"),
            ("mean_sum_absolute_concept_contribution","平均逐图槽绝对值和")],main),
        "{{DERIVED_TABLE}}":table([("group","图片组"),("images","图片数"),("signed_mean","极性相关子和均值"),
            ("mean_absolute_image_contribution","平均逐图绝对值"),
            ("mean_sum_absolute_concept_contribution","平均逐图槽绝对值和")],derived),
        "{{SATURATION_TABLE}}":table([("group","图片组"),("branch","路径"),("images","图片数"),
            ("concept_slots","分母：概念槽数"),("low_slots","低端槽数"),("high_slots","高端槽数"),
            ("saturated_fraction","饱和槽比例")],saturation_rows),
        "{{IDENTITY_ERRORS}}":str(check_audit["max_errors"]),
        "{{PRIOR_REPLAY_ERRORS}}":str(check_audit["prior_replay"])
    }
    for key,value in replacements.items():
        template = template.replace(key,value)
    require("{{" not in template,"unfilled polarity report field")
    with (output/"CONTEXT_POLARITY_REPORT.md").open("x",encoding="utf-8") as stream:
        stream.write(template)


def export(output,plan,rows,labels,values,slots,norms,previous_rival,names,check_audit):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics
    group_masks = groups(labels,values["R_logits"],values["F_logits"])
    term_rows,concept_rows,class_rows = summaries(slots,norms,group_masks,labels)
    sat_rows,strata_rows,correlations,codes = saturation_analysis(values["pR"],values["pF"],slots,group_masks,plan)
    extended = extended_contributions(slots)
    per_image = []
    for i,row in enumerate(rows):
        record = dict(image_id=row["image_id"],class_id=int(labels[i]),fixed_R_rival=int(previous_rival[i]),
            R_prediction=int(values["R_logits"][i].argmax()),F_prediction=int(values["F_logits"][i].argmax()),
            R_correct=bool(values["R_logits"][i].argmax()==labels[i]),F_correct=bool(values["F_logits"][i].argmax()==labels[i]),
            fixed_R_margin_R=float(values["marginR"][i]),fixed_R_margin_F=float(values["marginF"][i]),
            native_margin_change=float(values["marginF"][i]-values["marginR"][i]),
            algebra_margin_change=float(sum(slots[name][i].sum() for name in TERMS)),
            R_saturated_fraction=float((codes["R"][i]!=1).mean()),F_saturated_fraction=float((codes["F"][i]!=1).mean()))
        for name in extended:
            record[name+"_signed"] = float(extended[name][i].sum())
            record[name+"_absolute_image"] = float(abs(extended[name][i].sum()))
            record[name+"_sum_absolute_concept"] = float(np.abs(extended[name][i]).sum())
        for name in TERMS:
            record[name+"_embedding_L2"] = float(norms[name][i])
        per_image.append(record)
    metric_rows,confusions = [],{}
    for branch in ("R","F"):
        score,_,confusions[branch] = task_metrics(labels,values[branch+"_logits"])
        metric_rows.append(dict(branch=branch,**{k:v for k,v in score.items() if k!="worst_class_ids"}))
    for row in class_rows:
        row["class_name"] = names[row["class_id"]]
    paths = (("term_group_summary.csv",term_rows),("polarity_by_image.csv",per_image),
        ("term_by_concept.csv",concept_rows),("term_by_class.csv",class_rows),
        ("saturation_summary.csv",sat_rows),("saturation_stratified_contributions.csv",strata_rows),
        ("saturation_contribution_correlations.csv",correlations),("metrics_RF.csv",metric_rows))
    for filename,records in paths:
        csv_new(output/filename,records)
    ids = np.asarray([r["image_id"] for r in rows])
    keep = ids!="3310"
    subvalues = {k:v[keep] for k,v in values.items()}
    subslots = {k:v[keep] for k,v in slots.items()}
    subnorms = {k:v[keep] for k,v in norms.items()}
    subgroups = groups(labels[keep],subvalues["R_logits"],subvalues["F_logits"])
    subterms,_,_ = summaries(subslots,subnorms,subgroups,labels[keep])
    subsat,_,_,_ = saturation_analysis(subvalues["pR"],subvalues["pF"],subslots,subgroups,plan)
    csv_new(output/"VAL1197_term_sensitivity.csv",subterms)
    csv_new(output/"VAL1197_saturation_sensitivity.csv",subsat)
    npz_new(output/"polarity_predictions_and_contributions.npz",image_ids=ids,labels=labels,
        fixed_R_rival=previous_rival,**values,**{name+"_per_concept_margin":v for name,v in slots.items()},
        **{name+"_embedding_L2":v for name,v in norms.items()})
    npz_new(output/"confusion_matrices_RF.npz",**confusions)
    return metric_rows,term_rows,sat_rows


def execute(output,c,base_plan,plan,source_hashes,device_name):
    import numpy as np
    import torch
    from dino_sscbe.method import runtime,environment,assert_frozen
    from concept_consistent_reweight.audit import verify_state
    guard = Guard(c,base_plan,output,plan)
    rows,labels,_,names,data_audit = base.load_VAL(c,base_plan,guard)
    features,cache_audit = base.load_CLS(c,base_plan,rows,labels)
    previous,prior_audit = previous_results(plan,rows,labels)
    device = runtime(device_name)
    historical_B = read_json(ROOT/base_plan["original_B_evaluation_audit"])
    require(environment(device)==historical_B["environment"]==prior_audit["environment"],
            "backend differs from B or completed mechanism audit")
    model,packed = base.load_frozen_B(c,base_plan,device)
    values,slots,norms,check_audit = infer(model,rows,labels,features,previous,c,plan,device)
    assert_frozen(model,inference=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    require(all(not p.requires_grad and p.grad is None for p in model.parameters()),"unexpected trainable parameter/gradient")
    for name,digest in source_hashes.items():
        require(sha(ROOT/name)==digest,"source changed during audit: "+name)
    for name,digest in plan["previous_artifact_sha256"].items():
        require(sha(ROOT/plan["previous_run"]/name)==digest,"previous result changed: "+name)
    require(sha(ROOT/plan["checkpoint"])==plan["checkpoint_sha256"]
            and sha(ROOT/base_plan["VAL_CLS_cache"])==base_plan["VAL_CLS_cache_sha256"],
            "checkpoint/cache changed during audit")
    require(not guard.events,"prohibited read/write occurred")
    metrics,term_rows,sat_rows = export(output,plan,rows,labels,values,slots,norms,previous["fixed_A_rival"],names,check_audit)
    json_new(output/"algebra_and_native_path_checks.json",check_audit)
    json_new(output/"data_and_proxy_audit.json",dict(data_audit,concept_GT_used_for_polarity_components=False))
    json_new(output/"frozen_DINO_cache_audit.json",cache_audit)
    json_new(output/"prior_result_identity.json",dict(
        previous_run=plan["previous_run"],previous_required_artifact_sha256=plan["previous_artifact_sha256"],
        previous_COMPLETE_sha256=sha(ROOT/plan["previous_run"]/"COMPLETE.json"),previous_files_modified=False))
    json_new(output/"input_sha256.json",{name:sha(ROOT/name) for name in sorted(guard.accessed_assets)})
    json_new(output/"audit.json",dict(status="COMPLETE",protocol=plan["protocol"],
        checkpoint_sha256=plan["checkpoint_sha256"],strict_complete_B_restore=True,
        all_parameters_and_BN_buffers_bitwise_unchanged=True,all_model_parameters_frozen=True,
        optimizer_created=False,optimizer_updates=0,TEST_opened=False,TRAIN_pickle_or_images_opened=False,
        raw_positive_negative_contexts_used=True,contexts_recovered_by_division=False,
        same_native_head=True,algebraic_NOT_causal=True,shared_midpoint_is_not_evidence_of_leakage=True,
        saturation_epsilon_fixed_before_VAL=.05,environment=environment(device),source_sha256=source_hashes,
        access_violations=guard.events))
    report(output,plan,metrics,term_rows,sat_rows,check_audit)
    artifacts = {p.name:sha(p) for p in output.iterdir() if p.is_file()}
    json_new(output/"COMPLETE.json",dict(status="COMPLETE",files_sha256=artifacts))
    print("RESULT_DIRECTORY",output,flush=True)
    print("REPORT",output/"CONTEXT_POLARITY_REPORT.md",flush=True)
    del model,packed
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag",help="fresh output name only; no change to model, data or thresholds")
    args = parser.parse_args()
    output = None
    try:
        output = prepare_output(args.run_tag)
        print("OWNER_EXECUTION_ONLY",output,"VAL1198 frozen B; zero optimizer updates",flush=True)
        c,base_plan,plan,source_hashes = configuration(output)
        execute(output,c,base_plan,plan,source_hashes,args.device)
    except BaseException as error:
        traceback.print_exc()
        if output is not None:
            json_new(output/"STOPPED.json",dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),
                no_training=True,no_partial_result_interpretation=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

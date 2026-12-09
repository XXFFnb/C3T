"""Isolated owner-run experiment, approved Top-3 M and matched S. Original sources/results stay read-only."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
from c3t_finetune_seeds.method import (
    config as original_config,Guard as OriginalGuard,load_train,attributes as original_attributes,
    existing_inputs,seed_inputs as original_seed_inputs,require,sha,read_json,json_new,csv_new,npz_new,
    runtime,environment,rng_sha,make_student,assert_frozen,gradient_norms,NATIVE_PREFIXES,flip_mask)
from c3t.method import extra_loss as original_Top1,derivative_and_route_gate as original_route_gate
from .objective import extra_loss,evidence,reduce_terms,select_rivals,route_gate,gradient_probe,diagnostics

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "multi-competitor-c3t-stagea0-ft0123-fixed-v1"
FILES = ("__init__.py","method.py","objective.py","check.py","train.py","evaluate.py","summarize.py",
    "protocol.json","STATIC_REVIEW.md","README_RUN_BY_OWNER.md")


def setup(run_tag=None):
    require(run_tag is None or 0<len(run_tag)<=64 and all(
        v.isascii() and (v.isalnum() or v in "_-") for v in run_tag),"invalid output-only tag")
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    output = PACKAGE/"runs"/("stagea0_ft0123"+("_"+run_tag if run_tag else ""))
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def fixed_json(path,value):
    if path.exists():
        require(read_json(path)==value,"immutable metadata changed: "+str(path))
    else:
        json_new(path,value)


def config():
    p = read_json(PACKAGE/"protocol.json")
    require(p["protocol"]==PROTOCOL and p["stagea_seed"]==0 and p["finetune_seeds"]==[0,1,2,3]
        and p["arms"]==["M","S"] and p["top_k"]==3 and p["extra_weight"]==.1
        and p["epochs"]==20 and p["steps_per_epoch"]==75 and p["total_updates"]==1500 and p["batch_size"]==64
        and p["W_detached"] and not p["additional_Top1_loss"] and not p["norm_projection"]
        and not p["gradient_rescaling"] and not p["evaluation"]["TEST_access"],"approved experiment contract changed")
    for name,digest in p["source_pins"].items():
        require(sha(ROOT/name)==digest,"frozen successful dependency changed: "+name)
    c,source,repeat = original_config()
    require(source==p["initialization"],"must initialize the same StageA0 epoch100")
    for key in ("native_lr","head_lr","adapter_lr","betas","weight_decay"):
        require(c[key]==p["training"][key],"original optimizer changed: "+key)
    require(c["eps"]==p["training"]["optimizer_eps"] and c["teacher_weight"]==.05
        and c["teacher_temperature"]==1 and c["concept_weight"]==.1,"original F0/B base loss changed")
    require((ROOT/p["approved_design"]).is_file(),"approved report missing")
    return c,source,repeat,p


def sources(p):
    names = list(p["source_pins"])+[p["approved_design"]]+["multi_competitor_c3t/"+name for name in FILES]
    return {name:sha(ROOT/name) for name in names}


def training_sources(values):
    return {name:digest for name,digest in values.items() if name not in {
        "multi_competitor_c3t/evaluate.py","multi_competitor_c3t/summarize.py",
        "multi_competitor_c3t/STATIC_REVIEW.md","multi_competitor_c3t/README_RUN_BY_OWNER.md"}}


def init_run(output,c,p):
    current = sources(p)
    resolved = dict(original_B=c,multi_competitor=p)
    if (output/"RUN.json").exists():
        old = read_json(output/"RUN.json")
        require(old["training_source_sha256"]==training_sources(current)
            and read_json(output/"resolved_protocol.json")==resolved,"registered training source/config changed")
        return old
    require(all(path.name==".cache" or path.name.startswith("failure_") and path.suffix==".json"
        for path in output.iterdir()),"partial unregistered output preserved; no overwrite")
    json_new(output/"resolved_protocol.json",resolved)
    for name in current:
        path = output/"source_snapshot"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    record = dict(protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[0,1,2,3],independent_StageA_seeds=1,
        source_sha256=current,training_source_sha256=training_sources(current),
        approved_design_sha256=current[p["approved_design"]],TEST_opened=False)
    json_new(output/"RUN.json",record)
    return record


class Guard(OriginalGuard):
    def __init__(self,c,source,output,repeat,p):
        super().__init__(c,source,output,repeat)
        old = ROOT/repeat["output"]
        for name in ("RUN.json","ALL_TRAINING_COMPLETE.json"):
            self.allowed.add((old/name).resolve())
        for record in p["original_D"].values():
            path = ROOT/record["path"]
            self.final.add(path.resolve())
            self.final.add((path.parent/"training_audit.json").resolve())
        for name in p["original_VAL_reference"]["artifact_sha256"]:
            self.final.add((old/p["original_VAL_reference"]["report"]/name).resolve())

    def audit(self,event,args):
        if event=="open" and args and not isinstance(args[0],int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() in {"test.pkl","test.npy","test.npz"} or any(path.is_relative_to(ROOT/name) for name in
                ("pce_sscbm_final_test","pce_sscbm_final_test_results","c3t_final_audit/runs/seed0/test_review")):
                self.deny(path)
        return super().audit(event,args)


def seed_dir(output,seed):
    require(seed in (0,1,2,3),"only fine-tune seeds0-3; StageA always0")
    return output/("finetune_seed"+str(seed))


def baseline_dir(repeat,seed):
    return ROOT/repeat["original_B_run"] if seed==0 else ROOT/repeat["B_seeds"][str(seed)]["directory"]


def seed_inputs(repeat,c,seed):
    import numpy as np
    if seed:
        schedule,receipt,baseline = original_seed_inputs(repeat,c,seed)
        digest = baseline["cache_audit"]["CLS_sha256"]
        require(digest==repeat["seed0_reference_B"]["TRAIN_cache_sha256"],"historical B CLS identity differs")
        return schedule,receipt,{**baseline,"cache_sha256":digest}
    origin,pins = ROOT/repeat["original_B_run"],repeat["seed0_reference_B"]
    for name,key in (("B/training_audit.json","training_audit_sha256"),
        ("B/batch_receipts.csv","batch_receipts_sha256"),("TRAIN_schedule.npz","schedule_sha256")):
        require(sha(origin/name)==pins[key],"original B Seed0 input changed")
    baseline = read_json(origin/"B/training_audit.json")
    receipt = read_json(origin/"TRAIN_schedule_audit.json")
    require(receipt["sha256"]==pins["schedule_sha256"]==baseline["schedule_sha256"]
        and baseline["status"]=="COMPLETE" and baseline["arm"]=="B"
        and baseline["epoch"]==20 and baseline["optimizer_updates"]==1500
        and not baseline["VAL_opened"] and not baseline["TEST_opened"],"wrong B Seed0 endpoint")
    with np.load(origin/"TRAIN_schedule.npz",allow_pickle=False) as data:
        schedule = data["schedule"]
    require(schedule.shape==(20,4796) and schedule.dtype==np.int64,"invalid saved Seed0 schedule")
    for row in schedule:
        np.testing.assert_array_equal(np.sort(row),np.arange(4796))
    return schedule,receipt,baseline


def data_bundle(output,c,source,repeat,p,guard):
    rows,y,L,targets,names = load_train(c,source,guard,output)
    attribute,meta = original_attributes(output,c,source,rows,y,L,targets,repeat)
    cache,cache_audit = existing_inputs(output,c,repeat,rows,y)
    inputs = {seed:seed_inputs(repeat,c,seed) for seed in p["finetune_seeds"]}
    identity = dict(TRAIN_manifest_sha256=sha(output/"TRAIN_manifest.csv"),
        concept_order_sha256=sha(output/"concept_order.json"),attributes_sha256=meta["attributes_sha256"],
        cache_sha256=cache_audit["cache_sha256"],schedule_sha256={str(s):v[1]["sha256"] for s,v in inputs.items()},
        physical_TRAIN=4796,legal_L=600,TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False)
    fixed_json(output/"TRAIN_INPUTS.json",identity)
    return rows,y,L,targets,names,attribute,meta,cache,cache_audit,inputs


def verify_technical(output,p):
    require(not (output/"failure_TECHNICAL_LOCK.json").exists(),
        "prior technical FAIL lock: stop for owner review; no automatic retry/override")
    record = read_json(output/"TECHNICAL_CHECK_COMPLETE.json")
    require(record["status"]=="PASS" and record["protocol"]==PROTOCOL and record["optimizer_updates"]==0
        and not record["VAL_opened"] and not record["TEST_opened"],"technical gate absent/failed")
    require(record["training_source_sha256"]==training_sources(sources(p))
        ==read_json(output/"RUN.json")["training_source_sha256"],"source/config changed after technical check")
    require(record["TRAIN_inputs"]==read_json(output/"TRAIN_INPUTS.json"),"TRAIN inputs changed")
    for name,digest in record["artifact_sha256"].items():
        require(sha(output/name)==digest,"technical artifact changed")
    return record


def completed_arm(output,p,seed,arm,meta):
    directory = seed_dir(output,seed)/arm
    if not directory.exists():
        return None
    require((directory/"training_audit.json").is_file(),"partial arm preserved; no implicit resume/overwrite")
    record = read_json(directory/"training_audit.json")
    require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL and record["stagea_seed"]==0
        and record["finetune_seed"]==seed and record["arm"]==arm and record["epoch"]==20
        and record["optimizer_updates"]==1500 and record["extra_weight"]==.1
        and record["initial_checkpoint_sha256"]==p["initialization"]["checkpoint_sha256"]
        and record["attributes_sha256"]==meta["attributes_sha256"]
        and record["technical_gate_sha256"]==sha(output/"TECHNICAL_CHECK_COMPLETE.json")
        and record["B_matching_batch_rows"]==1500 and not record["VAL_opened"] and not record["TEST_opened"]
        and sha(directory/"model_epoch20.pt")==record["checkpoint_sha256"]
        and sha(directory/"batch_receipts.csv")==record["batch_receipts_sha256"],"completed arm changed")
    return record


def finish_all(output,c,repeat,p):
    meta = read_json(output/"TRAIN_ONLY_PREFLIGHT.json")
    endpoints = {}
    for seed in p["finetune_seeds"]:
        _,_,baseline = seed_inputs(repeat,c,seed)
        records = {arm:completed_arm(output,p,seed,arm,meta) for arm in p["arms"]}
        if any(record is None for record in records.values()):
            return False
        for key in ("initial_state_sha256","adapter_initial_sha256","native_scope_sha256","scope_sha256","trainable_count",
            "adapter_trainable_count","epoch","optimizer_updates","physical_image_exposures","view_exposures",
            "legal_L_BCE_exposures","legal_L_BCE_elements","cache_sha256","schedule_sha256","data_receipts"):
            require(records["M"][key]==records["S"][key]==baseline[key],"base B protocol mismatch: "+key)
        endpoints[str(seed)] = {arm:dict(checkpoint_sha256=r["checkpoint_sha256"],
            training_audit_sha256=sha(seed_dir(output,seed)/arm/"training_audit.json")) for arm,r in records.items()}
    gate = dict(status="ALL_EIGHT_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,stagea_seed=0,
        finetune_seeds=[0,1,2,3],independent_StageA_seeds=1,endpoints=endpoints,
        attributes_sha256=meta["attributes_sha256"],technical_gate_sha256=sha(output/"TECHNICAL_CHECK_COMPLETE.json"),
        original_D_retrained=False,VAL_opened_by_training=False,TEST_opened=False)
    fixed_json(output/"ALL_TRAINING_COMPLETE.json",gate)
    return True

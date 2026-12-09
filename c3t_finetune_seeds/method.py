"""Frozen C3T Seed1-3 wrappers. No algorithm change; all executable work belongs to the owner."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path

from c3t.method import (
    config as seed0_config, Guard as Seed0Guard, attributes as seed0_attributes,
    require, sha, read_json, json_new, csv_new, npz_new, load_train, runtime, environment, rng_sha,
    make_student, assert_frozen, gradient_norms, NATIVE_PREFIXES, flip_mask, load_feature_cache,
    extra_loss, diagnostics, derivative_and_route_gate, magnitude_probe, direction)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-same-stagea0-finetune-seeds123-frozen-v1"
FILES = ("method.py","train.py","evaluate.py","summarize.py","protocol.json",
         "PREFLIGHT_REVIEW.md","README_RUN_BY_OWNER.md")


def setup(run_tag=None):
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    require(not run_tag or len(run_tag)<=64 and all(
        x.isascii() and (x.isalnum() or x in "_-") for x in run_tag),"invalid output-only tag")
    output = PACKAGE/"runs"/("stagea0_ft123"+("_"+run_tag if run_tag else ""))
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def config():
    plan = read_json(PACKAGE/"protocol.json")
    require(plan["protocol"]==PROTOCOL and plan["stagea_seed"]==0
        and plan["finetune_seeds"]==[1,2,3] and plan["arms"]==["C","D"]
        and plan["independent_StageA_seeds"]==1 and plan["extra_weight"]==.1
        and plan["epochs"]==20 and plan["steps_per_epoch"]==75
        and plan["total_updates"]==1500 and plan["batch_size"]==64
        and plan["evaluation"]["TEST_access"] is False
        and plan["summary"]["groups"]==[[1,2,3],[0,1,2,3]]
        and plan["summary"]["sample_std_ddof"]==1,"frozen replication contract changed")
    for name,digest in plan["source_pins"].items():
        require(sha(ROOT/name)==digest,"frozen successful dependency changed: "+name)
    c,source,original_plan = seed0_config()
    require(source==plan["initialization"] and all(plan[key]==original_plan[key]
        for key in ("C","D","extra_weight","epochs","steps_per_epoch","total_updates",
                    "attribute_policy","supervision","normalization","norm_policy","rival")),
        "Seed0 C3T algorithm or initialization changed")
    # Historical B driver used the P1 config object even for B; check every B-consumed field.
    for name,digest in plan["TRAIN_reference_pins"].items():
        require(sha(ROOT/name)==digest,"historical B TRAIN receipt changed: "+name)
    previous = read_json(ROOT/plan["paired_B_run"]/"resolved_protocol.json")
    require(previous["plan"]["protocol"]==plan["paired_B_protocol"]
        and previous["plan"]["stagea_seed"]==0 and previous["plan"]["finetune_seeds"]==[1,2,3],
        "wrong historical fine-tuning experiment")
    for key in plan["consumed_training_config_keys"]:
        require(previous["original_B"][key]==previous["original_P1"][key]==c[key],
            "historical B training field not identical: "+key)
    return c,source,plan


def sources(plan):
    return {name:sha(ROOT/name) for name in list(plan["source_pins"])+
            ["c3t_finetune_seeds/"+name for name in FILES]}


def training_sources(mapping):
    return {k:v for k,v in mapping.items() if k not in {
        "c3t_finetune_seeds/evaluate.py","c3t_finetune_seeds/summarize.py",
        "c3t_finetune_seeds/README_RUN_BY_OWNER.md","c3t_finetune_seeds/PREFLIGHT_REVIEW.md"}}


def init_run(output,c,plan):
    current = sources(plan)
    resolved = dict(original_B=c,replication=plan)
    if (output/"RUN.json").exists():
        old = read_json(output/"RUN.json")
        require(old["training_source_sha256"]==training_sources(current)
            and read_json(output/"resolved_protocol.json")==resolved,"registered training source/config changed")
        return old
    require(all(p.name==".cache" or p.is_file() and p.name.startswith("failure_") and p.suffix==".json"
                for p in output.iterdir()),"unregistered partial output; use a fresh output-only run tag")
    json_new(output/"resolved_protocol.json",resolved)
    for name in current:
        destination = output/"source_snapshot"/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    record = dict(protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[1,2,3],independent_StageA_seeds=1,
        source_sha256=current,training_source_sha256=training_sources(current),TEST_opened=False)
    json_new(output/"RUN.json",record)
    return record


class Guard(Seed0Guard):
    def __init__(self,c,source,output,plan):
        super().__init__(c,source,output,{"reference_B":{"run":plan["original_B_run"]}})
        self.allowed.update((ROOT/name).resolve() for name in plan["TRAIN_reference_pins"])
        old = ROOT/plan["historical_C3T_run"]
        for name in ("TRAIN_L_attributes.npz","TRAIN_ONLY_PREFLIGHT.json","TRAIN_manifest.csv","concept_order.json"):
            self.allowed.add((old/name).resolve())
        self.final.update((ROOT/name).resolve() for name in plan["final_reference_pins"])
        for name in ("RUN.json","C/model_epoch20.pt","D/model_epoch20.pt",
            "C/training_audit.json","D/training_audit.json","C/epoch_curves.csv","D/epoch_curves.csv","ALL_TRAINING_COMPLETE.json",
            "FINAL_EVALUATION_COMPLETE.json","evaluation/VAL_predictions.npz","evaluation/metrics.csv",
            "evaluation/VAL_context_direction_norm_summary.csv","evaluation/audit.json"):
            self.final.add((old/name).resolve())
        origin = ROOT/plan["paired_B_run"]
        self.final.add((origin/"evaluation/VAL_predictions.npz").resolve())

    def audit(self,event,args):
        if event=="open" and args and not isinstance(args[0],int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() in {"test.pkl","test.npz","test.npy"} or any(
                path.is_relative_to(ROOT/name) for name in ("pce_sscbm_final_test","pce_sscbm_final_test_results")):
                self.deny(path)
        return super().audit(event,args)


def seed_dir(output,seed):
    require(seed in (1,2,3),"only fine-tuning seeds1,2,3; StageA always0")
    return output/("finetune_seed"+str(seed))


def reference_dir(plan,seed):
    return ROOT/plan["B_seeds"][str(seed)]["directory"]


def existing_inputs(output,c,plan,rows,labels):
    origin = ROOT/plan["original_B_run"]
    require(sha(output/"TRAIN_manifest.csv")==sha(origin/"TRAIN_manifest.csv")
        ==plan["seed0_attribute_record"]["TRAIN_manifest_sha256"]
        and sha(output/"concept_order.json")==plan["seed0_attribute_record"]["concept_order_sha256"],
        "TRAIN identity/order or 112-slot map changed")
    cache,audit = load_feature_cache(origin,c,rows,labels)
    require(audit["cache_sha256"]==plan["seed0_reference_B"]["TRAIN_cache_sha256"],
        "not the shared authenticated original/flipped TRAIN CLS cache")
    return cache,audit


def seed_inputs(plan,c,seed):
    import numpy as np
    pins = plan["B_seeds"][str(seed)]
    directory = reference_dir(plan,seed)
    for name,key in (("B/training_audit.json","training_audit_sha256"),
        ("B/batch_receipts.csv","batch_receipts_sha256"),("TRAIN_schedule.npz","schedule_sha256"),
        ("schedule_audit.json","schedule_audit_sha256")):
        require(sha(directory/name)==pins[key],"same-seed B reference changed: "+name)
    baseline = read_json(directory/"B/training_audit.json")
    receipt = read_json(directory/"schedule_audit.json")
    require(baseline["status"]=="COMPLETE" and baseline["protocol"]==plan["paired_B_protocol"]
        and baseline["stagea_seed"]==0 and baseline["finetune_seed"]==seed and baseline["arm"]=="B"
        and baseline["epoch"]==20 and baseline["optimizer_updates"]==1500
        and baseline["initial_checkpoint_sha256"]==plan["initialization"]["checkpoint_sha256"]
        and baseline["additional_losses"]==[] and not baseline["VAL_opened"] and not baseline["TEST_opened"]
        and baseline["TRAIN_U_concept_GT_used"]==0
        and baseline["cache_audit"]["CLS_sha256"]==plan["seed0_reference_B"]["TRAIN_cache_sha256"],
        "historical B is not the matching frozen epoch20 run")
    for key in ("initial_state_sha256","adapter_initial_sha256","native_scope_sha256","scope_sha256"):
        require(baseline[key]==pins[key],"historical B initialization/scope changed: "+key)
    require(receipt["stagea_seed"]==0 and receipt["finetune_seed"]==seed
        and receipt["sha256"]==pins["schedule_sha256"]==baseline["schedule_sha256"]
        and receipt["effective_schedule_seed"]==pins["effective_schedule_seed"]==c["schedule_seed_offset"]+seed,
        "wrong historical B schedule/seed")
    with np.load(directory/"TRAIN_schedule.npz",allow_pickle=False) as data:
        schedule = data["schedule"]
    require(schedule.shape==(20,4796) and schedule.dtype==np.int64,"invalid saved B schedule")
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order),np.arange(4796))
    return schedule,receipt,baseline


def attributes(output,c,source,rows,labels,legal,targets,plan):
    import numpy as np
    arrays,meta = seed0_attributes(output,c,source,rows,labels,legal,targets)
    old = plan["seed0_attribute_record"]
    require({k:v for k,v in meta.items() if k!="attributes_sha256"}==
            {k:v for k,v in old.items() if k!="attributes_sha256"},"Seed0 TRAIN-L definition changed")
    oldpath = ROOT/plan["historical_C3T_run"]/"TRAIN_L_attributes.npz"
    require(sha(oldpath)==old["attributes_sha256"],"Seed0 attribute artifact changed")
    with np.load(oldpath,allow_pickle=False) as data:
        for key in ("states","reliable"):
            np.testing.assert_array_equal(arrays[key],data[key])
    identity = dict(status="PASS_EXACT_ARRAY_IDENTITY",protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[1,2,3],
        seed0_attributes_sha256=old["attributes_sha256"],current_attributes_sha256=meta["attributes_sha256"],
        comparison="exact states/reliable arrays plus TRAIN-L target/order/provenance identity; NPZ bytes need not be identical",
        identical_across_all_C_D_seeds=True,TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False)
    path = output/"FROZEN_TRAIN_L_IDENTITY.json"
    if path.exists():
        require(read_json(path)==identity,"attribute replay identity changed")
    else:
        json_new(path,identity)
    return arrays,meta


def completed_arm(output,c,plan,seed,arm,cache_sha,schedule_sha,attribute_sha):
    directory = seed_dir(output,seed)/arm
    if not directory.exists():
        return None
    require((directory/"training_audit.json").is_file(),"partial arm preserved; no resume/overwrite: "+str(directory))
    record = read_json(directory/"training_audit.json")
    require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL and record["arm"]==arm
        and record["stagea_seed"]==0 and record["finetune_seed"]==seed
        and record["epoch"]==20 and record["optimizer_updates"]==1500
        and record["cache_sha256"]==cache_sha and record["schedule_sha256"]==schedule_sha
        and record["attributes_sha256"]==attribute_sha and record["additional_losses"]==[plan[arm]]
        and record["B_matching_batch_rows"]==1500 and record["extra_weight"]==.1
        and record["initial_checkpoint_sha256"]==c["seed_sources"]["0"]["checkpoint_sha256"]
        and sha(directory/"model_epoch20.pt")==record["checkpoint_sha256"]
        and sha(directory/"batch_receipts.csv")==record["batch_receipts_sha256"],
        "completed arm identity/budget/pairing changed")
    return record


def finish_all(output,c,plan):
    meta = read_json(output/"TRAIN_ONLY_PREFLIGHT.json")
    endpoints = {}
    for seed in plan["finetune_seeds"]:
        _,schedule,baseline = seed_inputs(plan,c,seed)
        audits = [completed_arm(output,c,plan,seed,arm,plan["seed0_reference_B"]["TRAIN_cache_sha256"],
                  schedule["sha256"],meta["attributes_sha256"]) for arm in plan["arms"]]
        if any(record is None for record in audits):
            return False
        for key in ("initial_state_sha256","adapter_initial_sha256","native_scope_sha256","scope_sha256",
            "trainable_count","adapter_trainable_count","epoch","optimizer_updates",
            "physical_image_exposures","view_exposures","legal_L_BCE_exposures","legal_L_BCE_elements",
            "schedule_sha256","data_receipts"):
            require(audits[0][key]==audits[1][key]==baseline[key],"same-seed B/C/D base contract mismatch: "+key)
        require(baseline["cache_audit"]["CLS_sha256"]==audits[0]["cache_sha256"]==audits[1]["cache_sha256"],
            "B/C/D DINO view cache differs")
        endpoints[str(seed)] = {arm:dict(checkpoint_sha256=record["checkpoint_sha256"],
            training_audit_sha256=sha(seed_dir(output,seed)/arm/"training_audit.json"),
            batch_receipts_sha256=record["batch_receipts_sha256"]) for arm,record in zip(plan["arms"],audits)}
    gate = dict(status="ALL_SIX_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[1,2,3],
        independent_StageA_seeds=1,endpoints=endpoints,attributes_sha256=meta["attributes_sha256"],
        B_retrained=False,VAL_opened_by_training=False,TEST_opened=False)
    path = output/"ALL_TRAINING_COMPLETE.json"
    if path.exists():
        require(read_json(path)==gate,"completion gate changed")
    else:
        json_new(path,gate)
    return True

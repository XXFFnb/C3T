"""Matched B/P1 fine-tuning repeats under ONE immutable StageA seed0. Owner execution only."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path

from pce_sscbm.method import (sha,read_json,json_new,csv_new,npz_new,load_train,runtime,environment,rng_sha,
    NATIVE_PREFIXES,Guard as OriginalGuard,flip_mask,patch_batch,load_patch_cache,
    make_student as make_P1,assert_frozen as assert_P1,gradient_norms as gradients_P1)
from dino_sscbe.method import (config as B_config,make_student as make_B,assert_frozen as assert_B,
    gradient_norms as gradients_B,load_feature_cache as load_CLS)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
OUTPUT = PACKAGE/"runs/stagea0_ft123"
B_RUN = ROOT/"dino_sscbe/runs/seed0"
PCE_RUN = ROOT/"pce_sscbm/runs/seed0"
PROTOCOL = "bp1-same-stagea0-finetune-seeds123-fixed-v1"
FILES = ("method.py","train.py","evaluate.py","summarize.py","protocol.json","README_RUN_BY_OWNER.md")


def require(condition,message):
    if not bool(condition):
        raise RuntimeError("B/P1 FT REPEAT STOP: "+message)


def setup():
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = OUTPUT/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return OUTPUT


def config():
    from pce_sscbm.method import config as P1_config
    plan = read_json(PACKAGE/"protocol.json")
    require(plan["protocol"] == PROTOCOL and plan["stagea_seed"] == 0 and plan["finetune_seeds"] == [1,2,3]
        and plan["arms"] == ["B","P1"] and not plan["stagea_independence"] and not plan["TEST_access"]
        and plan["epochs"] == 20 and plan["total_optimizer_updates_per_arm"] == 1500
        and plan["steps_per_epoch"] == 75 and plan["batch_size"] == 64,"fixed seeds/budget changed")
    require(plan["schedule"] == "numpy.RandomState(original_schedule_seed_offset + finetune_seed),20 full permutations; private RNG"
        and plan["summary"]["sample_std_ddof"] == 1 and plan["summary"]["groups"] == [[1,2,3],[0,1,2,3]]
        and not plan["summary"]["select_best_seed"],"fixed seed mapping/summary changed")
    for name,digest in plan["original_source_pins"].items():
        require(sha(ROOT/name) == digest,"successful original source changed: "+name)
    b,source_b = B_config()
    c,source = P1_config()
    require(source == source_b == plan["initial_checkpoint"] and source["checkpoint_sha256"] ==
        "84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c","must use original clean StageA SEED0")
    # Both original immutable configs are validated by their own authenticated loaders.
    return plan,b,c,source


def sources(plan):
    return {name:sha(ROOT/name) for name in list(plan["original_source_pins"])+["bp1_finetune_seeds/"+f for f in FILES]}


def training_sources(values):
    return {k:v for k,v in values.items() if k not in {"bp1_finetune_seeds/evaluate.py","bp1_finetune_seeds/summarize.py","bp1_finetune_seeds/README_RUN_BY_OWNER.md"}}


def init_run(output,plan,b,c):
    current = sources(plan)
    resolved = dict(plan=plan,original_B=b,original_P1=c)
    if (output/"RUN.json").exists():
        saved = read_json(output/"RUN.json")
        require(saved["training_source_sha256"] == training_sources(current)
            and read_json(output/"resolved_protocol.json") == resolved,"frozen training source/config changed")
        return saved
    require(all(p.name==".cache" or p.name.startswith("failure_") and p.suffix==".json" for p in output.iterdir()),
        "unregistered partial output cannot be overwritten")
    json_new(output/"resolved_protocol.json",resolved)
    for name in current:
        target = output/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    saved = dict(protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[1,2,3],source_sha256=current,
        training_source_sha256=training_sources(current),TEST_not_reopened=True,independent_StageA_seeds=1)
    json_new(output/"RUN.json",saved)
    return saved


class Guard(OriginalGuard):
    def __init__(self,c,source,output,plan):
        super().__init__(c,source,output)
        for name in ("RUN.json","TRAIN_manifest.csv","patch_cache/cache_audit.json","patch_cache/image_identity.npz",
                     "patch_cache/primary.npy","patch_cache/flipped.npy"):
            self.allowed.add((PCE_RUN/name).resolve())
        for key in ("metrics","paired","audit"):
            self.final.add((ROOT/plan["historical_VAL_seed0"][key]).resolve())
    def audit(self,event,args):
        if event == "open" and args and not isinstance(args[0],int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() == "test.pkl" or path.is_relative_to(ROOT/"pce_sscbm_final_test"):
                self.deny(path)
        return super().audit(event,args)


def load_caches(output,plan,c,rows,labels):
    require(sha(output/"TRAIN_manifest.csv") == sha(B_RUN/"TRAIN_manifest.csv"),"same StageA0 TRAIN identity required")
    cls,cls_audit = load_CLS(B_RUN,c,rows,labels)
    require(cls_audit["cache_sha256"] == plan["cache"]["CLS_sha256"],"original TRAIN CLS changed")
    patches,patch_audit = load_patch_cache(PCE_RUN,c,rows)
    require(sha(PCE_RUN/"patch_cache/cache_audit.json") == plan["cache"]["patch_audit_sha256"],"original real Patch cache changed")
    audit = dict(CLS_sha256=cls_audit["cache_sha256"],patch_audit_sha256=plan["cache"]["patch_audit_sha256"],
        patch_files_sha256=patch_audit["files_sha256"],environment=cls_audit["environment"],
        patch_environment=patch_audit["environment"],shared_TRAIN_cache_reused=True,new_DINO_forwards=0,
        manifests_identical=True,TEST_opened=False)
    path = output/"BORROWED_TRAIN_CACHES.json"
    if path.exists():
        require(read_json(path)==audit,"cache identity receipt changed")
    else:
        json_new(path,audit)
    return dict(**cls,patches=patches),audit


def seed_dir(output,seed):
    require(seed in (1,2,3),"only predeclared fine-tuning seeds1,2,3")
    return output/("finetune_seed"+str(seed))


def schedule_plan(output,c,seed):
    import numpy as np
    directory = seed_dir(output,seed)
    directory.mkdir(exist_ok=True)
    path = directory/"TRAIN_schedule.npz"
    receipt = directory/"schedule_audit.json"
    effective = c["schedule_seed_offset"]+seed
    if receipt.exists():
        audit = read_json(receipt)
        require(sha(path)==audit["sha256"] and audit["effective_schedule_seed"]==effective,"fixed schedule changed")
        with np.load(path,allow_pickle=False) as data:
            values = data["schedule"]
    else:
        require(not path.exists(),"partial schedule without receipt")
        rng = np.random.RandomState(effective)
        values = np.stack([rng.permutation(4796) for _ in range(20)]).astype(np.int64)
        npz_new(path,schedule=values)
        audit = dict(sha256=sha(path),stagea_seed=0,finetune_seed=seed,effective_schedule_seed=effective,
            schedule_seed_offset=c["schedule_seed_offset"],epochs=20,images_per_epoch=4796,steps_per_epoch=75,
            sampling="unchanged_F0_full_permutation_no_replacement_no_drop_last",shared_by_B_and_P1=True)
        json_new(receipt,audit)
    require(values.shape==(20,4796) and all(np.array_equal(np.sort(row),np.arange(4796)) for row in values),
        "incomplete per-epoch TRAIN order")
    return values,audit


def make_student(c,source,arm,device):
    # Architecture initialization seed is ALWAYS StageA0. Global fine-tune RNG is set by the caller.
    if arm == "B":
        original_b = read_json(ROOT/"dino_sscbe/protocol.json")
        return make_B(original_b,source,"B",device)
    require(arm=="P1","only original B and P1")
    return make_P1(c,source,"P1",device)


def assert_frozen(model,arm,inference=False):
    return assert_B(model,inference=inference) if arm=="B" else assert_P1(model,inference=inference)


def gradient_norms(named,arm):
    values = gradients_B(named) if arm=="B" else gradients_P1(named)
    if arm=="B":
        values.update(early_linear=values["adapter_linear"],local_linear=0.,local_weight=0.,local_bias=0.,query=0.)
    return values


def parameter_report(model,arm):
    local = sum(p.numel() for p in model.local.parameters()) if arm=="P1" else 0
    return dict(arm=arm,original_core_total=sum(p.numel() for p in model.core.parameters()),
        native_trainable=sum(p.numel() for p in model.core.parameters() if p.requires_grad),
        early_CLS_adapter=sum(p.numel() for p in model.adapter.parameters()),local_map_parameters=local,
        queries=0,total_student_parameters=sum(p.numel() for p in model.parameters()),
        total_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        stagea_seed=0,not_an_independent_StageA_seed=True)


def completed_arm(output,plan,seed,arm,cache_audit,schedule_audit):
    directory = seed_dir(output,seed)/arm
    if not directory.exists():
        return None
    require((directory/"training_audit.json").exists(),"partial arm is preserved, not silently resumed/overwritten")
    audit = read_json(directory/"training_audit.json")
    require(audit["status"]=="COMPLETE" and audit["protocol"]==PROTOCOL and audit["stagea_seed"]==0
        and audit["finetune_seed"]==seed and audit["arm"]==arm and audit["epoch"]==20
        and audit["optimizer_updates"]==1500 and audit["cache_audit"]==cache_audit
        and audit["schedule_sha256"]==schedule_audit["sha256"]
        and audit["initial_checkpoint_sha256"]==plan["initial_checkpoint"]["checkpoint_sha256"]
        and sha(directory/"model_epoch20.pt")==audit["checkpoint_sha256"]
        and sha(directory/"batch_receipts.csv")==audit["batch_receipts_sha256"],"completed endpoint changed")
    return audit


def finish_all(output,plan,c,cache_audit):
    import csv
    all_audits = {}
    matching = ("epoch","step","global_step","images","L_images","indices_sha256","view_seeds_sha256",
        "primary_pixels_sha256","secondary_pixels_sha256","flip_mask_sha256","DINO_actual_two_view_features_sha256",
        "rng_before_sha256","rng_after_sha256")
    for seed in (1,2,3):
        _,schedule = schedule_plan(output,c,seed)
        audits = {arm:completed_arm(output,plan,seed,arm,cache_audit,schedule) for arm in ("B","P1")}
        if any(a is None for a in audits.values()):
            return False
        for key in ("initial_state_sha256","adapter_initial_sha256","native_scope_sha256","physical_image_exposures",
            "view_exposures","legal_L_BCE_exposures","legal_L_BCE_elements","data_receipts","cache_audit","schedule_sha256"):
            require(audits["B"][key]==audits["P1"][key],"same-seed B/P1 budget/init mismatch: "+key)
        with (seed_dir(output,seed)/"B/batch_receipts.csv").open(newline="",encoding="utf-8") as left, (seed_dir(output,seed)/"P1/batch_receipts.csv").open(newline="",encoding="utf-8") as right:
            one,two = csv.DictReader(left),csv.DictReader(right)
            count = 0
            for a,b in zip(one,two):
                require(all(a[k]==b[k] for k in matching),"same-seed actual image/view/CLS/RNG mismatch")
                count += 1
            require(count==1500 and next(one,None) is None and next(two,None) is None,"paired batch count mismatch")
        all_audits[str(seed)] = {arm:dict(checkpoint_sha256=audit["checkpoint_sha256"],
            training_audit_sha256=sha(seed_dir(output,seed)/arm/"training_audit.json")) for arm,audit in audits.items()}
    marker = dict(status="ALL_SIX_FIXED_EPOCH20_COMPLETE",protocol=PROTOCOL,stagea_seed=0,finetune_seeds=[1,2,3],
        endpoints=all_audits,each_seed_B_P1_actual_inputs_rng_and_budget_matched=True,
        independent_StageA_seeds=1,VAL_opened_by_training=False,TEST_opened=False)
    path = output/"ALL_TRAINING_COMPLETE.json"
    if path.exists():
        require(read_json(path)==marker,"six-endpoint completion marker changed")
    else:
        json_new(path,marker)
    return True

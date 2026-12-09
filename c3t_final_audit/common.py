"""Frozen-model final audits. Read/edit only by assistant; every program is run by the owner."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-seed0-fixed-test-review-and-val-dnorm-v1"
FILES = ("common.py","evaluate_test.py","norm_match.py","report.py","protocol.json",
         "STATIC_REVIEW.md","README_RUN_BY_OWNER.md")


def require(condition,message):
    if not bool(condition):
        raise RuntimeError("C3T FINAL AUDIT STOP: "+message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def json_new(path,value):
    with Path(path).open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")


def fixed_json(path,value):
    if Path(path).exists():
        require(read_json(path)==value,"fixed metadata changed: "+str(path))
    else:
        json_new(path,value)


def csv_new(path,rows,fields=None):
    rows = iter(rows)
    first = next(rows,None)
    with Path(path).open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or (list(first) if first else ["status"]))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
            writer.writerows(rows)


def npz_new(path,**values):
    import numpy as np
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream,**values)


def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def setup(task,run_tag=None):
    require(task in ("test_review","val_norm_match"),"only the two frozen tasks are allowed")
    require(not run_tag or task=="val_norm_match","output run tags are VAL-only; TEST output is immutable")
    require(run_tag is None or 0<len(run_tag)<=64 and all(
        x.isascii() and (x.isalnum() or x in "_-") for x in run_tag),"invalid output-only VAL run tag")
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    output = PACKAGE/"runs/seed0"/(task+("_"+run_tag if run_tag else ""))
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                         ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def plan():
    p = read_json(PACKAGE/"protocol.json")
    require(p["protocol"]==PROTOCOL and p["stagea_seed"]==p["finetune_seed"]==0
        and p["tasks"]==["fixed_TEST_review","VAL_d_norm_matching"] and set(p["models"])=={"B","D"}
        and p["epoch"]==20 and p["optimizer_updates_in_checkpoints"]==1500
        and p["new_optimizer_updates"]==0 and p["C3T_loss_weight_frozen"]==.1
        and p["norm"]["eps"]==1e-12 and p["norm"]["TEST_access"] is False
        and p["norm"]["conditions"]==["B_NATIVE","D_NATIVE","D_DNORM_TO_B","B_DNORM_TO_D"]
        and p["inference"]==dict(batch_size=64,num_workers=0,shuffle=False,AMP=False,
            concept_threshold=.5,GT_in_model_inputs=False)
        and p["test"]["historical_project_TEST_exposure"]
        and not p["test"]["pristine_blind_TEST_claim_allowed"]
        and p["test"]["identical_order_required"] and not p["test"]["ID_reordering_or_intersection_allowed"],
        "frozen model/diagnostic protocol changed")
    return p


class Guard:
    """Separate TEST, VAL-only and saved-output-only access. No network or external writes."""
    def __init__(self,p,output,task,export_only=False):
        self.output,self.task,self.events = output.resolve(),task,[]
        self.phase = "SAVED_OUTPUTS_ONLY" if export_only else "PRE_TEST" if task=="test_review" else "PRE_VAL"
        self.export_only = export_only
        self.image_root = (ROOT/"data/CUB_200_2011/images").resolve()
        self.images,self.train_images = set(),set()
        self.allowed = {(ROOT/name).resolve() for name in list(p["base_source_pins"])+list(p["base_metadata_pins"])}
        base_metadata = (
            "c3t/runs/seed0/RUN.json","c3t/runs/seed0/ALL_TRAINING_COMPLETE.json",
            "dino_sscbe/runs/seed0/B/training_audit.json","dino_sscbe/runs/seed0/student_environment.json",
            "dino_sscbe/runs/seed0/TRAIN_manifest.csv",
            "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt")
        self.allowed.update((ROOT/name).resolve() for name in base_metadata)
        self.allowed.update((ROOT/v["path"]).resolve() for v in list(p["models"].values())+[p["C0"]])
        self.allowed.add((ROOT/p["train_manifest"]).resolve())
        if task=="val_norm_match":
            self.allowed.add((ROOT/p["norm"]["image_identity_reference"]["path"]).resolve())
        self.test_paths = {(ROOT/p["test"]["loader_config"]["TEST_pickle"]).resolve()}
        self.test_paths.update((ROOT/name).resolve() for name in p["test"]["loader_config"]["official_registry_paths"])
        self.test_paths.update((ROOT/name).resolve() for name in p["test"]["after_access_pins"])
        self.val_paths = {(ROOT/p["norm"]["cached_VAL_CLS"]).resolve()}
        self.val_paths.update((ROOT/name).resolve() for name in p["norm"]["reference_pins"])
        # Original native data loader opens only this VAL pickle after PRE_VAL -> EVALUATION_ONLY.
        self.val_paths.add((ROOT/"data/CUB_200_2011/class_attr_data_10/val.pkl").resolve())
        if task=="test_review":
            self.allowed.update((ROOT/name).resolve() for name in p["test"]["before_access_pins"])
            self.allowed.update((ROOT/name).resolve() for name in p["test"]["source_pins"])
            loader = p["test"]["loader_config"]
            self.allowed.update((ROOT/loader[name]).resolve() for name in ("VAL_identity_csv","VAL_identity_npz"))
            self.allowed.add((ROOT/loader["PCE_run"]/"concept_order.json").resolve())
            for name in (
                "dino_sscbe/runs/seed0/TRAIN_DINO_views.npz","dino_sscbe/runs/seed0/TRAIN_DINO_cache_audit.json",
                "rced/runs/seed0/TRAIN_manifest.csv","rced/runs/seed0/teacher/TRAIN_features.npz",
                "rced/runs/seed0/teacher/train_features_audit.json",
                "rced/runs/seed0/teacher/assets/official_identity.json",
                "rced/runs/seed0/teacher/assets/dinov2_vitb14_pretrain.pth"):
                self.allowed.add((ROOT/name).resolve())
            identity = read_json(ROOT/"rced/runs/seed0/teacher/assets/official_identity.json")
            repo = (ROOT/"rced/runs/seed0/teacher/assets/repo").resolve()
            for name in identity["source_sha256"]:
                path = (repo/name).resolve()
                require(path.is_relative_to(repo),"official DINO source path escapes certified repo")
                self.allowed.add(path)
        sys.addaudithook(self.audit)

    def deny(self,path):
        self.events.append(str(path))
        raise PermissionError("C3T final audit unregistered access: "+str(path))

    def audit(self,event,args):
        if event in {"socket.connect","socket.getaddrinfo"}:
            raise PermissionError("frozen final audit forbids network/download/fallback")
        if event!="open" or not args or isinstance(args[0],int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode,flags = args[1:3]
        writing = isinstance(mode,str) and any(k in mode for k in "wax+")
        writing = writing or isinstance(flags,int) and bool(flags & (
            os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            if path!=Path(os.devnull) and not path.is_relative_to(self.output):
                self.deny(path)
            return
        if path.is_relative_to(self.output):
            return
        # VAL-only executable must not touch even historical TEST prediction containers.
        if self.task=="val_norm_match" and (
            path in self.test_paths or path.is_relative_to(ROOT/"pce_sscbm_final_test/runs")
            or path.is_relative_to(PACKAGE/"runs/seed0/test_review")
            or path.name.lower() in {"test.pkl","test.npz","test.npy"}):
            self.deny(path)
        if self.export_only:
            if path.is_relative_to(self.image_root) or path in self.test_paths or path in self.val_paths:
                self.deny(path)
        if path in self.test_paths:
            if self.task!="test_review" or self.phase!="TEST_FINAL":
                self.deny(path)
            return
        if path in self.allowed:
            return
        if path in self.val_paths:
            if self.task!="val_norm_match" or self.phase!="EVALUATION_ONLY":
                self.deny(path)
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images or self.task=="val_norm_match" and path in self.train_images:
                self.deny(path)
            return
        if path.is_relative_to(ROOT):
            if path.suffix.lower() in {".py",".pyc",".so",".yaml",".yml"}:
                return
            if path.is_relative_to(ROOT/"data") or "runs" in path.relative_to(ROOT).parts or path.suffix.lower() in {
                ".pt",".pth",".pkl",".npz",".npy"}:
                self.deny(path)

    def clean(self):
        require(not self.events,"a prohibited file access was attempted")


def config(p,task):
    from c3t.method import config as frozen_seed0_config
    for name,digest in {**p["base_source_pins"],**p["base_metadata_pins"]}.items():
        require(sha(ROOT/name)==digest,"frozen successful dependency changed: "+name)
    c,source,c3t_plan = frozen_seed0_config()
    require(source["checkpoint_sha256"]==p["C0"]["sha256"] and c3t_plan["extra_weight"]==.1
        and read_json(ROOT/"c3t/runs/seed0/ALL_TRAINING_COMPLETE.json")==p["C3T_gate"],
        "C3T algorithm/initialization/gate changed")
    for record in p["models"].values():
        require(sha(ROOT/record["path"])==record["sha256"],"fixed checkpoint missing/changed")
    if task=="val_norm_match":
        identity = p["norm"]["image_identity_reference"]
        require(c["image_reference"]==identity["path"]
            and sha(ROOT/identity["path"])==identity["sha256"],"certified image identity reference changed")
    if task=="test_review":
        for name,digest in {**p["test"]["source_pins"],**p["test"]["before_access_pins"]}.items():
            require(sha(ROOT/name)==digest,"historical TEST protocol/receipt changed: "+name)
    return c,source,c3t_plan


def freeze(output,p,task):
    inputs = dict(p["base_source_pins"])
    if task=="test_review":
        inputs.update(p["test"]["source_pins"])
    inputs.update({"c3t_final_audit/"+name:sha(PACKAGE/name) for name in FILES})
    for name,digest in inputs.items():
        require(sha(ROOT/name)==digest,"source changed before fixed evaluation")
        target = output/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            require(sha(target)==digest,"source snapshot changed")
        else:
            with target.open("xb") as stream:
                stream.write((ROOT/name).read_bytes())
    record = dict(protocol=PROTOCOL,task=task,plan=p,source_sha256=inputs,checkpoints=p["models"],
        new_optimizer_updates=0,TEST_opened=False,
        historical_project_TEST_exposure=True,pristine_blind_TEST_claim_allowed=False)
    if task=="val_norm_match":
        record["actual_output_directory"] = output.relative_to(ROOT).as_posix()
    fixed_json(output/"FROZEN_PROTOCOL.json",record)
    return record


def check_sources(record):
    require(all(sha(ROOT/name)==digest for name,digest in record["source_sha256"].items()),
        "frozen sources changed during evaluation")


def load_students(c,source,c3t_plan,p,device):
    import torch
    from c3t.evaluate import load_final
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import state_sha
    from clean_baseline.sscbm import CleanSSCBM
    temporary,original = restore_clean(c,source,0,device)
    del temporary
    models,identities = {},{}
    for name in ("B","D"):
        model,packed,info = load_final(name,ROOT/"c3t/runs/seed0",c,source,c3t_plan,p["C3T_gate"],original,device)
        require(isinstance(model.core,CleanSSCBM) and model.core.c2y_model[0].weight.shape==(200,3584)
            and model.core.pre_concept_model.fc.weight.shape==(1000,512)
            and model.core.emb_size==32 and len(model.core.concept_context_generators)==112,
            "not native clean SSCBM architecture")
        require(info["sha256"]==p["models"][name]["sha256"]
            and state_sha(model.state_dict())==p["models"][name]["state_sha256"],"wrong final full-state identity")
        require(not model.training and all(not v.requires_grad and v.grad is None for v in model.parameters())
            and all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),
            "weights or BN not frozen")
        models[name] = model
        identities[name] = dict(**info,full_state_sha256=state_sha(model.state_dict()),trainable_parameters=0,
            native_head_shape=[200,3584],native_slots=[112,32],GT_in_model_inputs=False)
        del packed
    return models,identities


def native_gate(model,values):
    import torch
    require(values["p"].shape[1:]==(112,) and values["positive"].shape[1:]==(112,32)
        and values["negative"].shape==values["positive"].shape and values["z"].shape[1:]==(112,32)
        and values["logits"].shape[1:]==(200,),"native tensor layout changed")
    require(all(torch.isfinite(values[k]).all() and not values[k].requires_grad
        for k in ("p","positive","negative","z","logits")),"nonfinite or trainable diagnostic output")
    z = model.core.compute_concept_embedding(values["positive"],values["negative"],values["p"])
    torch.testing.assert_close(z,values["z"],atol=0,rtol=0)
    rebuilt = model.core.c2y_model(z.flatten(1))
    torch.testing.assert_close(rebuilt,values["logits"],atol=0,rtol=0)


def unchanged(models,before):
    from concept_consistent_reweight.audit import state_sha
    import torch
    for name,model in models.items():
        require(state_sha(model.state_dict())==before[name]
            and all(not p.requires_grad and p.grad is None for p in model.parameters())
            and all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),
            "frozen weights or BN changed")


def metric_record(labels,values,truth):
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics
    task,_,_ = task_metrics(labels,values["logits"])
    concept,_ = concept_metrics(values["p"],truth)
    return dict(**{k:v for k,v in task.items() if k!="worst_class_ids"},
        ClassLevel_concept_accuracy=concept["accuracy"],ClassLevel_concept_macro_F1=concept["macro_F1"])


def assert_metrics(actual,expected):
    for key,value in expected.items():
        require(abs(actual[key]-value)<1e-14,"fixed historical metric not reproduced: "+key)


def completed(output):
    path = output/"PREDICTIONS_COMPLETE.json"
    if not path.exists():
        return False
    record = read_json(path)
    require(record["status"]=="COMPLETE" and record["protocol"]==PROTOCOL,"bad saved completion marker")
    require(all(sha(output/name)==digest for name,digest in record["artifact_sha256"].items()),
        "saved diagnostic artifacts changed")
    return True


def artifact_hashes(output):
    return {path.name:sha(path) for path in output.iterdir() if path.is_file()
        and path.name not in {"PREDICTIONS_COMPLETE.json","REPORT_COMPLETE.json"} and not path.name.startswith("failure_")}

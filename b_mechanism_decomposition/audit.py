"""Owner-only frozen DINO-Adapter B mechanism decomposition on original CUB VAL1198."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import os
from pathlib import Path
import pickle
import time
import traceback

from rced.method import sha,read_json,json_new,csv_new,npz_new
from .decomposition import symmetric,fixed_rival_concept_terms,proxy_concept_analysis,contribution_summary

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
FILES = ("audit.py","decomposition.py","protocol.json","REPORT_TEMPLATE.md","README_RUN_BY_OWNER.md")
CONDITIONS = ("A","B","C","D")


def require(value,message):
    if not bool(value):
        raise RuntimeError("B-MECHANISM STOP: "+message)


class ReadOnlyVALGuard:
    """Only registered assets and VAL images; all writes confined to a fresh audit output."""
    def __init__(self,c,plan,output):
        self.output,self.images,self.events,self.accessed_assets = output.resolve(),set(),[],set()
        self.image_root = (ROOT/c["images"]).resolve()
        names = list(plan["source_pins"])+[
            plan[k] for k in ("checkpoint","B_training_audit","TRAIN_identity_manifest","VAL_CLS_cache",
                             "VAL_CLS_audit","original_B_predictions","original_B_metrics","original_B_evaluation_audit")]
        names += [c["val"],c["image_reference"],c["seed_sources"]["0"]["checkpoint"],plan["B_run"]+"/RUN.json"]
        self.allowed = {(ROOT/name).resolve() for name in names}
        sys.addaudithook(self.audit)

    def deny(self,path):
        self.events.append(str(path))
        raise PermissionError("B mechanism unregistered read/write: "+str(path))

    def audit(self,event,args):
        if event in {"socket.connect","socket.getaddrinfo"}:
            raise PermissionError("network not used in this cached VAL audit")
        if event != "open" or not args or isinstance(args[0],int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.name.lower() in {"test.pkl","test.npz","test.npy"} or path.is_relative_to(ROOT/"pce_sscbm_final_test"):
            self.deny(path)
        mode,flags = args[1:3]
        writing = isinstance(mode,str) and any(k in mode for k in "wax+")
        writing = writing or isinstance(flags,int) and bool(flags & (
            os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            if path != Path(os.devnull) and not path.is_relative_to(self.output):
                self.deny(path)
            return
        if path.is_relative_to(self.output):
            return
        if path in self.allowed:
            self.accessed_assets.add(str(path.relative_to(ROOT)))
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images:
                self.deny(path)
            return
        if path.is_relative_to(ROOT):
            relative = path.relative_to(ROOT)
            if path.suffix.lower() in {".py",".pyc",".so",".yaml",".yml"}:
                return
            if path.is_relative_to(ROOT/"data") or "runs" in relative.parts or path.suffix.lower() in {
                    ".pt",".pth",".pkl",".npz",".npy"}:
                self.deny(path)


def prepare_output(tag):
    require(not tag or len(tag)<=64 and all(
        x.isascii() and (x.isalnum() or x in "_-") for x in tag),"invalid output-only run tag")
    output = PACKAGE/"runs"/("seed0_val"+("_"+tag if tag else ""))
    require(not output.exists(),"output already exists; no overwrite/resume; output-only --run-tag for a failed run")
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
    require(plan["split"] == "VAL" and plan["images"] == 1198 and plan["batch_size"] == 64
            and plan["parameter_updates"] == 0 and plan["TEST_access"] is False,"fixed inference-only contract changed")
    require({name:(value["p"],value["contexts"]) for name,value in plan["conditions"].items()} ==
            {"A":("R","R"),"B":("F","R"),"C":("R","F"),"D":("F","F")},
            "four-condition definition changed")
    for name,digest in plan["source_pins"].items():
        require(sha(ROOT/name) == digest,"original source/config changed: "+name)
    c = read_json(ROOT/plan["B_config"])
    require(c["protocol"] == plan["checkpoint_protocol"] and c["classes"] == 200 and c["concepts"] == 112
            and c["embedding_size"] == 32 and c["eval_crop_size"] == 299,"wrong original B architecture/data")
    current = {name:sha(ROOT/name) for name in list(plan["source_pins"])+
               ["b_mechanism_decomposition/"+name for name in FILES]}
    json_new(output/"resolved_protocol.json",dict(audit=plan,original_B=c))
    json_new(output/"source_sha256.json",current)
    for name in current:
        target = output/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    return c,plan,current


def load_VAL(c,plan,guard):
    """Reuse original identity/crop definitions. TRAIN is metadata only, never pickle/images/concept GT."""
    import numpy as np
    from concept_consistent_reweight.data import identity,check_unique
    manifest = ROOT/plan["TRAIN_identity_manifest"]
    require(sha(manifest) == plan["TRAIN_identity_manifest_sha256"],"authenticated B TRAIN identity manifest changed")
    with manifest.open(newline="",encoding="utf-8") as stream:
        train = list(csv.DictReader(stream))
    require(len(train)==4796 and [int(r["global_index"]) for r in train] == list(range(4796)),
            "wrong TRAIN identity order")
    names = {}
    for row in train:
        y = int(row["class_id"])
        folder = row["physical_key"].split("/")[0]
        require(int(folder.split(".",1)[0])-1 == y,"TRAIN manifest class mapping inconsistent")
        name = folder.split(".",1)[1]
        require(y not in names or names[y] == name,"TRAIN class name conflict")
        names[y] = name
    require(set(names)==set(range(200)),"TRAIN identity map lacks a class")
    path = ROOT/c["val"]
    require(sha(path) == c["val_sha256"],"original VAL pickle changed")
    with path.open("rb") as stream:
        raw = pickle.load(stream)
    require(len(raw)==1198,"not original VAL1198")
    rows = [identity(row,i,c) for i,row in enumerate(raw)]
    truth = np.asarray([row["attribute_label"] for row in raw],np.float32)
    del raw
    require(truth.shape==(1198,112) and np.isfinite(truth).all() and np.isin(truth,[0,1]).all(),
            "invalid preprocessed class-attribute proxy vector")
    check_unique(rows)
    labels = np.asarray([r["label"] for r in rows],np.int64)
    require(set(labels.tolist())==set(range(200)),"VAL class coverage changed")
    require(all(r["class_name"]==names[r["label"]] for r in rows),"VAL and TRAIN identity class maps differ")
    require(not {r["image_id"] for r in train}.intersection(r["image_id"] for r in rows)
            and not {r["physical_key"] for r in train}.intersection(r["physical_key"] for r in rows),
            "TRAIN/VAL physical identity overlap")
    guard.images = {Path(r["path"]).resolve() for r in rows}
    history = read_json(ROOT/c["image_reference"])["input_sha256"]
    for row in rows:
        row["image_sha256"] = sha(row["path"])
        require(history.get(Path(row["path"]).relative_to(ROOT).as_posix()) == row["image_sha256"],
                "VAL image bytes differ from original B/C0")
    shared = {r["image_sha256"] for r in train}&{r["image_sha256"] for r in rows}
    known = plan["known_overlap"]
    require(shared=={known["image_sha256"]},"inherited TRAIN/VAL content-overlap set changed")
    left = [r for r in train if r["image_sha256"] in shared]
    right = [r for r in rows if r["image_sha256"] in shared]
    require(len(left)==len(right)==1 and left[0]["image_id"]==known["TRAIN_image_id"]
            and right[0]["image_id"]==known["VAL_image_id"] and right[0]["label"]==int(left[0]["class_id"])==57,
            "not the previously documented same-class duplicate")
    unique_vectors = [len(np.unique(truth[labels==y],axis=0)) for y in range(200)]
    require(unique_vectors==[1]*200,"preprocessed labels do not have the expected class-level definition; review source")
    return rows,labels,truth,names,dict(
        split="original_VAL1198",VAL_sha256=c["val_sha256"],all_200_classes=True,
        TRAIN_identity_manifest_sha256=sha(manifest),TRAIN_pickle_opened=False,TRAIN_images_opened=False,
        TRAIN_concept_GT_used=False,TEST_opened=False,concept_annotation="preprocessed_CLASS_level_PROXY",
        per_class_unique_concept_vectors=unique_vectors,image_level_concept_faithfulness_established=False,
        identity_disjoint=True,content_independent=False,known_same_byte_overlap=known,
        primary_images=1198,sensitivity_excludes_VAL_image_id="3310")


def load_CLS(c,plan,rows,labels):
    import numpy as np
    path = ROOT/plan["VAL_CLS_cache"]
    require(sha(path)==plan["VAL_CLS_cache_sha256"],"certified original B VAL CLS cache absent/changed; no replacement")
    audit = read_json(ROOT/plan["VAL_CLS_audit"])
    require(audit["images"]==1198 and audit["feature_dim"]==768 and audit["split"]=="VAL"
            and audit["cache_sha256"]==plan["VAL_CLS_cache_sha256"]
            and audit["official_identity_sha256"]==c["dino"]["identity_sha256"]
            and audit["encoder_weights_sha256"]==c["dino"]["weights_sha256"]
            and audit["encoder_frozen_unchanged"] is True and audit["TEST_opened"] is False,
            "not the certified frozen official DINO CLS cache")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],[r["image_sha256"] for r in rows])
        features = data["features"]
    require(features.shape==(1198,768) and features.dtype==np.float32 and np.isfinite(features).all(),
            "invalid VAL CLS features")
    return features,audit


def load_frozen_B(c,plan,device):
    import torch
    from dino_sscbe.method import make_student,assert_frozen
    from concept_consistent_reweight.audit import verify_state
    require(sha(ROOT/plan["checkpoint"])==plan["checkpoint_sha256"]
            and sha(ROOT/plan["B_training_audit"])==plan["B_training_audit_sha256"],"existing B identity changed")
    audit = read_json(ROOT/plan["B_training_audit"])
    require(audit["status"]=="COMPLETE" and audit["arm"]=="B" and audit["epoch"]==20
            and audit["optimizer_updates"]==1500 and audit["checkpoint_sha256"]==plan["checkpoint_sha256"],
            "not the completed fixed B")
    # Original factory uses C0 only to instantiate/strictly verify its original layout.
    # ALL core450 + adapter4 tensors are then strictly replaced by the complete B state BEFORE inference.
    model,initial_C0 = make_student(c,c["seed_sources"]["0"],"B",device)
    del initial_C0
    packed = torch.load(ROOT/plan["checkpoint"],map_location="cpu",weights_only=True)
    require(packed["protocol"]==plan["checkpoint_protocol"] and packed["arm"]=="B"
            and packed["seed"]==0 and packed["epoch"]==20 and packed["global_step"]==1500
            and packed["initial_checkpoint_sha256"]==c["seed_sources"]["0"]["checkpoint_sha256"]
            and packed["adapter_config"]==c["adapter"] and packed["fusion_interface"]==c["fusion_interface"]
            and packed["training_source_sha256"]==read_json(ROOT/plan["B_run"]/"RUN.json")["training_source_sha256"],
            "checkpoint type/initialization/config mismatch")
    require(len(packed["state_dict"])==450 and len(packed["adapter_state_dict"])==4,"incomplete B state")
    model.core.load_state_dict(packed["state_dict"],strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"],strict=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    model.eval().requires_grad_(False)
    assert_frozen(model,inference=True)
    require(type(model.core).__name__=="CleanSSCBM" and len(model.core.c2y_model)==1
            and isinstance(model.core.c2y_model[0],torch.nn.Linear)
            and model.core.c2y_model[0].weight.shape==(200,3584)
            and model.core.emb_size==32 and len(model.core.concept_context_generators)==112,
            "not the certified native concept architecture and linear head")
    return model,packed


def R_parts(core,pooled):
    """Actually BYPASS the adapter. Feeding zero DINO features would retain its learned bias."""
    import torch
    features = core.pre_concept_model.fc(pooled)
    contexts,probabilities = [],[]
    for k,generator in enumerate(core.concept_context_generators):
        context = generator(features)
        contexts.append(context.unsqueeze(1))
        probabilities.append(core.sigmoid(core.concept_prob_generators[0 if core.shared_prob_gen else k](context)))
    context = torch.cat(contexts,1)
    return dict(p=torch.cat(probabilities,-1),positive=context[:,:,:32],negative=context[:,:,32:])


def infer_four(model,rows,labels,features,c,plan,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.native import native_forward
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    saved = {k:[] for k in ("pR","pF","rival_A","positive_context_delta_L2","negative_context_delta_L2")}
    all_logits = {name:[] for name in CONDITIONS}
    all_margins = {name:[] for name in CONDITIONS}
    concept_terms = {}
    maximum = dict(D_z_error=0.,D_logit_error=0.,R_native_p_error=0.,R_native_logit_error=0.,embedding_interaction_error=0.)
    analytic_errors = {}
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            ix = indices.numpy()
            np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
            images = images.to(device)
            full = model(images,torch.from_numpy(features[ix]).to(device))
            parts = dict(F={k:full[k] for k in ("p","positive","negative")},R=R_parts(model.core,full["pooled"]))
            z,logits = {},{}
            for name in CONDITIONS:
                condition = plan["conditions"][name]
                p,context = parts[condition["p"]]["p"],parts[condition["contexts"]]
                z[name] = model.core.compute_concept_embedding(context["positive"],context["negative"],p)
                head_input,logits[name] = model.core.predict_task_from_concept_embedding(z[name])
                require(z[name].shape==(len(ix),112,32) and head_input.shape==(len(ix),3584)
                        and logits[name].shape==(len(ix),200) and torch.equal(head_input,z[name].flatten(1)),
                        "native embedding/head path changed: "+name)
                require(torch.isfinite(z[name]).all() and torch.isfinite(logits[name]).all()
                        and not logits[name].requires_grad,"invalid/differentiable frozen output")
            torch.testing.assert_close(z["D"],full["z"],atol=0,rtol=0)
            torch.testing.assert_close(logits["D"],full["logits"],atol=0,rtol=0)
            if step==0:
                p0,z0,s0 = native_forward(model.core,images)
                torch.testing.assert_close(parts["R"]["p"],p0,atol=c["replay_p_atol"],rtol=0)
                torch.testing.assert_close(z["A"],z0,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(logits["A"],s0,atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
                maximum["R_native_p_error"] = float((parts["R"]["p"]-p0).abs().max())
                maximum["R_native_logit_error"] = float((logits["A"]-s0).abs().max())
            cross = (parts["F"]["p"].double()-parts["R"]["p"].double()).unsqueeze(-1)*(
                parts["F"]["positive"].double()-parts["R"]["positive"].double()-
                parts["F"]["negative"].double()+parts["R"]["negative"].double())
            actual_cross = z["D"].double()-z["B"].double()-z["C"].double()+z["A"].double()
            torch.testing.assert_close(actual_cross,cross,atol=4e-5,rtol=4e-5)
            maximum["embedding_interaction_error"] = max(maximum["embedding_interaction_error"],
                                                         float((actual_cross-cross).abs().max()))
            y = torch.from_numpy(labels[ix]).to(device)
            rival,margins,terms,errors = fixed_rival_concept_terms(model.core,parts,logits,y,c)
            for key,value in errors.items():
                analytic_errors[key] = max(analytic_errors.get(key,0.),value)
            for key,value in terms.items():
                concept_terms.setdefault(key,[]).append(value.cpu().numpy())
            saved["pR"].append(parts["R"]["p"].cpu().numpy())
            saved["pF"].append(parts["F"]["p"].cpu().numpy())
            saved["rival_A"].append(rival.cpu().numpy())
            for sign in ("positive","negative"):
                values = (parts["F"][sign]-parts["R"][sign]).norm(dim=-1)
                saved[sign+"_context_delta_L2"].append(values.cpu().numpy())
            for name in CONDITIONS:
                all_logits[name].append(logits[name].cpu().numpy())
                all_margins[name].append(margins[name].cpu().numpy())
            require(all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()),
                    "unexpected trainable parameter/gradient")
            if (step+1)%5==0 or step+1==len(loader):
                print("FROZEN_VAL_MECHANISM",min((step+1)*64,len(rows)),"/1198 all_four_conditions",flush=True)
    torch.cuda.synchronize(device)
    return ({k:np.concatenate(v) for k,v in saved.items()},
        {k:np.concatenate(v) for k,v in all_logits.items()},
        {k:np.concatenate(v) for k,v in all_margins.items()},
        {k:np.concatenate(v) for k,v in concept_terms.items()},
        dict(native_checks=maximum,analytic_fixed_rival_margin_max_error=analytic_errors,
            embedding_interaction_atol=4e-5,embedding_interaction_rtol=4e-5,
            margin_atol=8*c["replay_logits_atol"],margin_rtol=8*c["replay_logits_rtol"],
            original_B_forward_checked_every_batch=True,no_GT_intervention=True,
            R_native_check_batches=1,all_four_native_heads_checked_every_batch=True,
            R_is_same_B_model_without_residual=True,R_is_independent_F0=False,
            all_parameters_frozen=True,all_BN_eval=True,optimizer_updates=0,
            elapsed_seconds=time.perf_counter()-started,peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device))))


def replay_original_B(plan,c,rows,labels,saved,logits,scores,proxy_scores):
    import numpy as np
    predictions = ROOT/plan["original_B_predictions"]
    with np.load(predictions,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],[r["image_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_allclose(logits["D"],data["B_logits"],
            atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
        np.testing.assert_allclose(saved["pF"],data["B_p"],atol=c["replay_p_atol"],rtol=0)
        np.testing.assert_array_equal(logits["D"].argmax(1),data["B_logits"].argmax(1))
        error = float(np.max(np.abs(logits["D"]-data["B_logits"])))
    with (ROOT/plan["original_B_metrics"]).open(newline="",encoding="utf-8") as stream:
        records = [r for r in csv.DictReader(stream) if r["model"]=="B"]
    require(len(records)==1,"missing unique historical B seed0 VAL metric row")
    for key in ("Overall","Macro_F1","Balanced"):
        require(abs(scores["D"][key]-float(records[0][key]))<1e-14,"historical B metric replay failed: "+key)
    require(abs(proxy_scores["F"]["accuracy"]-float(records[0]["ClassLevel_native_concept_accuracy"]))<1e-14,
            "historical B proxy-concept metric not reproduced")
    require(abs(scores["D"]["Overall"]-plan["expected_original_B_Overall"])<1e-14,"not the original B seed0 score")
    return dict(status="PASS",historical_B_retrained=False,D_is_original_B=True,
        all_1198_top1_equal=True,max_abs_logits_error=error,
        original_predictions_sha256=sha(predictions),original_metrics_sha256=sha(ROOT/plan["original_B_metrics"]),
        native_p_atol=c["replay_p_atol"],logits_atol=c["replay_logits_atol"],logits_rtol=c["replay_logits_rtol"])


def table(columns,rows):
    result = ["| "+" | ".join(label for _,label in columns)+" |",
              "| "+" | ".join("---" for _ in columns)+" |"]
    for row in rows:
        values = []
        for key,_ in columns:
            value = row[key]
            values.append("" if value is None else "%.6f"%value if isinstance(value,float) else str(value))
        result.append("| "+" | ".join(values)+" |")
    return "\n".join(result)


def write_report(output,plan,metrics,contrasts,margin_summary,proxy_summary,replay,native_audit):
    template = (PACKAGE/"REPORT_TEMPLATE.md").read_text(encoding="utf-8")
    scores = [dict(condition=r["condition"],Overall=100*r["Overall"],Macro_F1=100*r["Macro_F1"],
                   Balanced=100*r["Balanced"]) for r in metrics]
    margin_rows = [r for r in margin_summary if r["group"] in ("all","A_correct","A_wrong")
                   and r["component"] in ("probability_symmetric","contexts_symmetric","interaction","total")]
    proxy_rows = [dict(branch=r["probability_source"],accuracy=100*r["accuracy"],macro_F1=100*r["macro_F1"],
                       BCE=r["BCE"],Brier=r["Brier"]) for r in proxy_summary]
    replacements = {
        "{{STATUS}}":"COMPLETE_FROZEN_B_VAL_AUDIT",
        "{{CHECKPOINT}}":plan["checkpoint"],
        "{{CHECKPOINT_SHA256}}":plan["checkpoint_sha256"],
        "{{OUTPUT_DIRECTORY}}":str(output),
        "{{METRICS_TABLE}}":table([("condition","条件"),("Overall","Overall %"),("Macro_F1","Macro-F1 %"),
                                  ("Balanced","Balanced %")],scores),
        "{{METRIC_CONTRAST_TABLE}}":table([("metric","描述性指标"),("total","D-A pp"),
            ("probability_symmetric","概率对称份额 pp"),("contexts_symmetric","Contexts对称份额 pp"),
            ("interaction","交互对比 pp")],contrasts),
        "{{MARGIN_TABLE}}":table([("group","样本组"),("component","margin分量"),("images","张数"),
            ("mean","均值"),("mean_absolute","绝对值均值"),("positive_images","正向"),("negative_images","负向")],margin_rows),
        "{{PROXY_TABLE}}":table([("branch","概率来源"),("accuracy","类属性代理Accuracy %"),
            ("macro_F1","类属性代理Macro-F1 %"),("BCE","类属性代理BCE"),("Brier","类属性代理Brier")],proxy_rows),
        "{{REPLAY_ERROR}}":str(replay["max_abs_logits_error"]),
        "{{INTERACTION_ERROR}}":str(native_audit["native_checks"]["embedding_interaction_error"]),
        "{{MARGIN_ERRORS}}":str(native_audit["analytic_fixed_rival_margin_max_error"]),
        "{{ASSISTANT_EXECUTION}}":"助手未执行；所有上述数值由所有者本次命令生成。"
    }
    for key,value in replacements.items():
        template = template.replace(key,value)
    require("{{" not in template,"unfilled report-template field")
    with (output/"MECHANISM_REPORT.md").open("x",encoding="utf-8") as stream:
        stream.write(template)


def summarize(output,c,plan,rows,labels,truth,names,saved,logits,margins,terms,native_audit):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics,concept_metrics
    scores,perclass,matrices = {},{},{}
    metrics,class_rows,image_rows,sensitivity = [],[],[],[]
    ids = np.asarray([r["image_id"] for r in rows])
    keep = ids!="3310"
    for condition in CONDITIONS:
        scores[condition],perclass[condition],matrices[condition] = task_metrics(labels,logits[condition])
        metrics.append(dict(condition=condition,p_source=plan["conditions"][condition]["p"],
            context_source=plan["conditions"][condition]["contexts"],
            **{k:v for k,v in scores[condition].items() if k!="worst_class_ids"}))
        class_rows.extend(dict(condition=condition,class_name=names[r["class_id"]],**r) for r in perclass[condition])
        s = logits[condition].astype(np.float64).copy()
        s[np.arange(len(rows)),labels] = -np.inf
        changing_rival = s.argmax(1)
        hard_margin = logits[condition][np.arange(len(rows)),labels]-s[np.arange(len(rows)),changing_rival]
        image_rows.extend(dict(condition=condition,image_id=row["image_id"],class_id=int(labels[i]),
            prediction=int(logits[condition][i].argmax()),correct=bool(logits[condition][i].argmax()==labels[i]),
            fixed_A_rival=int(saved["rival_A"][i]),fixed_A_rival_margin=float(margins[condition][i]),
            own_strongest_rival=int(changing_rival[i]),own_strongest_rival_margin=float(hard_margin[i]),
            physical_key=row["physical_key"]) for i,row in enumerate(rows))
        score_sub,_,_ = task_metrics(labels[keep],logits[condition][keep])
        sensitivity.append(dict(condition=condition,excluded_VAL_image_id="3310",
            **{k:v for k,v in score_sub.items() if k!="worst_class_ids"}))
    proxy_summary,proxy_images,proxy_concepts,proxy_classes,proxy_groups,proxy_scores = proxy_concept_analysis(
        saved["pR"],saved["pF"],truth,rows,labels,logits,names)
    replay = replay_original_B(plan,c,rows,labels,saved,logits,scores,proxy_scores)
    json_new(output/"full_B_replay.json",replay)
    metric_contrasts = []
    for key in ("Overall","Macro_F1","Balanced"):
        effect = symmetric(*[100*scores[condition][key] for condition in CONDITIONS])
        metric_contrasts.append(dict(metric=key,unit="percentage_points",
            **{k:float(v) for k,v in effect.items()},independent_causal_effect=False,
            interaction_already_half_allocated=True))
    paired,paired_images = [],[]
    for candidate,reference in (("D","A"),("B","A"),("C","A"),("D","B"),("D","C"),("C","B")):
        old,new = logits[reference].argmax(1),logits[candidate].argmax(1)
        before,after = old==labels,new==labels
        corrected,worsened = ~before&after,before&~after
        paired.append(dict(candidate=candidate,reference=reference,images=len(rows),
            corrected=int(corrected.sum()),worsened=int(worsened.sum()),
            net_corrected=int(corrected.sum()-worsened.sum()),both_correct=int((before&after).sum()),
            both_wrong=int((~before&~after).sum()),prediction_changed=int((old!=new).sum()),
            Overall_delta_pp=100*(scores[candidate]["Overall"]-scores[reference]["Overall"]),
            Macro_F1_delta_pp=100*(scores[candidate]["Macro_F1"]-scores[reference]["Macro_F1"]),
            Balanced_delta_pp=100*(scores[candidate]["Balanced"]-scores[reference]["Balanced"])))
        require(abs(paired[-1]["Overall_delta_pp"]-100*float((after.astype(int)-before.astype(int)).mean()))<1e-12,
                "paired correctness/Overall mismatch")
        paired_images.extend(dict(candidate=candidate,reference=reference,image_id=row["image_id"],class_id=int(labels[i]),
            old_prediction=int(old[i]),new_prediction=int(new[i]),old_correct=bool(before[i]),new_correct=bool(after[i]),
            change="corrected" if corrected[i] else "worsened" if worsened[i] else "both_correct" if after[i] else "both_wrong",
            prediction_changed=bool(old[i]!=new[i])) for i,row in enumerate(rows))
    margin_effects = symmetric(*[margins[condition] for condition in CONDITIONS])
    margin_effects["probability_at_F_contexts"] = margins["D"]-margins["C"]
    margin_effects["contexts_at_F_probability"] = margins["D"]-margins["B"]
    indicator = symmetric(*[(logits[condition].argmax(1)==labels).astype(float) for condition in CONDITIONS])
    margin_images = [dict(image_id=row["image_id"],class_id=int(labels[i]),fixed_A_rival=int(saved["rival_A"][i]),
        **{condition+"_margin":float(margins[condition][i]) for condition in CONDITIONS},
        **{k:float(v[i]) for k,v in margin_effects.items()},
        correctness_probability_symmetric=float(indicator["probability_symmetric"][i]),
        correctness_contexts_symmetric=float(indicator["contexts_symmetric"][i]),
        correctness_interaction=float(indicator["interaction"][i]),
        correctness_total=float(indicator["total"][i]))
        for i,row in enumerate(rows)]
    correctA,correctD = logits["A"].argmax(1)==labels,logits["D"].argmax(1)==labels
    margin_summary = contribution_summary(margin_effects,labels,correctA,correctD)
    margin_classes = [dict(class_id=cls,class_name=names[cls],images=int((labels==cls).sum()),
        **{key:float(value[labels==cls].mean()) for key,value in margin_effects.items()}) for cls in range(200)]
    perconcept = [dict(concept_index=k,**{key+"_mean":float(values[:,k].mean()) for key,values in terms.items()},
        **{key+"_mean_absolute":float(np.abs(values[:,k]).mean()) for key,values in terms.items()},
        positive_context_delta_L2_mean=float(saved["positive_context_delta_L2"][:,k].mean()),
        negative_context_delta_L2_mean=float(saved["negative_context_delta_L2"][:,k].mean()),
        concept_semantic_localization_validated=False) for k in range(112)]
    paths = [
        ("metrics.csv",metrics),("all_200_class_metrics.csv",class_rows),("image_predictions.csv",image_rows),
        ("paired_changes.csv",paired),("paired_image_changes.csv",paired_images),
        ("metric_symmetric_contrasts.csv",metric_contrasts),("fixed_rival_margin_by_image.csv",margin_images),
        ("fixed_rival_margin_summary.csv",margin_summary),("fixed_rival_margin_by_class.csv",margin_classes),
        ("fixed_rival_margin_by_concept.csv",perconcept),("proxy_concept_summary.csv",proxy_summary),
        ("proxy_concept_by_image.csv",proxy_images),("proxy_concept_by_concept.csv",proxy_concepts),
        ("proxy_concept_by_class.csv",proxy_classes),("proxy_concept_by_task_change.csv",proxy_groups),
        ("VAL1197_duplicate_sensitivity.csv",sensitivity)]
    for filename,records in paths:
        csv_new(output/filename,records)
    npz_new(output/"predictions.npz",image_ids=ids,labels=labels,pR=saved["pR"],pF=saved["pF"],
        fixed_A_rival=saved["rival_A"],class_attribute_proxy=truth,**{name+"_logits":value for name,value in logits.items()})
    npz_new(output/"fixed_rival_concept_contributions.npz",image_ids=ids,labels=labels,
        fixed_A_rival=saved["rival_A"],**terms)
    npz_new(output/"confusion_matrices.npz",**matrices)
    json_new(output/"interpretation_limits.json",dict(
        R_is_same_B_residual_ablation_not_F0=True,no_C0_or_F0_comparison_inferred=True,
        full_B_minus_R_is_not_historical_B_minus_F0=True,
        probability_context_pairs_may_be_off_native_joint_manifold=True,
        contexts_already_generate_probabilities_not_independent_semantic_factors=True,
        symmetric_terms_split_the_interaction_and_must_not_add_it_again=True,
        continuous_logit_margin_interaction_differs_from_argmax_accuracy_interaction=True,
        four_metric_differences_are_not_independent_causal_effects=True,
        VAL_class_attributes_are_proxy_not_image_level_concept_truth=True,
        learned_B_weights_may_retain_DINO_coadaptation_when_residual_is_off=True,
        diagnosis_only_no_future_TEST_or_method_selection=True))
    write_report(output,plan,metrics,metric_contrasts,margin_summary,proxy_summary,replay,native_audit)
    return scores


def execute(output,c,plan,source_hashes,device_name):
    import torch
    from dino_sscbe.method import runtime,environment,assert_frozen
    from concept_consistent_reweight.audit import verify_state
    guard = ReadOnlyVALGuard(c,plan,output)
    rows,labels,truth,names,data_audit = load_VAL(c,plan,guard)
    features,cache_audit = load_CLS(c,plan,rows,labels)
    historical_eval = read_json(ROOT/plan["original_B_evaluation_audit"])
    require(historical_eval["status"]=="COMPLETE"
            and historical_eval["checkpoints"]["B"]["checkpoint_sha256"]==plan["checkpoint_sha256"],
            "B final VAL record not authenticated")
    device = runtime(device_name)
    require(environment(device)==historical_eval["environment"],"backend differs from original B fixed inference")
    model,packed = load_frozen_B(c,plan,device)
    saved,logits,margins,terms,native_audit = infer_four(model,rows,labels,features,c,plan,device)
    assert_frozen(model,inference=True)
    verify_state(model.core,packed["state_dict"])
    verify_state(model.adapter,packed["adapter_state_dict"])
    require(all(not p.requires_grad and p.grad is None for p in model.parameters()),"model state/gradient mutated")
    scores = summarize(output,c,plan,rows,labels,truth,names,saved,logits,margins,terms,native_audit)
    for name,digest in source_hashes.items():
        require(sha(ROOT/name)==digest,"source changed during audit: "+name)
    require(sha(ROOT/plan["checkpoint"])==plan["checkpoint_sha256"]
            and sha(ROOT/plan["VAL_CLS_cache"])==plan["VAL_CLS_cache_sha256"],"checkpoint/cache changed during audit")
    require(not guard.events,"prohibited data/write access occurred")
    json_new(output/"data_and_proxy_audit.json",data_audit)
    json_new(output/"native_path_and_freeze_audit.json",native_audit)
    json_new(output/"frozen_DINO_cache_audit.json",cache_audit)
    json_new(output/"input_sha256.json",{name:sha(ROOT/name) for name in sorted(guard.accessed_assets)})
    json_new(output/"audit.json",dict(status="COMPLETE",protocol=plan["protocol"],checkpoint=plan["checkpoint"],
        checkpoint_sha256=plan["checkpoint_sha256"],strict_complete_B_restore=True,
        all_weights_and_BN_buffers_bitwise_unchanged=True,all_parameters_frozen=True,
        optimizer_created=False,optimizer_updates=0,TRAIN_pickle_or_images_opened=False,TEST_opened=False,
        original_VAL1198=True,same_images_and_fixed_head_for_all_four_conditions=True,
        environment=environment(device),source_sha256=source_hashes,access_violations=guard.events))
    artifacts = {str(path.relative_to(output)):sha(path) for path in output.iterdir() if path.is_file()}
    json_new(output/"COMPLETE.json",dict(status="COMPLETE",files_sha256=artifacts,
        note="Frozen-model mechanism audit only; no training or method selection"))
    for condition in CONDITIONS:
        print(condition,"Overall %.4f Macro-F1 %.4f Balanced %.4f"%(
            100*scores[condition]["Overall"],100*scores[condition]["Macro_F1"],100*scores[condition]["Balanced"]),flush=True)
    print("RESULT_DIRECTORY",output,flush=True)
    print("REPORT",output/"MECHANISM_REPORT.md",flush=True)
    del model,packed
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag",help="output naming only; never changes model/data/configuration")
    args = parser.parse_args()
    output = None
    try:
        output = prepare_output(args.run_tag)
        print("OWNER_EXECUTION_ONLY",output,"frozen existing B; VAL1198 only; optimizer_updates=0",flush=True)
        c,plan,source_hashes = configuration(output)
        execute(output,c,plan,source_hashes,args.device)
    except BaseException as error:
        traceback.print_exc()
        if output is not None:
            json_new(output/"STOPPED.json",dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),
                no_training=True,no_partial_result_interpretation=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

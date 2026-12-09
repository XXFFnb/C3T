"""One fixed-checkpoint CPU evaluation on CUB VAL1196 with original MTurk responses."""
import argparse
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from cub_concept_intervention.evaluate import cached_inputs
from cub_heldout_polarity.evaluate import load_endpoint
from cub_heldout_polarity.native import backbone_digest, forward
from . import annotations
from .common import (ARMS, BASE, DEFAULT_OUTPUT, LOGIT_ATOL, LOGIT_RTOL, MAIN, ORIGIN,
                     P0, P1, P1_SEAL, PROB_ATOL, ROOT, SENSITIVITY, STAGEA_SHA, TOP3,
                     ReadOnlyGuard, array_sha, identities, read_json, require, sha, write_csv, write_json)
from .metrics import add_proxy_diagnostics, concept_metrics, rank_concepts, selected_masks, summarize, task_row


def fixed_inputs():
    require(sha(P1/"EVALUATION_COMPLETE.json") == P1_SEAL, "P1 epoch-20 receipt changed")
    seal = read_json(P1/"EVALUATION_COMPLETE.json")
    info = identities()
    require(seal["status"] == "COMPLETE" and seal["TEST_opened"] is False
            and seal["checkpoint_identities"] == info and seal["environment"]["threads"] == 4,
            "unrecognized sealed P1 evaluation")
    paths = {*annotations.PINS, annotations.SOURCE, annotations.INDEX, annotations.SOURCE_RECEIPT,
             ROOT/"data/cub_loader.py", ORIGIN/"concept_order.json",
             SENSITIVITY/"VAL1196_mask.csv", SENSITIVITY/"RUN_COMPLETE.json", ORIGIN/"TRAIN_ONLY_PREFLIGHT.json",
             ORIGIN/"TRAIN_L_attributes.npz", ORIGIN/"TRAIN_L_attribute_members.csv", ORIGIN/"TRAIN_manifest.csv",
             P0/"COMPLETE.json", P0/"INPUT_SHA256.json", P0/"PROTOCOL.json", P0/"ATTRIBUTE_AUDIT.json",
             P0/"seed0_B.npz", P0/"pool_cache.json", P0/"pool512.npy",
             BASE/"evaluation/VAL_DINO_features.npz", BASE/"evaluation/VAL_DINO_cache_audit.json",
             P1/"EVALUATION_COMPLETE.json", P1/"INPUT_SHA256.json", P1/"PROTOCOL.json",
             MAIN/"evaluation/checkpoint_identities.json", TOP3/"evaluation/checkpoint_identities.json"}
    for key,entry in info.items():
        checkpoint = ROOT/entry["path"]
        require(checkpoint.is_file(), "missing frozen endpoint " + str(checkpoint))
        paths.update((checkpoint, checkpoint.parent/"training_audit.json", P1/(key+".npz")))
    return info, seal, paths


def cached_endpoint(key, seal, ids, labels):
    path = P1/(key+".npz")
    require(sha(path) == seal["artifact_sha256"][path.name], "P1 prediction archive changed: " + key)
    with np.load(path, allow_pickle=False) as z:
        require(np.array_equal(ids,z["image_ids"].astype(str)) and np.array_equal(labels,z["labels"]),
                "P1 ID or label order: " + key)
        p, logits = z["probabilities"], z["before_logits"]
    require(p.shape == (1198,112) and logits.shape == (1198,200) and p.dtype == logits.dtype == np.float32
            and np.isfinite(logits).all() and np.isfinite(p).all() and np.all((p>=0)&(p<=1)), "P1 endpoint arrays")
    return p,logits


def replaced_logits(p, positive, negative, head, bias, truth, mask):
    import torch
    import torch.nn.functional as F
    changed = torch.where(mask, truth, p)
    z = positive*changed.unsqueeze(-1) + negative*(1-changed.unsqueeze(-1))
    return F.linear(z.flatten(1),head,bias)


def run_endpoint(key, identity, pool, dino, keep, expected, truth, masks, pool_identity):
    import torch
    state = load_endpoint(identity)
    s,a = state["state_dict"],state["adapter_state_dict"]
    require(backbone_digest(s) == pool_identity["identity"]["backbone_tensor_sha256"], "pool backbone: " + key)
    require({k for k in s if k.startswith("c2y_model.")} == {"c2y_model.0.weight","c2y_model.0.bias"},
            "unexpected task head")
    w,b = s["c2y_model.0.weight"],s["c2y_model.0.bias"]
    require(w.shape == (200,112*32) and b.shape == (200,), "CEM head layout")
    ref_p,ref_logits = expected
    positions = np.cumsum(keep)-1
    before = np.empty(len(truth),np.int64)
    after = {setting:np.empty_like(before) for setting in masks}
    probability = np.empty(truth.shape,np.float32)
    max_l = max_p = 0.
    with torch.inference_mode():
        for start in range(0,len(keep),16):  # P1 native shape, including its final batch.
            block = slice(start,start+16)
            local = keep[block]
            dest = positions[block][local]
            x,d = pool[block].copy(),dino[block].copy()
            x[~local],d[~local] = 0,0  # Keep the archived batch shape while excluding both duplicates.
            p, logits, pos, neg = forward(s,a,torch.from_numpy(x),torch.from_numpy(d))
            observed_p,observed_l = p.numpy()[local],logits.numpy()[local]
            sealed_p,sealed_l = ref_p[block][local],ref_logits[block][local]
            l_error = float(np.abs(observed_l-sealed_l).max())
            p_error = float(np.abs(observed_p-sealed_p).max())
            decisions = observed_l.argmax(1)
            require(np.allclose(observed_l,sealed_l,atol=LOGIT_ATOL,rtol=LOGIT_RTOL)
                    and np.allclose(observed_p,sealed_p,atol=PROB_ATOL,rtol=0)
                    and np.array_equal(decisions,sealed_l.argmax(1))
                    and np.array_equal(observed_p>=.5,sealed_p>=.5),
                    f"{key} baseline mismatch at original VAL offset {start}, max logit {l_error}, p {p_error}")
            max_l,max_p = max(max_l,l_error),max(max_p,p_error)
            before[dest],probability[dest] = decisions,observed_p
            targets = torch.zeros_like(p)
            targets[local] = torch.from_numpy(truth[dest].astype(np.float32))
            for setting,selected in masks.items():
                m = torch.zeros_like(p,dtype=torch.bool)
                m[local] = torch.from_numpy(selected[dest])
                out = replaced_logits(p,pos,neg,w,b,targets,m)
                require(torch.isfinite(out).all() and torch.equal(out[~m.any(1)],logits[~m.any(1)]),
                        "nonfinite output or a changed no-op logit")
                after[setting][dest] = out.argmax(1).numpy()[local]
    return probability,before,after,dict(checkpoint_sha256=identity["checkpoint_sha256"],
        max_abs_logits=max_l,max_abs_probabilities=max_p,task_decision_mismatches=0,concept_decision_mismatches=0)


def verify_forward_sources(seal):
    require(sha(P1/"INPUT_SHA256.json")==seal["artifact_sha256"]["INPUT_SHA256.json"], "P1 cached source receipts")
    historical = read_json(P1/"INPUT_SHA256.json")
    for path in (P0/"pool_cache.json",P0/"pool512.npy",BASE/"evaluation/VAL_DINO_features.npz",
                 ROOT/"cub_heldout_polarity/native.py"):
        require(sha(path)==historical[path.relative_to(ROOT).as_posix()], "P1 forward input changed: "+path.name)


def evaluate(out, info, seal, boundary):
    official,keep,mapping = annotations.metadata()
    ids,labels,proxy,reliable,pool,dino,pool_receipt = cached_inputs()
    require(ids.tolist()==[r["image_id"] for r in official]
            and labels.tolist()==[int(r["class_id"]) for r in official], "P0 and VAL1196 identity/order")
    active_ids,y = ids[keep],labels[keep]
    require(len(np.unique(y))==200 and reliable.all(), "fixed VAL task classes and defined class proxies")
    verify_forward_sources(seal)
    truth,valid,conflicts,scope = annotations.load_annotations(active_ids,mapping)
    support = [dict(**item,valid_positive=int(np.count_nonzero(truth[:,j]==1)),
                    valid_negative=int(np.count_nonzero(truth[:,j]==0)),valid_images=int(valid[:,j].sum()),
                    coverage_pct=100*float(valid[:,j].mean())) for j,item in enumerate(mapping)]
    rows,choices,replays = [],[],{}
    for seed in range(4):
        b_ref = cached_endpoint(f"seed{seed}_B",seal,ids,labels)
        ranked = rank_concepts(b_ref[0][keep],valid)
        primary = selected_masks(ranked, valid)
        # The task label joins the proxy only after the primary selection is complete.
        masks = add_proxy_diagnostics(primary,truth,proxy[y])
        for i,image_id in enumerate(active_ids):
            choices.append(dict(seed=seed,image_id=str(image_id),available=int(valid[i].sum()),
                                **{f"slot_rank{j+1}":int(slot) for j,slot in enumerate(ranked[i])}))
        for arm in ARMS:
            key = f"seed{seed}_{arm}"
            ref = b_ref if arm=="B" else cached_endpoint(key,seal,ids,labels)
            p,base,post,replays[key] = run_endpoint(key,info[key],pool,dino,keep,ref,truth,masks,pool_receipt)
            rows.append(dict(scope="concept",k=0,method=arm,seed=seed,**concept_metrics(p,truth,valid)))
            for setting,m in masks.items():
                k,group = setting
                rows.append(dict(scope=group,k=k,method=arm,seed=seed,**task_row(y,base,post[setting],m)))
            print(f"PASS {key}: VAL1196 baseline and interventions",flush=True)
    audit = dict(status="COMPLETE",images=len(y),exclusions=[3310,10474],certainty=4,stagea_sha256=STAGEA_SHA,
                 annotation_source=str(annotations.SOURCE.relative_to(ROOT)),val_range_index_sha256=annotations.INDEX_SHA,
                 annotation_access=scope,
                 archived_annotation_receipt_sha256=annotations.RECEIPT_SHA,
                 concept_order_sha256=annotations.ORDER_SHA,val_mask_sha256=annotations.MASK_SHA,
                 definition_sha256={p.relative_to(ROOT).as_posix():h for p,h in annotations.PINS.items()},
                 certainty4_conflicting_slots=conflicts,images_without_valid_annotation=int((~valid.any(1)).sum()),
                 target_sha256=array_sha(truth),valid_mask_sha256=array_sha(valid),
                 p1_receipt_sha256=P1_SEAL,baseline_reference="sealed P1 before_logits/probabilities, native FP32 CPU",
                 baseline_logit_atol=LOGIT_ATOL,baseline_logit_rtol=LOGIT_RTOL,baseline_probability_atol=PROB_ATOL,
                 replay=replays,declared_project_inputs_read=sorted(boundary.reads),
                 TEST_annotation_payloads_read=0,training=False,model_selection=False)
    write_results(out, rows, support, choices, audit)


def write_results(out, rows, support, choices, audit):
    from .report import REPORT, publish
    summary,paired = summarize(rows)
    write_csv(out/"metrics_per_seed.csv",rows)
    write_csv(out/"metrics_summary.csv",summary)
    write_csv(out/"paired_comparisons.csv",paired)
    write_csv(out/"concept_support.csv",support)
    write_csv(out/"selected_concepts.csv",choices)
    publish(out,summary,paired,audit)
    audit["artifact_sha256"] = {name:sha(out/name) for name in (
        "metrics_per_seed.csv","metrics_summary.csv","paired_comparisons.csv","concept_support.csv",
        "selected_concepts.csv",REPORT,"image_level_intervention.tex","intervention_curve.pdf")}
    staged_audit = out/"runtime/audit.json"
    staged_bundle = out/"runtime/result.zip"
    write_json(staged_audit, audit)
    with zipfile.ZipFile(staged_bundle,"x",compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in audit["artifact_sha256"]:
            bundle.write(out/name, name)
        bundle.write(staged_audit, "audit.json")
    staged_bundle.replace(out/"CUB_IMAGE_LEVEL_INTERVENTION.zip")
    staged_audit.replace(out/"audit.json")


def prepare_runtime(out):
    for key,sub in (("MPLCONFIGDIR","matplotlib"),("TMPDIR","tmp"),("TORCHINDUCTOR_CACHE_DIR","inductor")):
        directory = out/"runtime"/sub
        directory.mkdir(parents=True)
        os.environ[key] = str(directory)
    tempfile.tempdir = os.environ["TMPDIR"]
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot  # Resolve font and backend dependencies before entering the project-read boundary.
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    require(not torch.cuda.is_initialized(), "evaluation uses the archived native CPU path")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    info,seal,allowed = fixed_inputs()
    out = args.output_dir.resolve()
    require(not out.exists(), "choose a fresh output path to preserve the existing run: "+str(out))
    out.mkdir(parents=True,exist_ok=False)
    prepare_runtime(out)
    guard = ReadOnlyGuard(out,allowed)
    sys.addaudithook(guard.hook)
    try:
        evaluate(out,info,seal,guard)
    except Exception as error:
        write_json(out/"STOP.json",dict(status="STOP",reason=str(error)))
        raise
    print("COMPLETE",out,flush=True)


if __name__ == "__main__":
    main()

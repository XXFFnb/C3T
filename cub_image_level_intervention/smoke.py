"""Small CPU checks, with an optional single real, duplicate-containing native batch."""
import argparse
import hashlib
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import annotations
from .common import ARMS, BUDGETS, ReadOnlyGuard, read_rows, sha
from .evaluate import (cached_endpoint, cached_inputs, fixed_inputs, prepare_runtime, replaced_logits,
                       run_endpoint, verify_forward_sources, write_results)
from .metrics import add_proxy_diagnostics, concept_metrics, rank_concepts, selected_masks, summarize, task_row
from .report import REPORT, publish


def test_annotated_ranges(out):
    path = out/"mixed.txt"
    block = (b"2 1 0 4 1\n2 1 1 3 2\n2 2 1 4 1\n2 2 0 4 1\n"
             b"2 3 0 1 2\n2 4 0 2 2\n2 5 1 3 1\n2 6 1 4 1\n2 6 1 4 2\n")
    prefix, suffix = b"1 PRIVATE OUT-OF-SCOPE\n", b"3 PRIVATE OUT-OF-SCOPE\n"
    path.write_bytes(prefix + block + suffix)
    spans = {r["image_id"]:r for r in annotations.index_authorized_ranges(path,{2})}
    assert spans == {2: dict(image_id=2,offset=len(prefix),length=len(block),sha256=hashlib.sha256(block).hexdigest())}
    slots = {i+1:i for i in range(7)}
    real_pread = os.pread
    with path.open("rb",buffering=0) as f, patch.object(os,"pread",wraps=real_pread) as read:
        truth,valid,conflicts = annotations.read_annotated_image(f,spans,2,slots)
        try:
            annotations.read_annotated_image(f,spans,3,slots)
        except RuntimeError as e:
            assert "outside authorized" in str(e)
        else:
            raise AssertionError("foreign image accepted")
        read.assert_called_once_with(f.fileno(),len(block),len(prefix))
    assert truth.tolist() == [0,-1,-1,-1,-1,1,-1] and valid.tolist() == [True,False,False,False,False,True,False]
    assert conflicts == 1
    for bad in (b"2 1 2 4 1",b"2 1 1 5 1",b"3 1 1 4 1"):
        try:
            annotations.parse_responses(bad,2,slots)
        except RuntimeError:
            continue
        raise AssertionError("illegal annotation accepted")


def test_selection_and_head():
    import torch
    p = np.array([[.25,.75,.375,.625,.5,.2],[.4]*6,[.5]*6],np.float32)
    valid = np.array([[1,1,1,1,0,0],[0,0,0,0,0,1],[0]*6],bool)
    truth = np.where(valid, np.array([[1,0,0,1,0,0],[0]*6,[0]*6]), -1)
    proxy = np.zeros_like(truth)
    ranked = rank_concepts(p,valid)
    assert ranked.tolist() == [[2,3,0,1,-1],[5,-1,-1,-1,-1],[-1]*5]
    primary = selected_masks(ranked,valid)
    masks = add_proxy_diagnostics(primary,truth,proxy)
    for k in BUDGETS:
        all_slots,agree,disagree = [masks[k,g] for g in ("all_selected","proxy_agree","proxy_disagree")]
        np.testing.assert_array_equal(agree | disagree,all_slots)
        assert not (agree & disagree).any()
        np.testing.assert_array_equal(all_slots.sum(1),np.minimum(k, valid.sum(1)))
    assert masks[3,"proxy_agree"][0].sum() == 1  # agree slots outside the original selection cannot fill it.
    assert not masks[5,"all_selected"][2].any()
    t = torch.from_numpy(p)
    positive = torch.arange(18,dtype=torch.float32).reshape(3,6,1)
    negative = -positive
    head = torch.tensor([[1.,2.,3.,4.,5.,6.],[-1.,1.,-1.,1.,-1.,1.]])
    bias = torch.tensor([.5,-.5])
    base = replaced_logits(t,positive,negative,head,bias,torch.tensor(truth).float(),torch.zeros_like(t,dtype=torch.bool))
    mask = masks[3,"all_selected"]
    new = replaced_logits(t,positive,negative,head,bias,torch.tensor(truth).float(),torch.from_numpy(mask))
    # Sum the classifier's contributions for only the replaced coordinates.
    expected = ((np.where(mask,truth-p,0)*(positive-negative).numpy()[:,:,0]) @ head.numpy().T)
    np.testing.assert_allclose((new-base).numpy(),expected,atol=2e-5)
    np.testing.assert_array_equal(new[2],base[2])
    np.testing.assert_array_equal(t,p)


def test_metrics_and_exports(out):
    y = np.array([0,1,0,1])
    before,after = np.array([1,1,0,0]),np.array([0,0,0,1])
    mask = np.array([[1],[1],[0],[1]],bool)
    row = task_row(y,before,after,mask)
    assert (row["corrected"],row["new_errors"],row["gain_pp"])==(2,1,25)
    assert task_row(y,after,before,mask)["gain_pp"] == -25
    truth = np.array([[1,0,-1],[0,0,-1],[1,0,-1]])
    probs = np.array([[.5,.1,.99],[.9,.1,.99],[.1,.1,.99]])
    concept = concept_metrics(probs,truth,truth>=0)
    np.testing.assert_allclose([concept["concept_accuracy_pct"],concept["concept_macro_f1_pct"],
                                concept["concept_balanced_accuracy_pct"],concept["coverage_pct"]],
                               [100*4/6,25,25,100*6/9])
    assert (concept["macro_f1_concepts"],concept["balanced_accuracy_concepts"]) == (2,1)
    assert concept_metrics(probs,truth,np.zeros_like(truth,dtype=bool))["concept_macro_f1_pct"] is None
    rows = []
    for seed in range(4):
        for arm in ARMS:
            rows.append(dict(scope="concept",k=0,method=arm,seed=seed,**concept))
            for k in BUDGETS:
                for scope in ("all_selected","proxy_agree","proxy_disagree"):
                    pred = after if arm=="D" and seed in (0,1) else before
                    rows.append(dict(scope=scope,k=k,method=arm,seed=seed,**task_row(y,before,pred,mask)))
    summary,paired = summarize(rows)
    diff = next(r for r in paired if (r["scope"],r["k"],r["target"],r["baseline"],r["metric"]) ==
                ("all_selected",1,"D","B","gain_pp"))
    np.testing.assert_allclose([diff[f"FT{i}"] for i in range(4)],[25,25,0,0])
    np.testing.assert_allclose([diff["mean"],diff["sample_sd"]],[12.5,np.std([25,25,0,0],ddof=1)])
    assert len(rows)==160 and len(summary)==40
    audit = dict(status="COMPLETE",images=len(y),certainty4_conflicting_slots=0,
                 replay={f"seed{s}_{a}":dict(max_abs_logits=0.,max_abs_probabilities=0.) for s in range(4) for a in ARMS})
    write_results(out,rows,[{"model_slot":0,"valid_positive":2}],[{"seed":0,"slot_rank1":0}],audit)
    with zipfile.ZipFile(out/"CUB_IMAGE_LEVEL_INTERVENTION.zip") as bundle:
        assert bundle.testzip() is None and set(bundle.namelist()) == set(audit["artifact_sha256"]) | {"audit.json"}
    assert all(sha(out/name)==digest for name,digest in audit["artifact_sha256"].items())
    regenerated = out/"regenerated"
    regenerated.mkdir()
    publish(regenerated,read_rows(out/"metrics_summary.csv"),read_rows(out/"paired_comparisons.csv"),audit)
    assert (regenerated/REPORT).read_text() == (out/REPORT).read_text()
    assert (out/"intervention_curve.pdf").read_bytes().startswith(b"%PDF-")
    assert "Paired differences" in (out/REPORT).read_text()
    tex = (out/"image_level_intervention.tex").read_text()
    assert tex.count(r"\begin{table*}") == tex.count(r"\end{table*}") == 6 and r"$\pm$" in tex
    assert tex.count("{") == tex.count("}") and r"\includegraphics" in tex


def real_batch(info,seal):
    official,keep,mapping = annotations.metadata()
    ids,y,proxy,reliable,pool,dino,receipt = cached_inputs()
    assert ids.tolist()==[r["image_id"] for r in official] and reliable.all()
    verify_forward_sources(seal)
    ranges = annotations.verified_ranges(ids[keep])
    slots = {r["raw_attribute_id"]:r["model_slot"] for r in mapping}
    assert len(slots)==112 and 3310 not in ranges and 10474 not in ranges
    # Seed and original batch are fixed independently of any metric. This batch exercises the excluded lane.
    first_duplicate = np.flatnonzero(ids=="3310").item()
    start = first_duplicate//16*16
    block = slice(start,start+16)
    retained = keep[block]
    batch_ids = ids[block][retained]
    assert len(batch_ids)==15
    with annotations.SOURCE.open("rb",buffering=0) as f:
        parsed = [annotations.read_annotated_image(f,ranges,int(i),slots) for i in batch_ids]
    truth = np.stack([r[0] for r in parsed])
    valid = np.stack([r[1] for r in parsed])
    p_ref,l_ref = cached_endpoint("seed0_B",seal,ids,y)
    selected = selected_masks(rank_concepts(p_ref[block][retained],valid),valid)
    masks = add_proxy_diagnostics(selected,truth,proxy[y[block][retained]])
    _,before,_,receipt = run_endpoint("seed0_B",info["seed0_B"],pool[block],dino[block],retained,
                                      (p_ref[block],l_ref[block]),truth,masks,receipt)
    np.testing.assert_array_equal(before,l_ref[block][retained].argmax(1))
    print(f'Real FT0/B smoke: {len(before)} retained images, one excluded lane, '
          f'max abs logit={receipt["max_abs_logits"]:.3g}, probability={receipt["max_abs_probabilities"]:.3g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-batch",action="store_true")
    args = parser.parse_args()
    info,seal,allowed = fixed_inputs() if args.real_batch else ({},{},set())
    with tempfile.TemporaryDirectory(prefix="cub-image-intervention-smoke-") as tmp:
        out = Path(tmp)
        prepare_runtime(out)
        guard = ReadOnlyGuard(out,allowed)
        enabled = True
        sys.addaudithook(lambda event, args: guard.hook(event,args) if enabled else None)
        try:
            test_annotated_ranges(out)
            test_selection_and_head()
            test_metrics_and_exports(out)
            if args.real_batch:
                real_batch(info,seal)
        finally:
            enabled = False
    print("PASS CPU smoke, including CSV, PDF and LaTeX rendering")


if __name__ == "__main__":
    main()

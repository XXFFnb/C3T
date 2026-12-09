"""Owner-run frozen-DINO TRAIN-only 200-class probe, fixed final epoch100."""
import sys
sys.dont_write_bytecode=True
import argparse
import time
import traceback

from .method import (PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,setup,config,init_run,Guard,load_train,runtime,environment)


def execute(output,c,source,device_name):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.audit import torch_new
    guard=Guard(c,source,output)
    rows,labels,_,concepts,_=load_train(c,source,guard,output)
    del concepts
    meta=read_json(output/"teacher/train_features_audit.json")
    feature_path=output/"teacher/TRAIN_features.npz"
    require(meta["status"]=="COMPLETE" and sha(feature_path)==meta["features_sha256"]
            and sha(output/"TRAIN_manifest.csv")==meta["manifest_sha256"]
            and sha(output/"teacher/assets/official_identity.json")==meta["official_identity_sha256"],"feature origin mismatch")
    audit_path=output/"teacher/probe_audit.json"
    if audit_path.is_file():
        audit=read_json(audit_path)
        require(audit["status"]=="COMPLETE" and audit["epoch"]==100 and audit["optimizer_updates"]==1900
            and sha(output/"teacher/probe_epoch100.pt")==audit["checkpoint_sha256"]
            and sha(output/"teacher/TRAIN_logits.npz")==audit["train_logits_sha256"]
            and audit["features_sha256"]==meta["features_sha256"]
            and audit["official_identity_sha256"]==meta["official_identity_sha256"],"probe completion changed")
        print("REUSE_FIXED_FINAL_PROBE additional_updates=0",flush=True)
        return
    require(not (output/"teacher/probe_started.json").exists(),"partial probe cannot resume or overwrite; use a new --run-tag")
    with np.load(feature_path,allow_pickle=False) as data:
        features=data["features"]
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
    require(features.shape==(4796,768) and features.dtype==np.float32 and np.isfinite(features).all(),"invalid frozen features")
    device=runtime(device_name)
    require(environment(device)==meta["environment"],"teacher feature/probe environment changed")
    probe=torch.nn.Linear(768,200).to(device)
    p=c["teacher"]["probe"]
    optimizer=torch.optim.AdamW(probe.parameters(),lr=p["lr"],weight_decay=p["weight_decay"],
                               betas=tuple(p["betas"]),eps=p["eps"])
    x=torch.from_numpy(features).to(device)
    y=torch.from_numpy(labels).to(device)
    require(not x.requires_grad and sum(v.numel() for v in probe.parameters())==153800,"probe is not200class linear")
    json_new(output/"teacher/probe_started.json",dict(protocol=PROTOCOL,features_sha256=meta["features_sha256"],
        official_identity_sha256=meta["official_identity_sha256"],config=p,VAL_opened=False,TEST_opened=False))
    rng=np.random.RandomState(p["shuffle_seed"])
    exposures=np.zeros(4796,np.int64)
    curves=[]
    steps=0
    started=time.perf_counter()
    for epoch in range(1,101):
        order=rng.permutation(4796)
        loss_sum=correct=0
        for start in range(0,4796,256):
            indices=order[start:start+256]
            idx=torch.as_tensor(indices,device=device)
            optimizer.zero_grad(set_to_none=True)
            logits=probe(x[idx])
            loss=F.cross_entropy(logits,y[idx])
            require(torch.isfinite(loss),"nonfinite probe CE")
            loss.backward()
            require(all(v.grad is not None and torch.isfinite(v.grad).all() for v in probe.parameters()),"invalid probe gradients")
            optimizer.step()
            require(all(torch.isfinite(v).all() for v in probe.parameters()),"nonfinite probe parameters")
            loss_sum+=float(loss.detach())*len(indices)
            correct+=int((logits.argmax(1)==y[idx]).sum())
            exposures[indices]+=1
            steps+=1
        require(np.all(exposures==epoch) and steps==epoch*19,"probe data/update budget mismatch")
        curves.append(dict(epoch=epoch,optimizer_updates=steps,online_TRAIN_CE=loss_sum/4796,
                           online_TRAIN_accuracy=correct/4796))
        if epoch%10==0:
            print("PROBE_EPOCH",epoch,"/100; VAL unopened",flush=True)
    require(steps==1900 and all(int(optimizer.state[v]["step"].item())==1900 for v in probe.parameters()),
            "probe optimizer step mismatch")
    probe.eval().requires_grad_(False)
    with torch.no_grad():
        cached=torch.cat([probe(x[start:start+256]) for start in range(0,4796,256)]).cpu().numpy()
    checkpoint=output/"teacher/probe_epoch100.pt"
    torch_new(checkpoint,dict(state_dict={k:v.detach().cpu().clone() for k,v in probe.state_dict().items()},
        protocol=PROTOCOL,epoch=100,global_step=1900,input_features_sha256=meta["features_sha256"],
        official_identity_sha256=meta["official_identity_sha256"],probe_config=p,train_sha256=c["train_sha256"]))
    logits_path=output/"teacher/TRAIN_logits.npz"
    npz_new(logits_path,logits=cached,labels=labels,image_ids=np.asarray([r["image_id"] for r in rows]))
    csv_new(output/"teacher/probe_epoch_curves.csv",curves)
    npz_new(output/"teacher/probe_image_exposures.npz",counts=exposures,image_ids=np.asarray([r["image_id"] for r in rows]))
    reliable=cached.argmax(1)==labels
    guard.clean()
    json_new(audit_path,dict(status="COMPLETE",epoch=100,optimizer_updates=1900,TRAIN_images=4796,
        features_sha256=meta["features_sha256"],official_identity_sha256=meta["official_identity_sha256"],
        checkpoint_sha256=sha(checkpoint),train_logits_sha256=sha(logits_path),
        teacher_TRAIN_accuracy=float(reliable.mean()),reliable_images=int(reliable.sum()),
        skipped_for_evidence=int((~reliable).sum()),probe_parameters=153800,
        encoder_loaded_or_updated_in_probe_training=False,VAL_opened=False,TEST_opened=False,
         best_checkpoint_selection=False,probe_config=p,environment=environment(device),seconds=time.perf_counter()-started))
    print("PROBE_COMPLETE fixed_epoch100 TRAIN_accuracy",float(reliable.mean()),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args=parser.parse_args()
    output=setup(args.run_tag)
    try:
        c,source=config()
        init_run(output,c)
        execute(output,c,source,args.device)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_probe_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),no_resume=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

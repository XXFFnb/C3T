"""Owner-run official teacher asset preparation and TRAIN-only feature extraction."""
import sys
sys.dont_write_bytecode=True
import argparse
from pathlib import Path
import stat
import time
import traceback
import urllib.request
from urllib.parse import urlparse
import zipfile

from .method import (COMMIT,PROTOCOL,WEIGHTS_URL,require,sha,read_json,json_new,npz_new,setup,config,
                     init_run,Guard,load_train,runtime,environment,load_encoder,teacher_features)


def download(url,target):
    require(not target.exists() and not target.with_suffix(target.suffix+".part").exists(),"download target exists")
    print("OFFICIAL_DOWNLOAD_START",url,flush=True)
    partial=target.with_suffix(target.suffix+".part")
    with urllib.request.urlopen(url,timeout=120) as response:
        require(urlparse(response.geturl()).hostname==urlparse(url).hostname,"unexpected official download redirect")
        length=response.headers.get("Content-Length")
        size=0
        with partial.open("xb") as stream:
            while True:
                block=response.read(1048576)
                if not block:
                    break
                stream.write(block)
                size+=len(block)
                if size%52428800 < len(block):
                    print("OFFICIAL_DOWNLOAD_BYTES",size,flush=True)
        require(not length or size==int(length),"incomplete official download")
    partial.rename(target)
    print("OFFICIAL_DOWNLOAD",target,"bytes",size,flush=True)


def prepare_official(output,c):
    assets=output/"teacher/assets"
    identity=assets/"official_identity.json"
    if identity.is_file():
        saved=read_json(identity)
        require(saved["commit"]==COMMIT and saved["weight_url"]==WEIGHTS_URL
                and sha(assets/"dinov2_vitb14_pretrain.pth")==saved["weights_sha256"],"official assets changed")
        for relative,digest in saved["source_sha256"].items():
            require(sha(assets/"repo"/relative)==digest,"official source changed")
        print("OFFICIAL_ASSETS_ALREADY_REGISTERED",identity,flush=True)
        return
    assets.mkdir(parents=True,exist_ok=False)
    archive=assets/"official_source.zip"
    download(c["teacher"]["archive_url"],archive)
    repo=assets/"repo"
    repo.mkdir()
    expected="dinov2-"+COMMIT
    with zipfile.ZipFile(archive) as packed:
        for member in packed.infolist():
            path=Path(member.filename)
            require(path.parts and path.parts[0]==expected and not stat.S_ISLNK(member.external_attr>>16),
                    "unexpected official archive member")
            relative=Path(*path.parts[1:])
            target=(repo/relative).resolve()
            require(target.is_relative_to(repo.resolve()),"archive escapes isolated repo")
            if member.is_dir():
                target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(packed.read(member))
    weights=assets/"dinov2_vitb14_pretrain.pth"
    download(WEIGHTS_URL,weights)
    source_hashes={p.relative_to(repo).as_posix():sha(p) for p in repo.rglob("*.py")}
    source_hashes["LICENSE"]=sha(repo/"LICENSE")
    json_new(identity,dict(status="OFFICIAL_HTTPS_ASSETS_REGISTERED",repository=c["teacher"]["repository"],
        commit=COMMIT,archive_url=c["teacher"]["archive_url"],archive_sha256=sha(archive),
        weight_url=WEIGHTS_URL,weights_sha256=sha(weights),source_sha256=source_hashes,
        architecture="dinov2_vitb14",pretraining="LVD142M",pretrained_classification_head=False,
        published_expected_weight_sha256=None,
        authentication_scope="official HTTPS download provenance; locally measured SHA binds later stages, not a published checksum"))
    print("OFFICIAL_ASSETS_READY",identity,flush=True)


def extract(output,c,source,device_name):
    import numpy as np
    from concept_consistent_reweight.audit import state_sha
    guard=Guard(c,source,output)
    rows,labels,permission,concepts,_=load_train(c,source,guard,output)
    del concepts
    meta_path=output/"teacher/train_features_audit.json"
    cache=output/"teacher/TRAIN_features.npz"
    if meta_path.is_file():
        meta=read_json(meta_path)
        require(meta["status"]=="COMPLETE" and sha(cache)==meta["features_sha256"]
                 and sha(output/"teacher/assets/official_identity.json")==meta["official_identity_sha256"]
                 and sha(output/"TRAIN_manifest.csv")==meta["manifest_sha256"],
                "teacher feature cache changed")
        print("REUSE_COMPLETE_TRAIN_FEATURES",cache,flush=True)
        return
    require(not cache.exists(),"partial feature extraction; preserve records and use a new --run-tag")
    device=runtime(device_name)
    started=time.perf_counter()
    model,identity=load_encoder(output,c,device)
    before=state_sha(model.state_dict())
    values=teacher_features(model,rows,c,device)
    require(state_sha(model.state_dict())==before and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "frozen DINO encoder changed")
    npz_new(cache,features=values,labels=labels,image_ids=np.asarray([r["image_id"] for r in rows]))
    guard.clean()
    json_new(meta_path,dict(status="COMPLETE",protocol=PROTOCOL,split="TRAIN",images=4796,feature_dim=768,
        features_sha256=sha(cache),manifest_sha256=sha(output/"TRAIN_manifest.csv"),train_sha256=c["train_sha256"],
        official_identity_sha256=sha(output/"teacher/assets/official_identity.json"),
        encoder_weights_sha256=identity["weights_sha256"],encoder_state_sha256=before,encoder_frozen_unchanged=True,
        feature_key="x_norm_clstoken",additional_feature_L2_normalization=False,VAL_opened=False,TEST_opened=False,
         source_preprocess=c["teacher"]["preprocess"],environment=environment(device),
         seconds=time.perf_counter()-started))
    print("TRAIN_FEATURES_COMPLETE",cache,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-official",action="store_true",help="owner-only downloads; no model or CUB data loading")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args=parser.parse_args()
    output=setup(args.run_tag)
    try:
        c,source=config()
        init_run(output,c)
        if args.prepare_official:
            prepare_official(output,c)
        else:
            extract(output,c,source,args.device)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_teacher_features_"+str(time.time_ns())+".json"),
            dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),
                 no_alternative_model=True,no_random_feature_fallback=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

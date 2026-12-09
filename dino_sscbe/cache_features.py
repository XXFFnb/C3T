"""Owner-only TRAIN canonical/flip DINO cache. No student training and no VAL."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .method import (PROTOCOL,ROOT,require,sha,read_json,json_new,csv_new,npz_new,setup,config,init_run,
                     Guard,load_train,runtime,environment,certify_origin,load_dino,
                     flipped_dino_features,load_feature_cache)


def execute(output,c,source,device_name):
    import numpy as np
    from concept_consistent_reweight.audit import state_sha
    from rced.method import teacher_features
    guard = Guard(c,source,output)
    rows,labels,permission,concepts,_ = load_train(c,source,guard,output)
    del concepts
    origin,identity,original_audit = certify_origin(c,output)
    path = output/"TRAIN_DINO_views.npz"
    if (output/"TRAIN_DINO_cache_audit.json").exists():
        _,audit = load_feature_cache(output,c,rows,labels)
        guard.clean()
        print("REUSE_COMPLETE_TRAIN_CACHE extra_DINO_forwards=0",path,flush=True)
        return
    require(not path.exists(),"partial cache without completion receipt; preserve files and request repair")
    device = runtime(device_name)
    started = time.perf_counter()
    with np.load(origin/"teacher/TRAIN_features.npz",allow_pickle=False) as original:
        np.testing.assert_array_equal(original["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(original["labels"],labels)
        primary = original["features"]
    require(primary.shape == (4796,768) and primary.dtype == np.float32 and np.isfinite(primary).all(),
            "original unflipped cache is not the certified768-D float32 TRAIN features")
    encoder,meta = load_dino(c,output,device)
    # Identity/preprocessing replay on the original first64 TRAIN images only.
    replay = teacher_features(encoder,rows[:64],c,device)
    np.testing.assert_allclose(replay,primary[:64],atol=3e-5,rtol=1e-5)
    flipped = flipped_dino_features(encoder,rows,c,device)
    require(state_sha(encoder.state_dict()) == meta["encoder_state_sha256"]
            and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),
            "frozen official encoder changed while caching")
    npz_new(path,image_ids=np.asarray([r["image_id"] for r in rows]),labels=labels,
        image_sha256=np.asarray([r["image_sha256"] for r in rows]),primary=primary,flipped=flipped)
    csv_new(output/"TRAIN_DINO_view_identity.csv",(
        dict(global_index=i,image_id=row["image_id"],class_id=int(labels[i]),physical_key=row["physical_key"],
             image_sha256=row["image_sha256"],primary_cache_row=i,flipped_cache_row=i,
             primary_content="RGB_CenterCrop299",flipped_content="RGB_CenterCrop299_then_horizontal_flip")
        for i,row in enumerate(rows)))
    guard.clean()
    json_new(output/"TRAIN_DINO_cache_audit.json",dict(status="COMPLETE",protocol=PROTOCOL,images=4796,
        feature_dim=768,cache_sha256=sha(path),manifest_sha256=sha(output/"TRAIN_manifest.csv"),
        original_TRAIN_features_sha256=original_audit["features_sha256"],
        original_audit_sha256=sha(origin/"teacher/train_features_audit.json"),
        certified_original_TRAIN_feature_audit=original_audit,official_encoder_identity=identity,
        official_identity_sha256=c["dino"]["identity_sha256"],weights_sha256=identity["weights_sha256"],
        encoder_state_sha256=meta["encoder_state_sha256"],frozen_encoder_unchanged=True,
        primary_reused_from_certified_RCED=True,original_first64_replay_max_abs_error=float(np.abs(replay-primary[:64]).max()),
        new_flipped_image_forwards=4796,extra_original_replay_forwards=64,
        original_and_flipped_rows_bound_by_image_id_and_SHA=True,
        TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False,environment=environment(device),
        seconds=time.perf_counter()-started))
    print("TRAIN_CACHE_COMPLETE",path,"VAL unopened",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source = config()
        init_run(output,c)
        execute(output,c,source,args.device)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_cache_"+str(time.time_ns())+".json"),
                 dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),
                      no_download_or_model_substitution=True,VAL_opened=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

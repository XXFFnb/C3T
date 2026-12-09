"""Owner-only real final-layer DINO patch extraction; TRAIN only from this CLI."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,csv_new,npz_new,
    setup,config,init_run,Guard,load_train,runtime,environment,load_B_cache,load_patch_cache)


def extract_patches(output,directory,c,rows,reference_cls,split,device,guard):
    """One official DINO forward per image/view. Never reconstruct flip tokens from the unflipped grid."""
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import make_views
    from concept_consistent_reweight.audit import state_sha
    from dino_sscbe.method import load_dino
    require(split == "TRAIN" and guard.phase == "TRAIN_ONLY","only TRAIN patch tokens may be cached")
    views = ["primary","flipped"]
    require(set(reference_cls) == set(views),"CLS replay view mismatch")
    if (directory/"cache_audit.json").exists():
        arrays,audit = load_patch_cache(output,c,rows,split)
        require(audit["environment"] == environment(device),"cached patch environment changed")
        del arrays
        return audit
    require(not directory.exists(),"partial patch cache preserved; do not overwrite or fabricate completion")
    directory.mkdir()
    started = time.perf_counter()
    encoder,meta = load_dino(c,output,device)
    require(encoder.patch_size == 14 and encoder.embed_dim == 768 and encoder.num_register_tokens == 0
        and isinstance(encoder.head,torch.nn.Identity) and not encoder.training
        and all(not p.requires_grad for p in encoder.parameters()),"not frozen official headless ViT-B/14")
    before = state_sha(encoder.state_dict())
    source_path = ROOT/c["dino"]["origin_run"]/"teacher/assets/repo/dinov2/models/vision_transformer.py"
    require(sha(source_path) == "7799a260f2d7d0fe197331d08502fb8c542f9b7424723650f6a39b64fa2639ea",
            "official forward_features patch extraction source changed")
    class Views(Dataset):
        def __init__(self,view):
            self.view = view
            self.crop = make_views(c)[0]
            self.post = transforms.Compose([
                transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
                transforms.ToTensor(),transforms.Normalize(c["teacher"]["mean"],c["teacher"]["std"])])
        def __len__(self):
            return len(rows)
        def __getitem__(self,i):
            with Image.open(rows[i]["path"]) as stream:
                image = self.crop(stream.convert("RGB"))
            if self.view == "flipped":
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return i,self.post(image)
    records,view_audits,files = [],{},{}
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for view in views:
        temporary = directory/(view+".npy.part")
        mmap = np.lib.format.open_memmap(temporary,mode="w+",dtype=np.float32,shape=(len(rows),256,768))
        loader = DataLoader(Views(view),batch_size=64,shuffle=False,num_workers=0,
            generator=torch.Generator().manual_seed(830031))
        maximum_cls_error = 0.
        with torch.no_grad():
            for step,(indices,images) in enumerate(loader):
                ix = indices.numpy()
                np.testing.assert_array_equal(ix,np.arange(step*64,step*64+len(ix)))
                values = encoder.forward_features(images.to(device))
                require(isinstance(values,dict) and "x_norm_patchtokens" in values and "x_norm_clstoken" in values,
                        "official model exposes no true patch tokens; no fallback")
                tokens,cls = values["x_norm_patchtokens"],values["x_norm_clstoken"]
                require(tokens.shape == (len(ix),256,768) and cls.shape == (len(ix),768)
                    and tokens.dtype == torch.float32 and not tokens.requires_grad
                    and torch.isfinite(tokens).all() and torch.isfinite(cls).all(),
                    "invalid actual final-layer patch tokens")
                token_array,cls_array = tokens.cpu().numpy(),cls.cpu().numpy()
                # Same final forward produces BOTH outputs; replay binds crop/flip/ID/weights to successful B.
                np.testing.assert_allclose(cls_array,reference_cls[view][ix],atol=3e-5,rtol=1e-5)
                maximum_cls_error = max(maximum_cls_error,float(np.abs(cls_array-reference_cls[view][ix]).max()))
                require(not np.any(np.all(token_array == cls_array[:,None,:],axis=(1,2))),
                        "CLS was broadcast in place of actual patch tokens")
                mmap[ix] = token_array
                mean = token_array.astype(np.float64).mean(1)
                actual_cls = cls_array.astype(np.float64)
                denominator = np.linalg.norm(mean,axis=1)*np.linalg.norm(actual_cls,axis=1)
                cosine = np.divide((mean*actual_cls).sum(1),denominator,out=np.zeros(len(ix)),where=denominator>0)
                spatial_variance = token_array.astype(np.float64).var(axis=1).mean(axis=1)
                distance = np.linalg.norm(mean-actual_cls,axis=1)
                for j,index in enumerate(ix):
                    records.append(dict(split=split,view=view,cache_row=int(index),image_id=rows[index]["image_id"],
                        class_id=rows[index]["label"],image_sha256=rows[index]["image_sha256"],
                        mean_patch_to_CLS_cosine=float(cosine[j]),mean_patch_to_CLS_L2=float(distance[j]),
                        spatial_token_variance=float(spatial_variance[j]),
                        all_patch_tokens_identical=bool(np.all(token_array[j] == token_array[j,:1])),
                        max_abs_replayed_CLS_error=float(np.abs(cls_array[j]-reference_cls[view][index]).max())))
                if (step+1)%10 == 0 or step+1 == len(loader):
                    print(split,view,"TRUE_PATCH_TOKENS",min((step+1)*64,len(rows)),"/",len(rows),flush=True)
        mmap.flush()
        del mmap
        final = directory/(view+".npy")
        temporary.rename(final)
        files[view] = sha(final)
        view_audits[view] = dict(images=len(rows),shape=[len(rows),256,768],dtype="float32",
            CLS_replay_max_abs_error=maximum_cls_error,CLS_replay_atol=3e-5,CLS_replay_rtol=1e-5,
            flip_applied_to_RGB_before_encoder=(view=="flipped"),
            tokens_reused_or_grid_reversed_instead_of_actual_forward=False)
    require(state_sha(encoder.state_dict()) == before == c["dino"]["encoder_state_sha256"]
            and all(not p.requires_grad and p.grad is None for p in encoder.parameters()),"DINO changed during caching")
    csv_new(directory/"patch_vs_CLS_by_image.csv",records)
    npz_new(directory/"image_identity.npz",image_ids=np.asarray([r["image_id"] for r in rows]),
        labels=np.asarray([r["label"] for r in rows],np.int64),
        image_sha256=np.asarray([r["image_sha256"] for r in rows]))
    torch.cuda.synchronize(device)
    audit = dict(status="COMPLETE",protocol=PROTOCOL,split=split,images=len(rows),views=views,
        source_key="x_norm_patchtokens",source="official DinoVisionTransformer.forward_features:261-270",
        official_source_sha256=sha(source_path),official_identity_sha256=c["dino"]["identity_sha256"],
        weights_sha256=c["dino"]["weights_sha256"],encoder_state_sha256=before,frozen_encoder_unchanged=True,
        token_shape_per_image=[256,768],grid=[16,16],final_normalization="official self.norm after all transformer blocks",
        files_sha256=files,identity_sha256=sha(directory/"image_identity.npz"),
        token_vs_CLS_diagnostics_sha256=sha(directory/"patch_vs_CLS_by_image.csv"),
        input="same_RGB_CenterCrop299_content_then_actual_view_flip_then_Resize224_BICUBIC_ImageNetNormalize",
        image_forwards=len(rows)*len(views),view_audits=view_audits,environment=environment(device),
        payload_bytes=len(rows)*len(views)*256*768*4,
        TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False,used_for_training=True,
        TRAIN_manifest_sha256=sha(output/"TRAIN_manifest.csv"),
        reference_B_CLS_cache_sha256=c["reference_B"]["TRAIN_cache_sha256"],
        training_source_sha256=read_json(output/"RUN.json")["training_source_sha256"],
        seconds=time.perf_counter()-started,peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)))
    guard.clean()
    json_new(directory/"cache_audit.json",audit)
    del encoder
    torch.cuda.empty_cache()
    return audit


def execute(output,c,source,device_name):
    guard = Guard(c,source,output)
    rows,labels,_,_,_ = load_train(c,source,guard,output)
    cls,b_audit = load_B_cache(output,c,rows,labels)
    device = runtime(device_name)
    require(environment(device) == b_audit["environment"],"same certified B environment required")
    audit = extract_patches(output,output/"patch_cache",c,rows,cls,"TRAIN",device,guard)
    guard.clean()
    print("TRAIN_PATCH_CACHE_COMPLETE",output/"patch_cache","image_forwards",audit["image_forwards"],
          "VAL unopened; optimizer_updates=0",flush=True)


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
            dict(status="STOPPED",error=repr(error),traceback=traceback.format_exc(),no_synthetic_or_CLS_token_fallback=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

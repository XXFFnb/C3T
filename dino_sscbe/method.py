"""Isolated DINO-SSCBE utilities. All executable work belongs to the owner's CLI."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import os
from pathlib import Path

from rced.method import (PINS as F0_PINS, sha, read_json, json_new, csv_new, npz_new,
                         runtime, environment, rng_sha, load_train,
                         Guard as OriginalGuard, load_encoder as original_dino_loader)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "dino-sscbe-cub-seed0-fixed-v1"
FILES = ("method.py","cache_features.py","train.py","evaluate.py","protocol.json","README_RUN_BY_OWNER.md")
NATIVE_PREFIXES = ("concept_context_generators.","concept_prob_generators.","c2y_model.")
DEPENDENCIES = dict(F0_PINS)
DEPENDENCIES["rced/method.py"] = "11e8cf4e1a4f02b7832199a4270de63b6b7261e15db1b56564a4ed742d3e378d"


def require(condition,message):
    if not bool(condition):
        raise RuntimeError("DINO-SSCBE STOP: "+message)


def setup(run_tag=None,run_dir=None):
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    if run_dir is None:
        require(not run_tag or len(run_tag)<=64 and all(c.isascii() and (c.isalnum() or c in "_-") for c in run_tag),
                "run-tag changes only the output folder")
        output = PACKAGE/"runs"/("seed0"+("_"+run_tag if run_tag else ""))
    else:
        output = Path(run_dir)
        if not output.is_absolute():
            output = ROOT/output
    output = output.resolve()
    require(output.parent == (PACKAGE/"runs").resolve(),"output must be inside dino_sscbe/runs")
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def config():
    c = read_json(PACKAGE/"protocol.json")
    base = read_json(ROOT/"concept_consistent_reweight/reference/F0_protocol.json")
    require(all(c.get(k) == v for k,v in base.items() if k not in {"protocol","arms"}),
            "authenticated F0 contract changed")
    for name,digest in DEPENDENCIES.items():
        require(sha(ROOT/name) == digest,"original dependency changed: "+name)
    require(c["protocol"] == PROTOCOL and c["arms"] == ["A","B"] and c["seed"] == 0
            and c["adapter_lr"] == .0001 and c["steps_per_epoch"] == 75 and c["total_updates"] == 1500,
            "fixed two-arm configuration changed")
    require(c["fusion_interface"] == "resnet34_avgpool512_residual_then_existing_frozen_fc1000"
            and c["adapter"] == dict(input_dim=768,output_dim=512,normalization="LayerNorm",norm_eps=1e-5,
                norm_elementwise_affine=True,norm_weight_init=1,norm_bias_init=0,linear_weight_init=0,linear_bias_init=0)
            and c["decision"] == dict(minimum_Overall_gain_pp_over_both_F0_and_A=1,
                Macro_F1_must_increase_over_both=True,any_concept_accuracy_decrease_is_reported_as_a_tradeoff=True,
                no_search_after_failure=True),"fixed adapter/interface/decision contract changed")
    require(c["teacher"]["mean"] == [.485,.456,.406] and c["teacher"]["std"] == [.229,.224,.225]
            and c["teacher"]["feature_batch_size"] == 64
            and c["teacher"]["commit"] == "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
            and c["teacher"]["architecture"] == "dinov2_vitb14"
            and c["teacher"]["features"] == "x_norm_clstoken","certified DINO preprocessing changed")
    require(c["historical_F0"] == dict(checkpoint="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt",
        checkpoint_sha256="95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5",
        protocol="concept-consistent-reweight-cub-fixed-v1",
        training_audit="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json",
        training_audit_sha256="2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c"),"wrong ordinary F0 reference")
    d = c["dino"]
    require(d["origin_run"] == "rced/runs/seed0"
            and d["identity_sha256"] == "da376d07a1cee6ec044457cefeacbecaf5b267140fade9cf493887a85cd4fb7f"
            and d["weights_sha256"] == "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
            and d["TRAIN_features_sha256"] == "a8afeec23b0f795da7fec492db4df44ecf3e677a110f0b139331b3c2ed49e8c4"
            and d["encoder_state_sha256"] == "c170efa1bc6b5c5bb270258fcf710c2a2c91f38d107afb87793d7c08bfe57561"
            and d["new_download_allowed"] is False,
            "not the completed R-CED official DINO identity")
    require(c["visual_reference"] == dict(name="HISTORICAL_DINO_LINEAR_PROBE_NON_CONCEPT_REFERENCE",
        audit="rced/runs/seed0/teacher/final_VAL_audit.json",predictions="rced/runs/seed0/teacher/final_VAL_logits.npz",
        predictions_sha256="8c834a32366e850d6a349a62cbd258ec5ece0a516cd2ca1326e9b1ee14e47d99",
        Overall=.8789649415692822),"historical non-concept reference changed")
    for record in (c["seed_sources"]["0"],c["historical_F0"]):
        require(sha(ROOT/record["checkpoint"]) == record["checkpoint_sha256"],"required C0/F0 checkpoint changed")
    return c,c["seed_sources"]["0"]


def sources():
    return {name:sha(ROOT/name) for name in list(DEPENDENCIES)+["dino_sscbe/"+f for f in FILES]}


def training_sources(values):
    return {k:v for k,v in values.items() if k not in {"dino_sscbe/evaluate.py","dino_sscbe/README_RUN_BY_OWNER.md"}}


def init_run(output,c):
    current = sources()
    path = output/"RUN.json"
    if path.exists():
        saved = read_json(path)
        require(saved["training_source_sha256"] == training_sources(current)
                and read_json(output/"resolved_protocol.json") == c,"frozen training source/config changed")
        return saved
    require(all(p.name == ".cache" or p.is_file() and p.name.startswith("failure_") and p.suffix == ".json"
                for p in output.iterdir()),"partial unregistered output; use a new --run-tag")
    json_new(output/"resolved_protocol.json",c)
    for name in current:
        target = output/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    record = dict(protocol=PROTOCOL,source_sha256=current,training_source_sha256=training_sources(current))
    json_new(path,record)
    return record


class Guard(OriginalGuard):
    def __init__(self,c,source,output):
        super().__init__(c,source,output)
        origin = ROOT/c["dino"]["origin_run"]
        for name in ("teacher/assets/official_identity.json","teacher/assets/dinov2_vitb14_pretrain.pth",
                     "teacher/TRAIN_features.npz","teacher/train_features_audit.json","TRAIN_manifest.csv"):
            self.allowed.add((origin/name).resolve())
        identity = read_json(origin/"teacher/assets/official_identity.json")
        require(sha(origin/"teacher/assets/official_identity.json") == c["dino"]["identity_sha256"],
                "official DINO identity file changed")
        for name in identity["source_sha256"]:
            path = (origin/"teacher/assets/repo"/name).resolve()
            require(path.is_relative_to((origin/"teacher/assets/repo").resolve()),"official source path escapes repo")
            self.allowed.add(path)
        # No R-CED student checkpoint/logit/semantic plan is admitted.
        for name in ("teacher/final_VAL_audit.json","teacher/final_VAL_logits.npz"):
            self.final.add((origin/name).resolve())


def certify_origin(c,output):
    origin = ROOT/c["dino"]["origin_run"]
    identity_path = origin/"teacher/assets/official_identity.json"
    identity = read_json(identity_path)
    meta = read_json(origin/"teacher/train_features_audit.json")
    require(sha(identity_path) == c["dino"]["identity_sha256"]
            and identity["weights_sha256"] == c["dino"]["weights_sha256"]
            and sha(origin/"teacher/assets/dinov2_vitb14_pretrain.pth") == c["dino"]["weights_sha256"],
            "certified official weights absent/changed; no download or replacement")
    require(meta["status"] == "COMPLETE" and meta["images"] == 4796 and meta["feature_dim"] == 768
            and meta["train_sha256"] == c["train_sha256"] and meta["VAL_opened"] is False
            and meta["TEST_opened"] is False and meta["encoder_frozen_unchanged"] is True
            and meta["official_identity_sha256"] == c["dino"]["identity_sha256"]
            and meta["encoder_state_sha256"] == c["dino"]["encoder_state_sha256"]
            and meta["features_sha256"] == c["dino"]["TRAIN_features_sha256"]
            and sha(origin/"teacher/TRAIN_features.npz") == meta["features_sha256"]
            and sha(output/"TRAIN_manifest.csv") == meta["manifest_sha256"]
            == sha(origin/"TRAIN_manifest.csv"),"DINO/TRAIN manifest/cache identity mismatch")
    return origin,identity,meta


def load_dino(c,output,device):
    from concept_consistent_reweight.audit import state_sha
    origin,identity,meta = certify_origin(c,output)
    require(environment(device) == meta["environment"],"certified DINO preprocessing/backend environment changed")
    model,actual = original_dino_loader(origin,c,device)
    require(actual == identity and state_sha(model.state_dict()) == meta["encoder_state_sha256"],
            "loaded DINO differs from the certified TRAIN encoder")
    return model,meta


def flipped_dino_features(model,rows,c,device):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import make_views
    class Flipped(Dataset):
        def __init__(self):
            self.crop = make_views(c)[0]
            self.post = transforms.Compose([
                transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
                transforms.ToTensor(),transforms.Normalize(c["teacher"]["mean"],c["teacher"]["std"])])
        def __len__(self):
            return len(rows)
        def __getitem__(self,i):
            with Image.open(rows[i]["path"]) as source:
                image = self.crop(source.convert("RGB"))
            return i,self.post(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    loader = DataLoader(Flipped(),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(830031))
    result = []
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            require(indices.tolist() == list(range(step*64,step*64+len(indices))),"flipped cache order drift")
            values = model.forward_features(images.to(device))["x_norm_clstoken"]
            require(values.shape == (len(indices),768) and torch.isfinite(values).all(),"invalid flipped DINO CLS")
            result.append(values.cpu().numpy())
            if (step+1)%10 == 0 or step+1 == len(loader):
                print("TRAIN_FLIPPED_DINO",min((step+1)*64,len(rows)),"/",len(rows),flush=True)
    return np.concatenate(result)


def load_feature_cache(output,c,rows,labels):
    import numpy as np
    path = output/"TRAIN_DINO_views.npz"
    audit = read_json(output/"TRAIN_DINO_cache_audit.json")
    require(audit["status"] == "COMPLETE" and sha(path) == audit["cache_sha256"]
            and audit["manifest_sha256"] == sha(output/"TRAIN_manifest.csv")
            and audit["official_identity_sha256"] == c["dino"]["identity_sha256"],
            "certified two-view TRAIN cache changed")
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        np.testing.assert_array_equal(data["image_sha256"],np.asarray([r["image_sha256"] for r in rows]))
        result = {k:data[k] for k in ("primary","flipped")}
    require(all(v.shape == (4796,768) and v.dtype == np.float32 and np.isfinite(v).all()
                for v in result.values()),"invalid TRAIN feature cache")
    return result,audit


def flip_mask(batch,c):
    """Reproduce the exact F0 RandomHorizontalFlip draw without consuming global RNG."""
    import torch
    seeds = batch["view_seeds"][:,1].tolist()
    flags = torch.tensor([bool(torch.rand(1,generator=torch.Generator().manual_seed(int(seed))) < .5)
                          for seed in seeds],dtype=torch.bool)
    expected = torch.where(flags[:,None,None,None],batch["primary"].flip(-1),batch["primary"])
    require(torch.equal(expected,batch["secondary"]),"cached flip choice does not match actual F0 secondary pixels")
    return flags


def frozen_resnet_pool(core,images):
    """Torchvision ResNet._forward_impl through avgpool/flatten; preserve its existing fc separately."""
    import torch
    backbone = core.pre_concept_model
    with torch.no_grad():
        value = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        value = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(value))))
        return torch.flatten(backbone.avgpool(value),1)


def make_student(c,source,arm,device):
    import torch
    from concept_consistent_reweight.native import restore_clean,configure_student
    core,original = restore_clean(c,source,0,device)
    require(arm in ("A","B") and core.pre_concept_model.fc.weight.shape == (1000,512)
            and all(g[0].in_features == 1000 and g[0].out_features == 64 for g in core.concept_context_generators),
            "not the certified 512-pool -> frozen1000-fc -> native contexts interface")
    configure_student(core)
    # Linear's unused default initialization must not perturb the F0 global RNG stream.
    with torch.random.fork_rng(devices=[]):
        adapter = torch.nn.Sequential(torch.nn.LayerNorm(768,eps=1e-5,elementwise_affine=True),torch.nn.Linear(768,512))
        torch.nn.init.zeros_(adapter[1].weight)
        torch.nn.init.zeros_(adapter[1].bias)
    class FusionStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core,self.adapter,self.arm = core,adapter,arm
        def forward(self,images,dino_features):
            hR = frozen_resnet_pool(self.core,images)
            require(hR.shape == (len(images),512) and dino_features.shape == (len(images),768),"fusion input shape mismatch")
            inputs = (torch.cat((hR,hR.new_zeros((len(hR),256))),1) if self.arm == "A" else dino_features)
            residual = self.adapter(inputs)
            fused = hR+residual
            # fc weights are frozen, but this operation MUST retain gradients w.r.t. fused.
            native_input = self.core.pre_concept_model.fc(fused)
            contexts,probabilities = [],[]
            for k,generator in enumerate(self.core.concept_context_generators):
                context = generator(native_input)
                contexts.append(context.unsqueeze(1))
                probabilities.append(self.core.sigmoid(self.core.concept_prob_generators[
                    0 if self.core.shared_prob_gen else k](context)))
            context,p = torch.cat(contexts,1),torch.cat(probabilities,-1)
            positive,negative = context[:,:,:32],context[:,:,32:]
            z = self.core.compute_concept_embedding(positive,negative,p)
            head_input,logits = self.core.predict_task_from_concept_embedding(z)
            require(z.shape[1:] == (112,32) and head_input.shape[1] == 3584
                    and logits.shape[1] == 200 and torch.equal(head_input,z.flatten(1)),"native bottleneck path mismatch")
            return dict(p=p,z=z,logits=logits,positive=positive,negative=negative,
                        residual=residual,fused=fused,pooled=hR,head_input=head_input)
    model = FusionStudent().to(device).eval()
    require(sum(p.numel() for p in model.adapter.parameters()) == 395264
            and (model.adapter[1].weight == 0).all() and (model.adapter[1].bias == 0).all()
            and (model.adapter[0].weight == 1).all() and (model.adapter[0].bias == 0).all(),"not the fixed zero residual adapter")
    assert_frozen(model)
    return model,original


def assert_frozen(model,inference=False):
    import torch
    from concept_consistent_reweight.native import assert_frozen_modes
    require(not model.training and all(not m.training for m in model.modules()
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),"all model/BN modes must remain eval")
    assert_frozen_modes(model.core)
    for name,param in model.named_parameters():
        expected = not inference and (name.startswith("adapter.") or name.startswith(tuple("core."+p for p in NATIVE_PREFIXES)))
        require(param.requires_grad == expected,"trainable scope changed: "+name)


def gradient_norms(named):
    import math
    import torch
    sums = {k:0. for k in ("context","probability","head","adapter_linear","adapter_LayerNorm")}
    for name,param in named:
        require(param.grad is not None and torch.isfinite(param.grad).all(),"missing/nonfinite gradient: "+name)
        group = ("adapter_linear" if name.startswith("adapter.1.") else "adapter_LayerNorm" if name.startswith("adapter.0.")
                 else "head" if name.startswith("core.c2y_model.") else "context" if name.startswith("core.concept_context_generators.")
                 else "probability")
        sums[group] += float(param.grad.double().square().sum())
    return {k:math.sqrt(v) for k,v in sums.items()}

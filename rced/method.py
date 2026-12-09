"""R-CED fixed protocol, original F0 adapters and native evidence losses. No runtime work on import."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "rced-cub-seed0-fixed-v1"
COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
PINS = {
 "concept_consistent_reweight/native.py":"90ae8cc97e1a220dc01d54f4413190a0b256c7801d508afc2556e51b2d834740",
 "concept_consistent_reweight/data.py":"36827b68790d51623c84965d36fa045bd49e98a791f94f22dc1d95328774ce10",
 "concept_consistent_reweight/run.py":"8ac8742e8ab248e0111e1e058a0a6ed948cdc8406a091b9cbc4548f461ac6081",
 "concept_consistent_reweight/audit.py":"1a7aca931a1c4bef6bd795a4221044c02cbeb1c3d594ed4d379efcb07638a1d3",
 "concept_consistent_reweight/evaluation.py":"b5ab8bb934a562b7903588856d54f9ed443c179bc798efbf01ec6935208be1fb",
 "concept_consistent_reweight/reference/F0_protocol.json":"496dd3184b311ffb50828c94eddce5b73bb526e0b939562a691656f16c7aa753",
 "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json":"2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c",
 "models/sscbm.py":"b392ce469babdc23f73e6d5a4d9d29badb8ce7a20966dc5d1e57ef5ef8a06bac",
 "models/cbm.py":"b146fcf94803bf7612b5404a2982a7455ccda1b2db7a7011c4da0e4f88a59d3e",
 "clean_baseline/sscbm.py":"8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924",
 "clean_baseline/cub.py":"72cf9ab49cf1175d4fa8486ee55ef1d6323a877b5e32812efb3490305d674f44",
 "data/cub_loader.py":"53d5d9245f580d10f1e89651c7f9727db14b1192fc8a8480af2fcae4895385f0",
 "train/utils.py":"c9339ad0aded2f24008906945456e6eaf02378ae36423fd13e2d710d14664411",
 "utils.py":"d9de9b9e434773f4834f3902ff736c1b739c1b951c2ddd16cb7fed2ea19b0756",
 "cem/cem/metrics/accs.py":"09a0719c75f3db4dbc20f82468273f80aaca3a963d6495a67152d35ecd85d358"
}
FILES = ("extract_teacher_features.py","train_teacher_probe.py","train.py","method.py","evaluate.py","protocol.json","README_RUN_BY_OWNER.md")
PREFIXES = ("concept_context_generators.","concept_prob_generators.","c2y_model.")


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("R-CED STOP: " + message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            result.update(part)
    return result.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csv_new(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    require(first is not None, "empty CSV: " + str(path))
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def npz_new(path, **arrays):
    import numpy as np
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def setup(run_tag=None, run_dir=None):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "cem"))
    if run_dir is None:
        require(not run_tag or len(run_tag) <= 64 and all(c.isascii() and (c.isalnum() or c in "_-") for c in run_tag),
                "run-tag is an output name, not a seed or tuning option")
        output = PACKAGE / "runs" / ("seed0" + ("_" + run_tag if run_tag else ""))
    else:
        output = Path(run_dir)
        if not output.is_absolute():
            output = ROOT / output
    output = output.resolve()
    require(output.parent == (PACKAGE / "runs").resolve(), "output must be under rced/runs")
    output.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                            ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    return output


def config():
    for name, expected in PINS.items():
        require(sha(ROOT / name) == expected, "authenticated F0 source changed: " + name)
    c = read_json(PACKAGE / "protocol.json")
    base = read_json(ROOT / "concept_consistent_reweight/reference/F0_protocol.json")
    require(all(c.get(k) == v for k, v in base.items() if k not in {"protocol","arms"}), "original F0 contract changed")
    fixed = dict(protocol=PROTOCOL,seed=0,arms=["A","B","C"],steps_per_epoch=75,total_updates=1500,
        distillation_view="primary_only",kd_temperature=2,kd_weight=.2,evidence_weight=.1,rivals=3,
        semantic_epsilon=1e-6,semantic_strength=.5,semantic_clip=[.5,1.5],permutation_seed=830021,
        meaningful_overall_gain_pp=1,arm_names=dict(A="FULL_KD",B="RANDOM_EVIDENCE",C="SEMANTIC_RCED"))
    require(all(c.get(k) == v for k,v in fixed.items()), "fixed R-CED configuration changed")
    teacher = c["teacher"]
    require(teacher["commit"] == COMMIT and teacher["weight_url"] == WEIGHTS_URL
        and teacher["repository"] == "https://github.com/facebookresearch/dinov2"
        and teacher["archive_url"] == "https://codeload.github.com/facebookresearch/dinov2/zip/" + COMMIT
        and teacher["architecture"] == "dinov2_vitb14" and teacher["feature_dim"] == 768
        and teacher["features"] == "x_norm_clstoken"
        and teacher["preprocess"] == "RGB_CenterCrop299_Resize224x224_BICUBIC_ToTensor_ImageNetNormalize"
        and teacher["pretraining"] == "LVD142M_no_registers_no_classification_head"
        and teacher["mean"] == [.485,.456,.406] and teacher["std"] == [.229,.224,.225]
        and teacher["feature_batch_size"] == 64 and teacher["xformers_disabled"] is True
        and teacher["published_expected_weight_sha256"] is None
        and teacher["identity_policy"] == "fixed_official_HTTPS_source_then_record_SHA256_and_bind_all_stages",
        "wrong official teacher/preprocessing")
    require(teacher["probe"] == dict(seed=0,optimizer="AdamW",lr=.001,weight_decay=.0001,batch_size=256,epochs=100,
        betas=[.9,.999],eps=1e-8,scheduler=None,shuffle_seed=830011,
        feature_normalization="none_beyond_official_CLS_LayerNorm",selection="fixed_epoch100_only"), "probe protocol changed")
    require(c["historical_F0"] == dict(
        checkpoint="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt",
        checkpoint_sha256="95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5",
        protocol="concept-consistent-reweight-cub-fixed-v1",
        training_audit="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json",
        training_audit_sha256="2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c"),
        "wrong historical ordinary F0")
    for record in (c["seed_sources"]["0"],c["historical_F0"]):
        require(sha(ROOT / record["checkpoint"]) == record["checkpoint_sha256"],
                "required authenticated checkpoint missing/changed: " + record["checkpoint"])
    return c, c["seed_sources"]["0"]


def source_hashes():
    return {name: sha(ROOT / name) for name in list(PINS) + ["rced/" + name for name in FILES]}


def training_hashes(values):
    return {k:v for k,v in values.items() if k not in {"rced/evaluate.py","rced/README_RUN_BY_OWNER.md"}}


def init_run(output, c):
    current = source_hashes()
    path = output / "RUN.json"
    if path.is_file():
        saved = read_json(path)
        require(saved["training_code_sha256"] == training_hashes(current)
                and read_json(output / "resolved_protocol.json") == c, "frozen run configuration/source changed")
        return saved
    require(all(p.name == ".cache" or (p.is_file() and p.name.startswith("failure_") and p.suffix == ".json")
                for p in output.iterdir()), "partial unregistered run; use a new --run-tag")
    json_new(output / "resolved_protocol.json", c)
    for name in current:
        target = output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT / name).read_bytes())
    saved = dict(protocol=PROTOCOL,source_sha256=current,training_code_sha256=training_hashes(current))
    json_new(path, saved)
    return saved


class Guard:
    def __init__(self, c, source, output):
        self.output, self.images, self.phase, self.events = output.resolve(), set(), "TRAIN_ONLY", []
        self.image_root = (ROOT / c["images"]).resolve()
        self.allowed = {(ROOT / c["train"]).resolve(),(ROOT / c["image_reference"]).resolve(),
            (ROOT / source["checkpoint"]).resolve(),(ROOT / source["provenance"]).resolve(),
            (ROOT / source["permission_reference"]).resolve(),
            (ROOT / c["historical_F0"]["training_audit"]).resolve()}
        self.final = {(ROOT / c["val"]).resolve(),(ROOT / source["reference_predictions"]).resolve(),
                      (ROOT / c["historical_F0"]["checkpoint"]).resolve()}
        sys.addaudithook(self.audit)

    def deny(self, path):
        self.events.append(str(path))
        raise PermissionError("R-CED unregistered data/write access: " + str(path))

    def audit(self, event, args):
        if event in {"socket.connect","socket.getaddrinfo"}:
            raise PermissionError("network allowed only in explicit official-assets preparation")
        if event != "open" or not args or isinstance(args[0],int):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = isinstance(mode,str) and any(k in mode for k in "wax+")
        writing = writing or isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            if p != Path(os.devnull) and not p.is_relative_to(self.output):
                self.deny(p)
            return
        if p.is_relative_to(self.output) or p in self.allowed:
            return
        if p in self.final:
            if self.phase != "EVALUATION_ONLY":
                self.deny(p)
            return
        if p.is_relative_to(self.image_root):
            if p not in self.images:
                self.deny(p)
            return
        if p.is_relative_to(ROOT):
            relative = p.relative_to(ROOT)
            if p.suffix.lower() in {".py",".pyc",".so",".yaml",".yml"}:
                return
            if p.is_relative_to(ROOT / "data") or "runs" in relative.parts or p.suffix.lower() in {".pt",".pth",".pkl",".npz",".npy"}:
                self.deny(p)

    def clean(self):
        require(not self.events, "a prohibited access occurred")


def load_train(c, source, guard, output):
    from concept_consistent_reweight.data import load_train as original_load
    from data.cub_loader import SELECTED_CONCEPTS,CONCEPT_SEMANTICS
    rows, labels, permission, concepts, names = original_load(c,source,0,guard)
    require(len(SELECTED_CONCEPTS) == len(set(SELECTED_CONCEPTS)) == 112
            and len(CONCEPT_SEMANTICS) == 312, "authenticated concept ordering changed")
    order=dict(source="data/cub_loader.py:SELECTED_CONCEPTS",source_sha256=PINS["data/cub_loader.py"],
        train_sha256=c["train_sha256"],runtime_column_reordering=False,
        slots=[dict(native_slot=k,raw_attribute_index_zero_based=int(index),raw_attribute_id_one_based=int(index)+1,
                    name=CONCEPT_SEMANTICS[index]) for k,index in enumerate(SELECTED_CONCEPTS)])
    order_path=output / "concept_order.json"
    if order_path.exists():
        require(read_json(order_path) == order,"concept order record changed")
    else:
        json_new(order_path,order)
    path = output / "train_identity.json"
    if path.is_file():
        require(sha(output / "TRAIN_manifest.csv") == read_json(path)["manifest_sha256"], "identity manifest changed")
    else:
        csv_new(output / "TRAIN_manifest.csv", (
            dict(global_index=i,image_id=r["image_id"],class_id=r["label"],physical_key=r["physical_key"],
                 image_sha256=r["image_sha256"],concept_L=bool(permission[i])) for i,r in enumerate(rows)))
        json_new(path,dict(TRAIN_images=4796,legal_L=600,manifest_sha256=sha(output / "TRAIN_manifest.csv"),
            train_sha256=c["train_sha256"],L_membership_source=source["provenance"],
            TRAIN_U_concept_GT_extracted=0,VAL_opened=False,TEST_opened=False))
    return rows,labels,permission,concepts,names


def runtime(device_name):
    import torch
    from concept_consistent_reweight.run import configure_numeric
    require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
    d = torch.device(device_name)
    require(d.type == "cuda", "CUDA required")
    d = torch.device("cuda", d.index if d.index is not None else 0)
    torch.cuda.set_device(d)
    configure_numeric(0)
    return d


def rng_sha(device):
    import numpy as np
    import torch
    from concept_consistent_reweight.audit import array_sha,tensor_sha
    state = np.random.get_state()
    h = hashlib.sha256(repr(random.getstate()).encode())
    for value in (state[0],array_sha(state[1]),repr(state[2:]),tensor_sha(torch.random.get_rng_state()),
                  tensor_sha(torch.cuda.get_rng_state(device))):
        h.update(value.encode())
    return h.hexdigest()


def environment(device):
    import numpy as np
    import torch
    import torchvision
    from PIL import __version__ as pillow_version
    return dict(python=sys.version,executable=sys.executable,torch=torch.__version__,
        torchvision=torchvision.__version__,numpy=np.__version__,Pillow=pillow_version,
        CUDA=torch.version.cuda,cuDNN=torch.backends.cudnn.version(),GPU=torch.cuda.get_device_name(device),
        device=str(device),CPU_threads=torch.get_num_threads(),cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,AMP=False,gradient_clipping=False)


def native_outputs(model, images):
    import torch
    with torch.no_grad():
        features = model.pre_concept_model(images)
    contexts, probabilities = [], []
    for k,generator in enumerate(model.concept_context_generators):
        context = generator(features)
        contexts.append(context.unsqueeze(1))
        probabilities.append(model.sigmoid(model.concept_prob_generators[0 if model.shared_prob_gen else k](context)))
    context,p = torch.cat(contexts,1),torch.cat(probabilities,-1)
    positive,negative = context[:,:,:32],context[:,:,32:]
    z = model.compute_concept_embedding(positive,negative,p)
    _,logits = model.predict_task_from_concept_embedding(z)
    require(z.shape[1:] == (112,32) and logits.shape[1] == 200, "not the authenticated native model")
    return dict(p=p,positive=positive,negative=negative,z=z,logits=logits)


def kd_loss(student, teacher, temperature=2):
    from torch.nn import functional as F
    return temperature**2 * F.kl_div(F.log_softmax(student/temperature,dim=-1),
        F.log_softmax(teacher.detach()/temperature,dim=-1),reduction="batchmean",log_target=True)


def evidence_loss(model, z, logits, teacher_logits, labels, rivals, reliable, weights, check=False):
    import torch
    from torch.nn import functional as F
    if not bool(reliable.any()):
        return logits.sum()*0, dict(reliable_images=0,pairs=0,active=False)
    head = model.c2y_model[0]
    require(len(model.c2y_model) == 1 and isinstance(head,torch.nn.Linear)
            and head.weight.shape == (200,3584) and head.bias is not None, "unsupported native linear head")
    y,r = labels[reliable],rivals[reliable]
    native = z[reliable]
    w = head.weight.reshape(200,112,32)  # LIVE weights; do not detach.
    contribution = torch.einsum("nrkd,nkd->nrk",w[y,None]-w[r],native)
    bias = head.bias[y,None]-head.bias[r]
    a = weights[y[:,None],r]
    margin = bias+(a*contribution).sum(-1)
    if check:
        unweighted = bias+contribution.sum(-1)
        exact = logits[reliable].gather(1,y[:,None])-logits[reliable].gather(1,r)
        torch.testing.assert_close(unweighted,exact,atol=.0003,rtol=.00001)
    t = teacher_logits[reliable].detach()
    teacher_pair = torch.stack((t.gather(1,y[:,None]).expand_as(r),t.gather(1,r)),dim=-1)
    student_pair = torch.stack((margin,torch.zeros_like(margin)),dim=-1)
    loss = 4*F.kl_div(F.log_softmax(student_pair.flatten(0,1)/2,dim=-1),
        F.log_softmax(teacher_pair.flatten(0,1)/2,dim=-1).detach(),reduction="batchmean",log_target=True)
    require(torch.isfinite(loss), "nonfinite evidence loss")
    return loss,dict(reliable_images=int(reliable.sum()),pairs=int(reliable.sum())*3,active=True)


def loss_gradient_probe(loss, outputs, named, n, coefficient):
    import torch
    from concept_consistent_reweight.native import group_gradient_norms
    tensors = [outputs[k] for k in ("p","z","positive","negative")]+[p for _,p in named]
    gradients = torch.autograd.grad(loss,tensors,retain_graph=True,allow_unused=False)
    require(all(torch.isfinite(g).all() for g in gradients), "nonfinite distillation gradient")
    require((gradients[0][n:] == 0).all() and (gradients[1][n:] == 0).all(), "distillation escaped primary view")
    require(all(p.grad is None for _,p in named), "probe accumulated optimizer gradients")
    groups = group_gradient_norms(named,gradients[4:])
    return dict(training_coefficient=coefficient,unscaled_group_norms=groups,
        scaled_group_norms={k:coefficient*v for k,v in groups.items()},
        effective_nonzero_groups={k:v>0 for k,v in groups.items()},primary_p_norm=float(gradients[0][:n].norm()),
        primary_z_norm=float(gradients[1][:n].norm()),positive_context_norm=float(gradients[2].norm()),
        negative_context_norm=float(gradients[3].norm()),secondary_distillation_gradient=0)


def load_encoder(output,c,device):
    import importlib
    import torch
    assets = output / "teacher/assets"
    require((assets / "official_identity.json").is_file(),
            "MISSING_OFFICIAL_TEACHER: run extract_teacher_features --prepare-official first; no substitution")
    identity = read_json(assets / "official_identity.json")
    require(identity["commit"] == COMMIT and identity["weight_url"] == WEIGHTS_URL, "wrong official teacher origin")
    weights = assets / "dinov2_vitb14_pretrain.pth"
    require(sha(weights) == identity["weights_sha256"], "official weights changed")
    repo = assets / "repo"
    for name,digest in identity["source_sha256"].items():
        require(sha(repo / name) == digest, "official source changed: " + name)
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0,str(repo))
    try:
        backbones = importlib.import_module("dinov2.hub.backbones")
    except ImportError as error:
        raise RuntimeError("MISSING_DINOV2_DEPENDENCY: install the named dependency in the owner's environment; no model fallback") from error
    require(Path(backbones.__file__).resolve().is_relative_to(repo.resolve()), "another dinov2 package shadowed official source")
    # Architecture construction is followed by mandatory strict official loading BEFORE any inference.
    model = backbones.dinov2_vitb14(pretrained=False)
    state = torch.load(weights,map_location="cpu",weights_only=True)
    require(isinstance(state,dict) and all(isinstance(v,torch.Tensor) for v in state.values()), "not official backbone state")
    model.load_state_dict(state,strict=True)
    require(model.embed_dim == 768 and model.patch_size == 14 and model.num_register_tokens == 0
            and isinstance(model.head,torch.nn.Identity), "wrong teacher/head variant")
    model.eval().requires_grad_(False)
    return model.to(device),identity


def teacher_features(model,rows,c,device):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import make_views
    class Images(Dataset):
        def __init__(self):
            self.crop = make_views(c)[0]  # EXACT student primary RGB content before normalization.
            self.post = transforms.Compose([transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),
                transforms.ToTensor(),transforms.Normalize(c["teacher"]["mean"],c["teacher"]["std"])])
        def __len__(self):
            return len(rows)
        def __getitem__(self,i):
            with Image.open(rows[i]["path"]) as source:
                image = self.crop(source.convert("RGB"))
            return i,self.post(image)
    loader = DataLoader(Images(),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(830031))
    features=[]
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            require(indices.tolist() == list(range(step*64,step*64+len(indices))), "teacher image order drift")
            value = model.forward_features(images.to(device))["x_norm_clstoken"]
            require(value.shape == (len(indices),768) and torch.isfinite(value).all(), "invalid official CLS features")
            features.append(value.cpu().numpy())
            if (step+1)%10 == 0 or step+1 == len(loader):
                print("DINO_FEATURES",min((step+1)*64,len(rows)),"/",len(rows),flush=True)
    return np.concatenate(features)


def teacher_plan(output,c,rows,labels,permission,concepts):
    import numpy as np
    audit = read_json(output / "teacher/probe_audit.json")
    require(audit["status"] == "COMPLETE" and audit["epoch"] == 100 and audit["optimizer_updates"] == 1900,
            "fixed final probe not complete")
    require(sha(output / "teacher/probe_epoch100.pt") == audit["checkpoint_sha256"]
            and sha(output / "teacher/TRAIN_logits.npz") == audit["train_logits_sha256"], "teacher probe/logits changed")
    feature_audit=read_json(output / "teacher/train_features_audit.json")
    require(audit["features_sha256"] == feature_audit["features_sha256"]
            and sha(output / "teacher/TRAIN_features.npz") == audit["features_sha256"]
            and audit["official_identity_sha256"] == feature_audit["official_identity_sha256"]
            == sha(output / "teacher/assets/official_identity.json")
            and feature_audit["manifest_sha256"] == sha(output / "TRAIN_manifest.csv"),
            "teacher feature/probe/TRAIN identity chain changed")
    with np.load(output / "teacher/TRAIN_logits.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(data["labels"],labels)
        logits=data["logits"]
    require(logits.shape == (4796,200) and np.isfinite(logits).all() and np.isnan(concepts[~permission]).all(),
            "invalid teacher or concept permissions")
    path = output / "student_plan.npz"
    if path.is_file():
        meta=read_json(output / "student_plan_audit.json")
        require(sha(path) == meta["plan_sha256"] and meta["probe_sha256"] == audit["checkpoint_sha256"], "frozen plan changed")
        require(meta["concept_order_sha256"] == sha(output / "concept_order.json"), "frozen concept mapping changed")
        with np.load(path,allow_pickle=False) as data:
            return {key:data[key] for key in data.files},meta
    prototypes=np.stack([concepts[(labels==y)&permission].astype(np.float64).mean(0) for y in range(200)]).astype(np.float32)
    require(prototypes.shape == (200,112) and np.isfinite(prototypes).all()
            and all(((labels==y)&permission).sum() == 3 for y in range(200)), "prototype L identity/support changed")
    signed=prototypes[:,None,:]-prototypes[None,:,:]
    delta=np.abs(signed)
    semantic=np.clip(1+.5*(delta/(delta.mean(-1,keepdims=True)+1e-6)-1),.5,1.5).astype(np.float32)
    zero=delta.sum(-1)==0
    semantic[zero]=1
    randomized=np.empty_like(semantic)
    for y in range(200):
        for r in range(200):
            permutation=np.random.RandomState(c["permutation_seed"]+y*200+r).permutation(112)
            randomized[y,r]=semantic[y,r,permutation]
    require(np.array_equal(np.sort(semantic,axis=-1),np.sort(randomized,axis=-1)), "random control changed weight multiset")
    nontrue=logits.copy()
    nontrue[np.arange(4796),labels]=-np.inf
    rivals=np.argsort(-nontrue,axis=1,kind="stable")[:,:3].astype(np.int64)
    reliable=logits.argmax(1)==labels
    generator=np.random.RandomState(c["schedule_seed_offset"])
    schedule=np.stack([generator.permutation(4796) for _ in range(20)]).astype(np.int64)
    plan=dict(labels=labels,concept_L=permission,teacher_logits=logits,prototypes=prototypes,
              semantic=semantic,randomized=randomized,zero_pairs=zero,rivals=rivals,reliable=reliable,schedule=schedule)
    npz_new(path,**plan)
    csv_new(output / "prototype_L_members.csv",(
        dict(global_index=i,image_id=rows[i]["image_id"],class_id=int(labels[i])) for i in np.flatnonzero(permission)))
    csv_new(output / "TRAIN_teacher_reliability.csv",(
        dict(global_index=i,image_id=rows[i]["image_id"],class_id=int(labels[i]),teacher_top1=int(logits[i].argmax()),
             reliable=bool(reliable[i]),rival0=int(rivals[i,0]),rival1=int(rivals[i,1]),rival2=int(rivals[i,2]))
        for i in range(4796)))
    csv_new(output / "semantic_pair_audit.csv",(
        dict(y=y,r=r,all_zero_difference=bool(zero[y,r]),positive_differences=int((signed[y,r]>0).sum()),
             negative_differences=int((signed[y,r]<0).sum()),weight_mean=float(semantic[y,r].mean(dtype=np.float64)),
             random_mean=float(randomized[y,r].mean(dtype=np.float64)),
             changed_slot_assignment=int((semantic[y,r]!=randomized[y,r]).sum()))
        for y in range(200) for r in range(200)))
    meta=dict(status="FROZEN_TRAIN_ONLY",plan_sha256=sha(path),probe_sha256=audit["checkpoint_sha256"],
        teacher_train_accuracy=float(reliable.mean()),reliable_images=int(reliable.sum()),
        skipped_images=int((~reliable).sum()),reliable_fraction=float(reliable.mean()),
        all_zero_class_pairs=int(zero.sum()),prototype_images=600,concepts=112,
        weight_multiset_exactly_preserved=True,TRAIN_U_concept_GT_used=0,VAL_used=False,TEST_used=False,
        concept_order_sha256=sha(output / "concept_order.json"),
        semantic_claim="class-level attribute differences, not validated sample-level causal contributions")
    json_new(output / "student_plan_audit.json",meta)
    return plan,meta

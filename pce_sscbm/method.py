"""PCE-SSCBM: immutable B early fusion plus real final-layer DINO patch evidence; owner-run only."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path

from dino_sscbe.method import (DEPENDENCIES as BASE_DEPENDENCIES,NATIVE_PREFIXES,
    sha,read_json,json_new,csv_new,npz_new,load_train,runtime,environment,rng_sha,
    Guard as BGuard,load_feature_cache as B_load_feature_cache,flip_mask,
    frozen_resnet_pool,make_student as make_B_student)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "pce-sscbm-cub-seed0-fixed-v1"
FILES = ("method.py","cache_features.py","train.py","evaluate.py","protocol.json","README_RUN_BY_OWNER.md")
B_RUN = ROOT/"dino_sscbe/runs/seed0"
DEPENDENCIES = dict(BASE_DEPENDENCIES)
DEPENDENCIES.update({
  "dino_sscbe/method.py": "79cacffde0a402b31b45a0e76dd599fbbb07ca40c2998cad76524ddf827beba6",
  "dino_sscbe/cache_features.py": "92c8ec38788ca7759c777023a039080e992b009a19166a111c3554794b8b2544",
  "dino_sscbe/train.py": "eca0bfbb744f072a270b0ba8292a0e01967bd4811422a99ec1121b64cc846ebd",
  "dino_sscbe/evaluate.py": "fd39d23877b427f78b447390eb33ec326a01603c3aeb0207e8de6e1fcc8c44ea",
  "dino_sscbe/protocol.json": "90fdc9ef63f9271032022926b95186224a112d575c2451dcbd824d958470ce44",
  "dino_sscbe/README_RUN_BY_OWNER.md": "cd6f13ac1ecc4639ee4a00bb4a0203f6b91f15e1c8d4e825fdc03ce5bb7cfda0",
  "dino_sscbe/runs/seed0/B/training_audit.json": "1fcd5c63c9c8a8a17446f83d1b8b1c621dee74e28ab4815d8f7be196694af6d0"
})


def require(condition,message):
    if not bool(condition):
        raise RuntimeError("PCE-SSCBM STOP: "+message)


def setup(run_tag=None,run_dir=None):
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    if run_dir is None:
        require(not run_tag or len(run_tag)<=64 and all(v.isascii() and (v.isalnum() or v in "_-") for v in run_tag),
                "simple output-only run-tag required")
        output = PACKAGE/"runs"/("seed0"+("_"+run_tag if run_tag else ""))
    else:
        output = Path(run_dir)
        if not output.is_absolute():
            output = ROOT/output
    output = output.resolve()
    require(output.parent == (PACKAGE/"runs").resolve(),"output must be under pce_sscbm/runs")
    output.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = output/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return output


def config():
    for name,digest in DEPENDENCIES.items():
        require(sha(ROOT/name) == digest,"successful B/original dependency changed: "+name)
    c = read_json(PACKAGE/"protocol.json")
    b = read_json(ROOT/"dino_sscbe/protocol.json")
    original = read_json(ROOT/"concept_consistent_reweight/reference/F0_protocol.json")
    keys = (set(original)-{"protocol","arms"}) | {"seed","steps_per_epoch","total_updates","adapter_lr","dino","teacher","historical_F0","adapter"}
    require(all(c[k] == b[k] for k in keys),"successful B data/loss/LR/views/teacher changed")
    require(c["protocol"] == PROTOCOL and c["arms"] == ["P1","P2"]
        and c["fusion_interface"] == "preserve_B_CLS_early512_plus_0.1_local512_then_original_frozen_fc1000_per_concept",
        "fixed PCE arms/interface changed")
    require(c["patch"] == dict(source_key="x_norm_patchtokens",layer="final_norm_after_all_transformer_blocks",
        tokens=256,grid=[16,16],dim=768,storage="float32_npy_memory_map_per_view",views=["primary","flipped"],
        local_scale=.1,local_linear_bias=True,local_linear_zero_weight=True,local_linear_zero_bias=True,
        extra_patch_normalization="none_official_final_norm_tokens",
        attention="single_head_scaled_dot_product_query_to_unprojected_patch_tokens",query_shape=[112,768],
        query_init="normal_mean0_std0.02",query_seed=910039,attention_temperature=768**.5,
        no_extra_key_value_projection=True,no_attention_supervision=True,cache_batch_size=64,
        collapse_cosine_threshold=.99,collapse_near_uniform_entropy_threshold=.99,collapse_thresholds_diagnostic_only=True),
        "fixed patch/attention settings changed")
    require(c["parameter_counts"] == dict(early_adapter=395264,local_linear=393728,P1_queries=0,P2_queries=86016,
        P1_total_new=788992,P2_total_new=875008,P1_total_trainable=8681225,P2_total_trainable=8767241),
        "declared capacity changed")
    require(c["decision"] == dict(P2_Overall_must_exceed_both_P1_and_B=True,P2_task_Macro_F1_must_exceed_both=True,
        single_seed_signal_only=True,query_capacity_difference_must_be_disclosed=True,no_search=True),
        "fixed decision changed")
    require(c["evaluation"] == dict(normal_native_only=True,
        GT_scope="preprocessed_class_level_reporting_only_after_both_epoch20",image_level_concept_diagnostic=False,
        attention_is_not_verified_localization=True,fixed_TRAIN_attention_probe_images=200,
        fixed_TRAIN_attention_probe_rule="first_primary_TRAIN_image_per_class_no_metric_selection",
        VAL_patch_tokens_persisted=False,VAL_patch_tokens="stream_once_per_batch_shared_P1_P2_after_both_epoch20",
        known_duplicate_sensitivity_exclude_VAL_id="3310",
        attention_ablation_or_intervention=False),"final reporting contract changed")
    ref = c["reference_B"]
    require(ref["run"] == "dino_sscbe/runs/seed0"
        and ref["checkpoint_sha256"] == "39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7"
        and ref["TRAIN_cache_sha256"] == "93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd"
        and ref["schedule_sha256"] == "3f02120b16903cd29f1bcb53f78d6dcf294dab91500b787ef109cd06e8bb155f"
        and ref["VAL_cache_sha256"] == "5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1"
        and ref["training_audit_sha256"] == DEPENDENCIES["dino_sscbe/runs/seed0/B/training_audit.json"]
        and ref["batch_receipts_sha256"] == "1242f46a8a313c3b37169486af61e40755c389556bf43634d7850feac7860e5d",
        "not certified successful B identity/cache")
    for record in (c["seed_sources"]["0"],c["historical_F0"],ref):
        require(sha(ROOT/record["checkpoint"]) == record["checkpoint_sha256"],"required C0/F0/B weights missing/changed")
    return c,c["seed_sources"]["0"]

def sources():
    paths = list(DEPENDENCIES)+["pce_sscbm/"+f for f in FILES]
    return {name:sha(ROOT/name) for name in paths}


def training_sources(values):
    return {k:v for k,v in values.items() if k not in {"pce_sscbm/evaluate.py","pce_sscbm/README_RUN_BY_OWNER.md"}}


def init_run(output,c):
    current = sources()
    path = output/"RUN.json"
    if path.exists():
        saved = read_json(path)
        require(saved["training_source_sha256"] == training_sources(current)
                and read_json(output/"resolved_protocol.json") == c,"frozen training source/config changed")
        return saved
    require(all(p.name == ".cache" or p.is_file() and p.name.startswith("failure_") and p.suffix == ".json"
                for p in output.iterdir()),"partial unregistered run; use new --run-tag")
    json_new(output/"resolved_protocol.json",c)
    for name in current:
        target = output/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT/name).read_bytes())
    saved = dict(protocol=PROTOCOL,source_sha256=current,training_source_sha256=training_sources(current))
    json_new(path,saved)
    return saved


class Guard(BGuard):
    def __init__(self,c,source,output):
        super().__init__(c,source,output)
        for name in ("TRAIN_DINO_views.npz","TRAIN_DINO_cache_audit.json","TRAIN_manifest.csv",
                     "TRAIN_schedule.npz","TRAIN_schedule_audit.json","student_environment.json","RUN.json",
                     "B/training_audit.json","B/batch_receipts.csv","B/initialization_and_scope.json","ALL_TRAINING_COMPLETE.json"):
            self.allowed.add((B_RUN/name).resolve())
        for name in ("B/model_epoch20.pt","evaluation/VAL_DINO_features.npz","evaluation/VAL_DINO_cache_audit.json",
                     "evaluation/VAL_predictions.npz","evaluation/evaluation_audit.json"):
            self.final.add((B_RUN/name).resolve())


def load_B_cache(output,c,rows,labels):
    require(sha(output/"TRAIN_manifest.csv") == sha(B_RUN/"TRAIN_manifest.csv"),"TRAIN identity differs from B")
    cache,audit = B_load_feature_cache(B_RUN,c,rows,labels)
    require(audit["cache_sha256"] == c["reference_B"]["TRAIN_cache_sha256"]
        and audit["weights_sha256"] == c["dino"]["weights_sha256"]
        and audit["encoder_state_sha256"] == c["dino"]["encoder_state_sha256"],"not B's exact two-view/encoder cache")
    receipt = output/"BORROWED_TRAIN_cache.json"
    record = dict(source="dino_sscbe/runs/seed0/TRAIN_DINO_views.npz",sha256=audit["cache_sha256"],
        manifest_sha256=audit["manifest_sha256"],official_identity_sha256=audit["official_identity_sha256"],
        weights_sha256=audit["weights_sha256"],encoder_state_sha256=audit["encoder_state_sha256"],
        certified_original_cache_audit=audit,new_DINO_forwards=0,cache_copied_or_modified=False,VAL_opened=False)
    if receipt.exists():
        require(read_json(receipt) == record,"borrowed TRAIN receipt changed")
    else:
        json_new(receipt,record)
    return cache,audit


def schedule_plan(output,c):
    import numpy as np
    require(sha(B_RUN/"TRAIN_schedule.npz") == c["reference_B"]["schedule_sha256"],"B schedule changed")
    audit = read_json(B_RUN/"TRAIN_schedule_audit.json")
    require(audit["sha256"] == c["reference_B"]["schedule_sha256"],"B schedule audit mismatch")
    with np.load(B_RUN/"TRAIN_schedule.npz",allow_pickle=False) as data:
        schedule = data["schedule"]
    require(schedule.shape == (20,4796) and all(np.array_equal(np.sort(row),np.arange(4796)) for row in schedule),
            "not the original20 complete TRAIN permutations")
    path = output/"BORROWED_TRAIN_schedule.json"
    record = dict(source="dino_sscbe/runs/seed0/TRAIN_schedule.npz",sha256=audit["sha256"],regenerated=False)
    if path.exists():
        require(read_json(path) == record,"schedule receipt changed")
    else:
        json_new(path,record)
    return schedule,audit


def reference_B_audit(c):
    audit = read_json(B_RUN/"B/training_audit.json")
    require(sha(B_RUN/"B/training_audit.json") == c["reference_B"]["training_audit_sha256"]
        and sha(B_RUN/"B/batch_receipts.csv") == c["reference_B"]["batch_receipts_sha256"]
        and audit["status"] == "COMPLETE" and audit["epoch"] == 20 and audit["optimizer_updates"] == 1500
        and audit["checkpoint_sha256"] == c["reference_B"]["checkpoint_sha256"],"B reference budget/receipts changed")
    return audit



def load_patch_cache(output,c,rows,split="TRAIN"):
    """Read only memory maps. Never silently synthesize/re-extract missing tokens."""
    import numpy as np
    require(split == "TRAIN","only TRAIN patch tokens may be persistently cached")
    directory = output/"patch_cache"
    audit_path = directory/"cache_audit.json"
    require(audit_path.is_file(),"missing real "+split+" patch cache; run owner cache/evaluation command")
    audit = read_json(audit_path)
    views = ["primary","flipped"]
    require(audit["status"] == "COMPLETE" and audit["protocol"] == PROTOCOL
        and audit["split"] == split and audit["images"] == len(rows)
        and audit["views"] == views and audit["source_key"] == c["patch"]["source_key"]
        and audit["weights_sha256"] == c["dino"]["weights_sha256"]
        and audit["encoder_state_sha256"] == c["dino"]["encoder_state_sha256"]
        and audit["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and audit["frozen_encoder_unchanged"] and audit["TEST_opened"] is False and audit["VAL_opened"] is False
        and audit["training_source_sha256"] == read_json(output/"RUN.json")["training_source_sha256"]
        and audit["TRAIN_manifest_sha256"] == sha(output/"TRAIN_manifest.csv")
        and audit["reference_B_CLS_cache_sha256"] == c["reference_B"]["TRAIN_cache_sha256"],
        "patch origin/split identity mismatch")
    path = directory/"image_identity.npz"
    require(sha(path) == audit["identity_sha256"],"patch identity file changed")
    with np.load(path,allow_pickle=False) as ids:
        np.testing.assert_array_equal(ids["image_ids"],np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(ids["labels"],np.asarray([r["label"] for r in rows]))
        np.testing.assert_array_equal(ids["image_sha256"],np.asarray([r["image_sha256"] for r in rows]))
    arrays = {}
    for view in views:
        path = directory/(view+".npy")
        require(sha(path) == audit["files_sha256"][view],"patch cache changed: "+view)
        values = np.load(path,mmap_mode="r",allow_pickle=False)
        require(values.shape == (len(rows),256,768) and values.dtype == np.float32,"not real256x768 fp32 tokens")
        arrays[view] = values
    return arrays,audit


def load_feature_cache(output,c,rows,labels):
    cls,audit = load_B_cache(output,c,rows,labels)
    patches,patch_audit = load_patch_cache(output,c,rows)
    audit = dict(audit,patch_audit_sha256=sha(output/"patch_cache/cache_audit.json"),
                 patch_files_sha256=patch_audit["files_sha256"],patch_cache_environment=patch_audit["environment"])
    return dict(**cls,patches=patches),audit


def patch_batch(arrays,indices,flips,device):
    """Copy only the actual paired minibatch from disk; cache never occupies all GPU memory."""
    import numpy as np
    import torch
    primary = np.array(arrays["primary"][indices],dtype=np.float32,copy=True)
    secondary = primary.copy()
    flags = flips.cpu().numpy().astype(bool)
    if flags.any():
        secondary[flags] = arrays["flipped"][indices[flags]]
    values = torch.from_numpy(np.concatenate((primary,secondary),axis=0)).to(device)
    require(not values.requires_grad and values.shape[1:] == (256,768)
            and torch.isfinite(values).all(),"invalid actual-view patch minibatch")
    return values


def make_student(c,source,arm,device):
    import torch
    require(arm in ("P1","P2"),"only P1/P2 are defined")
    base,original = make_B_student(c,source,"B",device)  # Fresh C0 plus original zero early CLS adapter.
    reference_forward = type(base).forward
    with torch.random.fork_rng(devices=[]):
        local = torch.nn.Linear(768,512,bias=True)
        torch.nn.init.zeros_(local.weight)
        torch.nn.init.zeros_(local.bias)
        queries = torch.nn.ParameterDict()
        if arm == "P2":
            values = torch.empty((112,768))
            values.normal_(mean=0.,std=.02,generator=torch.Generator().manual_seed(c["patch"]["query_seed"]))
            queries["vectors"] = torch.nn.Parameter(values)
    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core,self.adapter,self.local,self.queries,self.arm = base.core,base.adapter,local,queries,arm
        def forward_B_architecture(self,images,hD):
            return reference_forward(self,images,hD)
        def pool_patches(self,tokens):
            require(tokens.ndim == 3 and tokens.shape[1:] == (256,768) and not tokens.requires_grad,
                    "cached final patch tokens must be frozen256x768")
            if self.arm == "P1":
                pooled = tokens.mean(1,keepdim=True)
                attention = tokens.new_full((len(tokens),1,256),1/256)
            else:
                scores = torch.einsum("kd,npd->nkp",self.queries["vectors"],tokens)/(768**.5)
                attention = torch.softmax(scores,dim=-1)
                pooled = torch.bmm(attention,tokens)
            require(torch.isfinite(attention).all() and torch.isfinite(pooled).all(),"invalid patch attention")
            return pooled,attention
        def forward(self,images,hD,tokens):
            hR = frozen_resnet_pool(self.core,images)
            early = self.adapter(hD)  # Entire original successful CLS->LN768->512 path retained.
            fused = hR+early
            pooled,attention = self.pool_patches(tokens)
            residual = self.local(pooled)  # Shared768->512, no additional normalization or hidden compression.
            contexts,probabilities = [],[]
            shared_input = self.core.pre_concept_model.fc(fused+.1*residual[:,0]) if self.arm == "P1" else None
            slots = 0
            for k,generator in enumerate(self.core.concept_context_generators):
                # Explicit512-D fusion followed by the ORIGINAL frozen fc for every P2 concept.
                # Same batch shape as original B, including initialization: no1000-D injection.
                native_input = (shared_input if self.arm == "P1" else
                    self.core.pre_concept_model.fc(fused+.1*residual[:,k]))
                context = generator(native_input)
                contexts.append(context.unsqueeze(1))
                probabilities.append(self.core.sigmoid(self.core.concept_prob_generators[
                    0 if self.core.shared_prob_gen else k](context)))
                slots += 1
            context,p = torch.cat(contexts,1),torch.cat(probabilities,-1)
            positive,negative = context[:,:,:32],context[:,:,32:]
            z = self.core.compute_concept_embedding(positive,negative,p)
            flat,logits = self.core.predict_task_from_concept_embedding(z)
            require(slots == 112 and p.shape[1] == 112 and z.shape[1:] == (112,32)
                    and logits.shape[1] == 200 and torch.equal(flat,z.flatten(1)),"native concept bottleneck bypassed")
            return dict(p=p,z=z,logits=logits,positive=positive,negative=negative,
                residual=residual,fused=fused,head_input=flat,attention=attention,pooled_patch=pooled,slots_recomputed=slots)
    model = Student().to(device).eval()
    require(sum(p.numel() for p in model.adapter.parameters()) == 395264
        and sum(p.numel() for p in model.local.parameters()) == 393728
        and sum(p.numel() for p in model.queries.parameters()) == (86016 if arm == "P2" else 0)
        and (model.local.weight == 0).all() and (model.local.bias == 0).all(),"wrong zero local adapter/count")
    assert_frozen(model)
    return model,original


def assert_frozen(model,inference=False):
    import torch
    from concept_consistent_reweight.native import assert_frozen_modes
    require(not model.training and all(not m.training for m in model.modules()
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),"all BN/backbone modes must stay eval")
    assert_frozen_modes(model.core)
    for name,p in model.named_parameters():
        trainable = name.startswith(("adapter.","local.","queries.")) or name.startswith(tuple("core."+n for n in NATIVE_PREFIXES))
        require(p.requires_grad == (trainable and not inference),"unexpected parameter scope: "+name)
        if not trainable:
            require(p.grad is None,"frozen parameter got gradient: "+name)


def parameter_report(model):
    native = sum(p.numel() for p in model.core.parameters() if p.requires_grad)
    early = sum(p.numel() for p in model.adapter.parameters())
    local = sum(p.numel() for p in model.local.parameters())
    query = sum(p.numel() for p in model.queries.parameters())
    p2 = model.arm == "P2"
    return dict(arm=model.arm,original_core_total=sum(p.numel() for p in model.core.parameters()),
        original_native_trainable=native,early_B_adapter=early,local_linear=local,query_parameters=query,
        total_new_trainable=early+local+query,total_student_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_student_parameters=sum(p.numel() for p in model.parameters()),P2_minus_P1_queries=86016,
        local_scale=.1,FC_calls_per_view=112 if p2 else 1,FC_frozen_weights_live_input_gradient=True,
        local_linear_MACs_per_view=(112 if p2 else 1)*768*512,
        FC_MACs_per_view=(112 if p2 else 1)*512*1000,
        attention_score_and_pool_MACs_per_view=2*112*256*768 if p2 else 0,
        MAC_count_scope="additional local map and fc and query score/pool; excludes common backbone/native context work and backward",
        additional_TRAIN_patch_image_forwards=9592,TRAIN_patch_payload_bytes_fp32=4796*2*256*768*4,
        shared_frozen_DINO_encoder_excluded_from_student_count=True,no_claim_of_equal_FLOPs_to_B=True)


def gradient_norms(named):
    import math
    import torch
    sums = {k:0. for k in ("context","probability","head","adapter_linear","adapter_LayerNorm",
                           "early_linear","local_linear","local_weight","local_bias","query")}
    for name,p in named:
        require(p.grad is not None and torch.isfinite(p.grad).all(),"missing/nonfinite gradient: "+name)
        v = float(p.grad.double().square().sum())
        if name.startswith("adapter.0."):
            sums["adapter_LayerNorm"] += v
        elif name.startswith("adapter.1."):
            sums["early_linear"] += v
            sums["adapter_linear"] += v
        elif name.startswith("local."):
            sums["local_linear"] += v
            sums["adapter_linear"] += v
            sums["local_weight" if name == "local.weight" else "local_bias"] += v
        elif name.startswith("queries."):
            sums["query"] += v
        else:
            key = "head" if name.startswith("core.c2y_model.") else "context" if name.startswith("core.concept_context_generators.") else "probability"
            sums[key] += v
    return {k:math.sqrt(v) for k,v in sums.items()}


def attention_statistics(attention,arm):
    """Numerical diversity only: this is NOT spatial concept localization validation."""
    import torch
    import math
    a = attention.detach().double()
    entropy = -(a*a.clamp_min(1e-300).log()).sum(-1)/math.log(256)
    maximum = a.max(-1).values
    if arm == "P1":
        return entropy,maximum,a.new_ones(len(a)),a.new_ones(len(a)),None
    normalized = torch.nn.functional.normalize(a,dim=-1)
    cosine = normalized@normalized.transpose(1,2)
    mask = torch.triu(torch.ones((112,112),device=a.device,dtype=torch.bool),diagonal=1)
    pairs = cosine[:,mask]
    # Off-diagonal query similarity supplements, but does not replace per-image attention diversity.
    return entropy,maximum,pairs.mean(1),(pairs>.99).double().mean(1),cosine


def fixed_TRAIN_attention_probe(model,rows,cache,c,directory,device):
    """Fixed final model, first primary TRAIN image per class,200 total; zero optimizer updates."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.audit import state_sha
    indices = [next(i for i,r in enumerate(rows) if r["label"] == cls) for cls in range(200)]
    selected = [rows[i] for i in indices]
    before = state_sha(model.state_dict())
    loader = DataLoader(EvalImages(selected,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    records,entropies,maxima = [],[],[]
    with torch.no_grad():
        for step,(local_ids,images) in enumerate(loader):
            global_ids = np.asarray(indices)[local_ids.numpy()]
            hD = torch.from_numpy(cache["primary"][global_ids]).to(device)
            tokens = torch.from_numpy(np.array(cache["patches"]["primary"][global_ids],copy=True)).to(device)
            values = model(images.to(device),hD,tokens)
            entropy,maximum,cosine,near,_ = attention_statistics(values["attention"],model.arm)
            entropies.append(entropy.cpu().numpy());maxima.append(maximum.cpu().numpy())
            for j,index in enumerate(global_ids):
                records.append(dict(image_id=rows[index]["image_id"],class_id=rows[index]["label"],
                    mean_normalized_entropy=float(entropy[j].mean()),mean_attention_cosine=float(cosine[j]),
                    near_identical_query_pair_fraction=float(near[j]),P1_uniform_control=model.arm=="P1"))
    require(state_sha(model.state_dict()) == before,"read-only TRAIN attention probe changed weights/buffers")
    csv_new(directory/"fixed_TRAIN_attention_images.csv",records)
    e,m = np.concatenate(entropies),np.concatenate(maxima)
    slots = e.shape[1]
    csv_new(directory/"fixed_TRAIN_attention_concepts.csv",[
        dict(concept_slot=k if slots==112 else "shared",normalized_entropy=float(e[:,k].mean()),
             maximum_patch_mass=float(m[:,k].mean()),near_uniform_image_fraction=float((e[:,k]>.99).mean()))
        for k in range(slots)])
    result = dict(status="COMPLETE",arm=model.arm,images=200,first_primary_TRAIN_image_per_class=True,
        optimizer_updates=0,extra_DINO_forwards=0,final_model_state_sha256=before,
        no_localization_ground_truth_or_claim=True,VAL_opened=False)
    json_new(directory/"fixed_TRAIN_attention_audit.json",result)
    return result

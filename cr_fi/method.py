"""CR-FI fixed C/D adapters; read-only reuse of the successful DINO-SSCBE B protocol."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path

from dino_sscbe.method import (DEPENDENCIES as BASE_DEPENDENCIES,NATIVE_PREFIXES,
    sha,read_json,json_new,csv_new,npz_new,load_train,runtime,environment,rng_sha,
    Guard as BGuard,load_feature_cache as B_load_feature_cache,flip_mask,assert_frozen)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "cr-fi-cub-seed0-fixed-v1"
FILES = ("method.py","train.py","evaluate.py","protocol.json","README_RUN_BY_OWNER.md")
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
        raise RuntimeError("CR-FI STOP: "+message)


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
    require(output.parent == (PACKAGE/"runs").resolve(),"output must be under cr_fi/runs")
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
    keys = (set(original)-{"protocol","arms"}) | {"seed","steps_per_epoch","total_updates","adapter_lr","dino","teacher","historical_F0"}
    require(all(c[k] == b[k] for k in keys),"the successful B data/loss/LR/teacher protocol changed")
    require(c["protocol"] == PROTOCOL and c["arms"] == ["C","D"] and c["adapter_parameters"] == dict(C=256128,D=255488)
        and c["adapter_parameter_difference"] == -640
        and c["fusion_interfaces"] == dict(
            C="frozen_ResNet_fc1000_plus_low_rank_residual_before_context_generators",
            D="residual_after_each_original_full_64D_context_generator_before_native_probability")
        and c["adapters"] == dict(
            C=dict(input=768,rank=144,output=1000,LayerNorm_eps=1e-5,bias=False,intermediate_activation=None,zero_last=True),
            D=dict(input=768,shared=32,routes=112,route_output=64,LayerNorm_eps=1e-5,bias=False,intermediate_activation=None,zero_all_routes=True))
        and c["decision"] == dict(D_Overall_must_exceed_both_C_and_B=True,D_Macro_F1_must_exceed_both_C_and_B=True,
            single_seed_signal_only=True,acknowledge_parameter_mismatch=True,no_search=True),"fixed CR-FI architecture/decision changed")
    ref = c["reference_B"]
    require(ref["run"] == "dino_sscbe/runs/seed0" and ref["checkpoint"] == "dino_sscbe/runs/seed0/B/model_epoch20.pt"
        and ref["checkpoint_sha256"] == "39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7"
        and ref["TRAIN_cache_sha256"] == "93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd"
        and ref["schedule_sha256"] == "3f02120b16903cd29f1bcb53f78d6dcf294dab91500b787ef109cd06e8bb155f"
        and ref["VAL_cache_sha256"] == "5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1"
        and ref["training_audit"] == "dino_sscbe/runs/seed0/B/training_audit.json"
        and ref["training_audit_sha256"] == DEPENDENCIES[ref["training_audit"]]
        and ref["adapter_parameters"] == 395264
        and ref["batch_receipts_sha256"] == "1242f46a8a313c3b37169486af61e40755c389556bf43634d7850feac7860e5d",
        "not the certified successful B reference")
    for record in (c["seed_sources"]["0"],c["historical_F0"],ref):
        require(sha(ROOT/record["checkpoint"]) == record["checkpoint_sha256"],"required C0/F0/B weight file missing/changed")
    return c,c["seed_sources"]["0"]


def sources():
    return {name:sha(ROOT/name) for name in list(DEPENDENCIES)+["cr_fi/"+f for f in FILES]}


def training_sources(values):
    return {k:v for k,v in values.items() if k not in {"cr_fi/evaluate.py","cr_fi/README_RUN_BY_OWNER.md"}}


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


def load_feature_cache(output,c,rows,labels):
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


def make_student(c,source,arm,device):
    import torch
    from concept_consistent_reweight.native import restore_clean,configure_student
    core,original = restore_clean(c,source,0,device)
    require(arm in ("C","D") and core.pre_concept_model.fc.weight.shape == (1000,512)
        and all(g[0].in_features == 1000 and g[0].out_features == 64 for g in core.concept_context_generators),
        "not the preserved native1000->112x64 interface")
    configure_student(core)
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(768,eps=1e-5,elementwise_affine=True)
            self.shared = torch.nn.Linear(768,144 if arm == "C" else 32,bias=False)
            if arm == "C":
                self.output = torch.nn.Linear(144,1000,bias=False)
                torch.nn.init.zeros_(self.output.weight)
            else:
                self.routes = torch.nn.ModuleList([torch.nn.Linear(32,64,bias=False) for _ in range(112)])
                for route in self.routes:
                    torch.nn.init.zeros_(route.weight)
        def forward(self,hD):
            u = self.shared(self.norm(hD))  # No extra nonlinearity in either arm.
            return self.output(u) if arm == "C" else torch.stack([route(u) for route in self.routes],dim=1)
    with torch.random.fork_rng(devices=[]):
        adapter = Adapter()
    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core,self.adapter,self.arm = core,adapter,arm
        def forward(self,images,hD):
            with torch.no_grad():
                h0 = self.core.pre_concept_model(images)  # Includes the original frozen512->1000 fc.
            require(h0.shape == (len(images),1000) and hD.shape == (len(images),768),"native/cache dimensions changed")
            residual = self.adapter(hD)
            before_context = h0+residual if self.arm == "C" else h0
            contexts,probabilities = [],[]
            for k,generator in enumerate(self.core.concept_context_generators):
                context = generator(before_context)
                if self.arm == "D":
                    # AFTER the complete original generator, including its LeakyReLU.
                    # No second activation, probability replacement, GT or classification shortcut.
                    context = context+residual[:,k,:]
                contexts.append(context.unsqueeze(1))
                probabilities.append(self.core.sigmoid(self.core.concept_prob_generators[
                    0 if self.core.shared_prob_gen else k](context)))
            context,p = torch.cat(contexts,dim=1),torch.cat(probabilities,dim=-1)
            positive,negative = context[:,:,:32],context[:,:,32:]
            z = self.core.compute_concept_embedding(positive,negative,p)
            flat,logits = self.core.predict_task_from_concept_embedding(z)
            require(z.shape[1:] == (112,32) and flat.shape[1] == 3584 and logits.shape[1] == 200
                    and torch.equal(flat,z.flatten(1)),"task logits bypass native embedding")
            return dict(p=p,z=z,logits=logits,positive=positive,negative=negative,residual=residual,
                        fused=before_context if self.arm == "C" else context,head_input=flat)
    model = Student().to(device).eval()
    require(sum(p.numel() for p in model.adapter.parameters()) == c["adapter_parameters"][arm],"adapter parameter count changed")
    terminals = [model.adapter.output] if arm == "C" else model.adapter.routes
    require(all((layer.weight == 0).all() and layer.bias is None for layer in terminals)
        and (model.adapter.norm.weight == 1).all() and (model.adapter.norm.bias == 0).all(),
        "terminal layer/LN does not match fixed zero initialization")
    assert_frozen(model)
    return model,original


def parameter_report(model):
    adapter = sum(p.numel() for p in model.adapter.parameters())
    return dict(arm=model.arm,original_core_total=sum(p.numel() for p in model.core.parameters()),
        original_native_trainable=sum(p.numel() for p in model.core.parameters() if p.requires_grad),
        new_adapter_trainable=adapter,total_student_parameters=sum(p.numel() for p in model.parameters()),
        total_student_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        existing_B_adapter_trainable=395264,C_adapter=256128,D_adapter=255488,D_minus_C=-640,
        D_relative_parameter_difference=-640/256128,D_has_more_parameters_than_C=False,
        forward_linear_MACs_per_image_excluding_LN_bias_and_backward=254592 if model.arm == "C" else 253952,
        DINO_encoder_outside_training_graph_using_same_frozen_cache=True,
        parameter_counts_do_not_include_shared_cached_DINO_encoder=True,
        exact_capacity_equivalence_claim=False)


def gradient_norms(named):
    import math
    import torch
    sums = {k:0. for k in ("context","probability","head","adapter_linear","adapter_LayerNorm","adapter_shared","adapter_terminal")}
    for name,param in named:
        require(param.grad is not None and torch.isfinite(param.grad).all(),"missing/nonfinite native/adapter gradient: "+name)
        squared = float(param.grad.double().square().sum())
        if name.startswith("adapter.norm."):
            sums["adapter_LayerNorm"] += squared
        elif name.startswith("adapter."):
            sums["adapter_linear"] += squared
            sums["adapter_shared" if name.startswith("adapter.shared.") else "adapter_terminal"] += squared
        else:
            group = "head" if name.startswith("core.c2y_model.") else "context" if name.startswith("core.concept_context_generators.") else "probability"
            sums[group] += squared
    return {k:math.sqrt(v) for k,v in sums.items()}


def route_gradient_audit(model):
    import torch
    if model.arm != "D":
        return dict(per_concept_route_gradients=None)
    norms = [float(layer.weight.grad.double().norm())
             for layer in model.adapter.routes]
    return dict(per_concept_route_gradient_norms=norms,nonzero_route_groups=sum(v>0 for v in norms),
                connected_route_groups=112,zero_gradients_are_reported_not_credited_as_effective=True)

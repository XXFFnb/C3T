"""CCFR full-dimensional fusion, immutable successful B adapters and audited TRAIN-only gate diagnostics."""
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
PROTOCOL = "ccfr-cub-seed0-fixed-v1"
DIAGNOSTIC_PINS = {
    "image_specific_concept_pilot/annotations.py":"b2455f15fcc2b859c29db31d670d6ed02dd7e7a0aa142d78d83f3f0714053790",
    "image_specific_concept_pilot/common.py":"0d1d58721f6973f31e310527844175c867dd3ddf9db4c1b694f8466d33dcd4b5"
}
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
        raise RuntimeError("CCFR STOP: "+message)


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
    require(output.parent == (PACKAGE/"runs").resolve(),"output must be under ccfr/runs")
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
    require(c["protocol"] == PROTOCOL and c["arms"] == ["C","D"] and c["adapter"] == b["adapter"]
        and c["late_residual"] == dict(input_dim=768,output_dim=1000,bias=True,zero_weight=True,zero_bias=True,
            normalization="share_existing_B_LayerNorm768",rank_upper_bound=768,no_intermediate_compression=True)
        and c["gating"] == dict(concepts=112,uncertainty="detach(4*pB*(1-pB))",gate="1+tanh(a+b*u)",
            a_init=0,b_init=0,extra_D_parameters=224,numerical_signal_tolerance=1e-6)
        and c["parameter_counts"] == dict(early_adapter=395264,Q=769000,C_gate=0,D_gate=224,
            C_total_new=1164264,D_total_new=1164488,C_total_trainable=9056497,D_total_trainable=9056721)
        and c["decision"] == dict(D_Overall_must_exceed_both_C_and_B=True,D_Macro_F1_must_exceed_both_C_and_B=True,
            nonconstant_gate_evidence_required_for_conditioning_claim=True,single_seed_signal_only=True,no_search=True),
        "fixed CCFR full-dimensional architecture/decision changed")
    require(c["image_level_diagnostic"] == dict(enabled=True,accepted_certainties=[3,4],conflicts="exclude",
        invalid="mask_no_class_level_fill",scope="VAL_only_after_both_training_arms",probability_threshold=.5,
        no_interventions=True),"image-level final diagnostic contract changed")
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
    paths = list(DEPENDENCIES)+["ccfr/"+f for f in FILES]
    paths += [name for name in DIAGNOSTIC_PINS if (ROOT/name).is_file()]
    return {name:sha(ROOT/name) for name in paths}


def training_sources(values):
    return {k:v for k,v in values.items() if k not in {"ccfr/evaluate.py","ccfr/README_RUN_BY_OWNER.md"} and k not in DIAGNOSTIC_PINS}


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
        for name in ("attributes.txt","images.txt","image_class_labels.txt","attributes/certainties.txt",
                     "attributes/image_attribute_labels.txt"):
            self.final.add((ROOT/"data/CUB_200_2011"/name).resolve())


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
    require(arm in ("C","D"),"only fixed C/D arms are supported")
    base,original = make_B_student(c,source,"B",device)  # Fresh C0 + original zero early adapter; never final B weights.
    reference_forward = type(base).forward
    with torch.random.fork_rng(devices=[]):
        Q = torch.nn.Linear(768,1000,bias=True)
        torch.nn.init.zeros_(Q.weight)
        torch.nn.init.zeros_(Q.bias)
        gates = torch.nn.ParameterDict({key:torch.nn.Parameter(torch.zeros(112)) for key in ("a","b")} if arm == "D" else {})
    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core,self.adapter,self.Q,self.gates,self.arm = base.core,base.adapter,Q,gates,arm
        def forward_B_architecture(self,images,hD):
            # Original pinned B implementation, using these SAME initial core/early-adapter weights.
            # In original B code only arm=="A" selects self-features; both C/D take the original DINO/B path.
            return reference_forward(self,images,hD)
        def forward(self,images,hD):
            hR = frozen_resnet_pool(self.core,images)
            normalized = self.adapter[0](hD)  # Original B LayerNorm768, shared by E and Q.
            early = self.adapter[1](normalized)  # Original complete768->512 early residual.
            hB = self.core.pre_concept_model.fc(hR+early)  # Frozen fc weights, LIVE input gradient.
            delta = self.Q(normalized)  # Full1000x768 matrix; no rank32/144 factorization.
            require(hB.shape == delta.shape == (len(images),1000),"early/full-dimensional feature interface changed")
            # Both arms perform this identical read-only base pass, so D has no extra image/base-context budget.
            with torch.no_grad():
                probabilities = []
                for k,generator in enumerate(self.core.concept_context_generators):
                    context = generator(hB.detach())
                    probabilities.append(self.core.sigmoid(self.core.concept_prob_generators[
                        0 if self.core.shared_prob_gen else k](context)))
                pB = torch.cat(probabilities,dim=-1)
            u = (4*pB*(1-pB)).detach()
            require(not u.requires_grad and u.grad_fn is None and not pB.requires_grad,"conditioning was not detached")
            g = (1+torch.tanh(self.gates["a"][None,:]+self.gates["b"][None,:]*u)
                 if self.arm == "D" else hB.new_ones((len(images),112)))
            require(torch.isfinite(g).all() and ((g>=0)&(g<=2)).all(),"invalid gate values")
            contexts,probabilities = [],[]
            global_features = hB+delta if self.arm == "C" else None
            slots = 0
            for k,generator in enumerate(self.core.concept_context_generators):
                fused = global_features if self.arm == "C" else hB+g[:,k:k+1]*delta
                context = generator(fused)
                contexts.append(context.unsqueeze(1))
                probabilities.append(self.core.sigmoid(self.core.concept_prob_generators[
                    0 if self.core.shared_prob_gen else k](context)))
                slots += 1
            context,p = torch.cat(contexts,dim=1),torch.cat(probabilities,dim=-1)
            positive,negative = context[:,:,:32],context[:,:,32:]
            z = self.core.compute_concept_embedding(positive,negative,p)
            flat,logits = self.core.predict_task_from_concept_embedding(z)
            require(slots == 112 and p is not pB and p.shape[1] == 112 and z.shape[1:] == (112,32)
                    and flat.shape[1] == 3584 and logits.shape[1] == 200 and torch.equal(flat,z.flatten(1)),
                    "fused concepts were not independently recomputed through the original native head")
            return dict(p=p,z=z,logits=logits,positive=positive,negative=negative,residual=delta,
                        fused=hB,head_input=flat,base_p=pB,u=u,g=g,slots_recomputed=slots)
    model = Student().to(device).eval()
    require(sum(p.numel() for p in model.adapter.parameters()) == 395264
            and sum(p.numel() for p in model.Q.parameters()) == 769000
            and sum(p.numel() for p in model.gates.parameters()) == (224 if arm == "D" else 0)
            and model.Q.weight.shape == (1000,768)
            and (model.Q.weight == 0).all() and (model.Q.bias == 0).all()
            and all((v == 0).all() for v in model.gates.values()),"zero/full-dimensional parameterization changed")
    assert_frozen(model)
    return model,original


def assert_frozen(model,inference=False):
    import torch
    from concept_consistent_reweight.native import assert_frozen_modes
    require(not model.training and all(not m.training for m in model.modules()
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),"model/backbone/BN must remain eval")
    assert_frozen_modes(model.core)
    for name,param in model.named_parameters():
        trainable = name.startswith(("adapter.","Q.","gates.")) or name.startswith(tuple("core."+p for p in NATIVE_PREFIXES))
        require(param.requires_grad == (trainable and not inference),"unexpected trainable scope: "+name)
        if not trainable:
            require(param.grad is None,"frozen parameter received gradient: "+name)


def parameter_report(model):
    early = sum(p.numel() for p in model.adapter.parameters())
    q = sum(p.numel() for p in model.Q.parameters())
    gate = sum(p.numel() for p in model.gates.parameters())
    return dict(arm=model.arm,original_core_total=sum(p.numel() for p in model.core.parameters()),
        original_native_trainable=sum(p.numel() for p in model.core.parameters() if p.requires_grad),
        early_B_adapter=early,Q_parameters=q,gate_parameters=gate,total_new_trainable=early+q+gate,
        total_student_parameters=sum(p.numel() for p in model.parameters()),
        total_student_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        Q_matrix_shape=list(model.Q.weight.shape),Q_rank_upper_bound=768,Q_initial_rank=0,
        Q_has_no_low_rank_factors=True,Q_shares_existing_B_LayerNorm=True,
        extra_D_parameters_vs_C=224,shared_frozen_DINO_encoder_excluded_from_student_count=True,
        DINO_identity_is_the_same_certified_B_cache=True)


def gradient_norms(named):
    import math
    import torch
    sums = {k:0. for k in ("context","probability","head","adapter_linear","adapter_LayerNorm","early_linear","Q","Q_weight","Q_bias","gate_a","gate_b")}
    for name,param in named:
        require(param.grad is not None and torch.isfinite(param.grad).all(),"missing/nonfinite gradient: "+name)
        value = float(param.grad.double().square().sum())
        if name.startswith("adapter.0."):
            sums["adapter_LayerNorm"] += value
        elif name.startswith("adapter.1."):
            sums["early_linear"] += value
            sums["adapter_linear"] += value
        elif name.startswith("Q."):
            sums["Q"] += value
            sums["Q_weight" if name == "Q.weight" else "Q_bias"] += value
            sums["adapter_linear"] += value
        elif name.startswith("gates."):
            sums["gate_a" if name == "gates.a" else "gate_b"] += value
        else:
            key = "head" if name.startswith("core.c2y_model.") else "context" if name.startswith("core.concept_context_generators.") else "probability"
            sums[key] += value
    return {k:math.sqrt(v) for k,v in sums.items()}


def analyse_fixed_TRAIN_gates(model,rows,cache,c,directory,device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    from concept_consistent_reweight.audit import state_sha
    before = state_sha(model.state_dict())
    loader = DataLoader(EvalImages(rows,c),batch_size=64,shuffle=False,num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    all_g,all_u = [],[]
    with torch.no_grad():
        for step,(indices,images) in enumerate(loader):
            np.testing.assert_array_equal(indices.numpy(),np.arange(step*64,step*64+len(indices)))
            values = model(images.to(device),torch.from_numpy(cache["primary"][indices.numpy()]).to(device))
            all_g.append(values["g"].cpu().numpy())
            all_u.append(values["u"].cpu().numpy())
    g,u = np.concatenate(all_g).astype(np.float64),np.concatenate(all_u).astype(np.float64)
    require(state_sha(model.state_dict()) == before,"fixed-weight TRAIN gate audit updated model/BN")
    a = model.gates["a"].detach().cpu().numpy().astype(np.float64) if model.arm == "D" else np.zeros(112)
    b = model.gates["b"].detach().cpu().numpy().astype(np.float64) if model.arm == "D" else np.zeros(112)
    g0,g1 = 1+np.tanh(a),1+np.tanh(a+b)
    within = g.std(0)
    tolerance = c["gating"]["numerical_signal_tolerance"]
    slot_names = read_json(directory.parent/"concept_order.json")["slots"]
    csv_new(directory/"final_TRAIN_gate_by_concept.csv",[
        dict(concept_slot=k,name=slot_names[k]["name"],gate_a=float(a[k]),gate_b=float(b[k]),
             gate_mean=float(g[:,k].mean()),gate_std_across_fixed_TRAIN_images=float(within[k]),
             gate_min=float(g[:,k].min()),gate_max=float(g[:,k].max()),u_std=float(u[:,k].std()),
             gate_at_u0=float(g0[k]),gate_at_u1=float(g1[k]),
             functional_u_response=float(g1[k]-g0[k]),
             within_image_variation=bool(within[k]>tolerance)) for k in range(112)])
    summary = dict(status="COMPLETE_FIXED_WEIGHTS_TRAIN_ONLY",images=4796,view="primary_only",
        optimizer_updates_in_this_audit=0,additional_TRAIN_image_forwards=4796,new_DINO_forwards=0,
        model_state_unchanged=True,final_model_state_sha256=before,VAL_opened=False,TEST_opened=False,
        gate_mean=float(g.mean()),gate_min=float(g.min()),gate_max=float(g.max()),
        between_concept_mean_gate_std=float(g.mean(0).std()),
        concepts_with_sample_varying_gate=int((within>tolerance).sum()),
        concepts_with_functional_uncertainty_response=int((np.abs(g1-g0)>tolerance).sum()),
        gate_a_norm=float(np.linalg.norm(a)),gate_b_norm=float(np.linalg.norm(b)),
        nonconstant_conditioning_observed=bool(((within>tolerance) & (np.abs(g1-g0)>tolerance)).any()),
        numerical_tolerance=tolerance,
        interpretation="fixed-final-weight sample variation is separate from concept-constant a scaling and online model drift")
    json_new(directory/"fixed_TRAIN_gate_audit.json",summary)
    return summary

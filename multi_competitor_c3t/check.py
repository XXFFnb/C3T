"""Owner-run algebra/native technical gates. Zero optimizer updates, no VAL/TEST or performance metrics."""
import sys
sys.dont_write_bytecode = True
import argparse
import math
import time
import traceback
from types import SimpleNamespace
from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,fixed_json,setup,config,init_run,
    sources,training_sources,Guard,data_bundle,runtime,environment,flip_mask,make_student,assert_frozen,
    evidence,reduce_terms,select_rivals,route_gate,gradient_probe,original_Top1,original_route_gate)


def compare_gradients(left,right,named,atol,rtol):
    import torch
    require(len(left)==len(right)==len(named),"gradient layout mismatch")
    largest = 0.
    for (name,_),a,b in zip(named,left,right):
        require((a is None)==(b is None),"dependency mismatch: "+name)
        if a is not None:
            require(torch.isfinite(a).all() and torch.isfinite(b).all(),"nonfinite comparison gradient")
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
            largest = max(largest,float((a-b).abs().max()))
    return largest


def original_equivalence(model,outputs,y,targets,legal,attribute,named,p):
    import torch
    old,legacy = original_Top1("D",model,outputs,y,targets,legal,attribute)
    new = evidence(model,outputs,y,targets,legal,attribute,k=1)
    settings = p["numerical_check"]
    for a,b in ((new["rivals"][:,0],legacy["rival"]),(new["mask"][:,0],legacy["mask"]),
                (new["t"][:,0],legacy["t"]),(new["w"][:,0],legacy["w"]),
                (new["q"][:,0],legacy["q"]),(new["M"],old)):
        torch.testing.assert_close(a,b,atol=settings["k1_forward_atol"],rtol=settings["k1_forward_rtol"])
    variables = [v for _,v in named]
    reference_gradients = torch.autograd.grad(old,variables,retain_graph=True,allow_unused=True)
    current_gradients = torch.autograd.grad(new["M"],variables,retain_graph=True,allow_unused=True)
    error = compare_gradients(reference_gradients,current_gradients,named,
        settings["fp32_gradient_atol"],settings["fp32_gradient_rtol"])
    zero = (outputs["positive"][:len(y)].sum()+outputs["negative"][:len(y)].sum())*0
    copied = reduce_terms(new["q"].repeat(1,3,1),new["t"].repeat(1,3,1),new["mask"].repeat(1,3,1),zero)
    errors = {}
    for key,value in (("K1_S",new["S"]),("triple_M",copied["M"]),("triple_S",copied["S"])):
        torch.testing.assert_close(value,old,atol=settings["duplication_loss_atol"],rtol=settings["duplication_loss_rtol"])
        gradients = torch.autograd.grad(value,variables,retain_graph=True,allow_unused=True)
        errors[key] = compare_gradients(reference_gradients,gradients,named,
            settings["fp32_gradient_atol"],settings["fp32_gradient_rtol"])
    return dict(status="PASS",K1_r_mask_t_W_q_loss_exact=True,K1_parameter_gradient_max_abs=error,
        repeated_and_S_gradient_max_abs=errors,original_gate=original_route_gate(model,outputs,y,legacy,named),
        no_change_to_original_Top1=True)


def algebra(p):
    import torch
    settings = p["numerical_check"]
    with torch.random.fork_rng(devices=[]):
        layer = torch.nn.Linear(6,4,bias=True,dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(24,dtype=torch.float64).reshape(4,6)/10-.5)
        layer.bias.zero_()
    model = SimpleNamespace(core=SimpleNamespace(c2y_model=torch.nn.Sequential(layer)))
    positive = torch.tensor([[[1.,-.2],[.4,.3],[-.1,.8]]]*6,dtype=torch.float64,requires_grad=True)
    negative = torch.tensor([[[-.3,.7],[.1,-.4],[.2,.5]]]*6,dtype=torch.float64,requires_grad=True)
    y = torch.tensor([0,0,1])
    legal = torch.tensor([True,True,False])
    targets = torch.tensor([[1.,0.,1.],[1.,float("nan"),1.],[float("nan")]*3],dtype=torch.float64)
    attribute = dict(states=torch.tensor([[1,0,1],[0,1,1],[0,0,-1],[1,1,0]],dtype=torch.int8),
        reliable=torch.tensor([[True,True,True],[True,True,True],[True,True,False],[True,True,True]]))
    outputs = dict(positive=positive,negative=negative,
        logits=torch.tensor([[9.,8.,7.,6.]]*6,dtype=torch.float64))
    bundle = evidence(model,outputs,y,targets,legal,attribute)
    expected = torch.tensor([[[True,True,False],[True,False,False],[False,True,True]],
        [[True,False,False],[True,False,False],[False,False,True]],[[False]*3]*3])
    torch.testing.assert_close(bundle["mask"],expected,atol=0,rtol=0)
    torch.testing.assert_close(bundle["h"],torch.tensor([[2,2,1],[2,0,1],[0,0,0]]),atol=0,rtol=0)
    torch.testing.assert_close(bundle["first"],torch.tensor([[0,0,2],[0,-1,2],[-1,-1,-1]]),atol=0,rtol=0)
    require(bundle["count"]==8,"wrong pooled denominator for unequal legal rank sizes")
    for arm in ("M","S"):
        from .objective import analytical_context_gradient
        gradients = torch.autograd.grad(bundle[arm],[positive,negative,layer.weight],retain_graph=True,allow_unused=True)
        expected_gradient = torch.zeros_like(positive)
        expected_gradient[:3] = analytical_context_gradient(bundle,arm)
        torch.testing.assert_close(gradients[0],expected_gradient,atol=settings["algebra_atol"],rtol=settings["algebra_rtol"])
        torch.testing.assert_close(gradients[1],-expected_gradient,atol=settings["algebra_atol"],rtol=settings["algebra_rtol"])
        require(gradients[2] is None and (gradients[0][3:]==0).all() and (gradients[0][2]==0).all(),
            "toy head/U/secondary gradient leak")
    # Stable tie: y=1 excluded, remaining class IDs0,2,3 in ascending order.
    tied = select_rivals(torch.ones((1,4),dtype=torch.float64),torch.tensor([1]),3)
    torch.testing.assert_close(tied,torch.tensor([[0,2,3]]),atol=0,rtol=0)
    cases = {}
    for name,L,c,attrs in (
        ("no_L",torch.zeros_like(legal),torch.full_like(targets,float("nan")),attribute),
        ("unreliable",legal,targets,dict(states=attribute["states"],reliable=torch.zeros_like(attribute["reliable"]))),
        ("no_opposite",legal,targets,dict(states=torch.tensor([[1,0,1]]*4,dtype=torch.int8),
            reliable=torch.ones((4,3),dtype=torch.bool)))):
        empty = evidence(model,outputs,y,c,L,attrs)
        require(empty["count"]==0,"empty fixture has supervision")
        for arm in ("M","S"):
            ge,gn = torch.autograd.grad(empty[arm],[positive,negative],retain_graph=True)
            require(float(empty[arm].detach())==0 and (ge==0).all() and (gn==0).all(),"empty loss/gradient not connected zero")
        cases[name] = "PASS"
    # Independent denominator/repetition check in double precision.
    q = torch.tensor([[[.7,-.9,.1]],[[1.2,.3,-.4]]],dtype=torch.float64,requires_grad=True)
    t = torch.tensor([[[1.,-1.,1.]],[[1.,1.,-1.]]],dtype=torch.float64)
    mask = torch.tensor([[[True,True,False]],[[True,False,True]]])
    zero = q.sum()*0
    one = reduce_terms(q,t,mask,zero)
    triple = reduce_terms(q.repeat(1,3,1),t.repeat(1,3,1),mask.repeat(1,3,1),zero)
    reference = torch.nn.functional.softplus(-t[mask]*q[mask]).mean()
    ref_grad, = torch.autograd.grad(reference,q,retain_graph=True)
    for value in (one["M"],one["S"],triple["M"],triple["S"]):
        torch.testing.assert_close(value,reference,atol=settings["algebra_atol"],rtol=settings["algebra_rtol"])
        gradient, = torch.autograd.grad(value,q,retain_graph=True)
        torch.testing.assert_close(gradient,ref_grad,atol=settings["algebra_atol"],rtol=settings["algebra_rtol"])
    extreme = torch.tensor([[[1e4,-1e4,0.]]],dtype=torch.float64,requires_grad=True)
    stable = reduce_terms(extreme,torch.ones_like(extreme),torch.ones_like(extreme,dtype=torch.bool),extreme.sum()*0)
    for arm in ("M","S"):
        g, = torch.autograd.grad(stable[arm],extreme,retain_graph=True)
        require(torch.isfinite(stable[arm]) and torch.isfinite(g).all(),"stable softplus failed")
    # Expected incompatible directions: same t, opposing head differences. Do not 'repair' cancellation.
    x = torch.zeros((),dtype=torch.float64,requires_grad=True)
    opposed_q = torch.stack((x,-x,x*0)).reshape(1,3,1)
    opposed = reduce_terms(opposed_q,torch.ones_like(opposed_q),
        torch.tensor([[[True],[True],[False]]]),x*0)
    gm, = torch.autograd.grad(opposed["M"],x,retain_graph=True)
    gs, = torch.autograd.grad(opposed["S"],x)
    torch.testing.assert_close(gm,torch.zeros_like(gm),atol=0,rtol=0)
    torch.testing.assert_close(gs,torch.full_like(gs,-.5),atol=0,rtol=0)
    d = torch.zeros(2,dtype=torch.float64,requires_grad=True)
    oriented = torch.tensor([[1.,0.],[-.5,math.sqrt(3)/2],[-.5,-math.sqrt(3)/2]],dtype=torch.float64)
    q3 = (oriented@d).reshape(1,3,1)
    cycle = reduce_terms(q3,torch.ones_like(q3),torch.ones_like(q3,dtype=torch.bool),d.sum()*0)
    gc, = torch.autograd.grad(cycle["M"],d)
    torch.testing.assert_close(gc,torch.zeros_like(gc),atol=settings["algebra_atol"],rtol=settings["algebra_rtol"])
    return dict(status="PASS",protocol=PROTOCOL,optimizer_updates=0,real_models_loaded=0,
        synthetic_head_only=True,CPU_only=True,unequal_rank_mask_count=8,empty_cases=cases,
        K1_reduction_and_triplication_invariance=True,analytic_gradients=True,stable_softplus=True,
        ties_exclude_y=True,expected_opposing_and_three_way_cancellation=True,no_conflict_repair=True,
        VAL_opened=False,TEST_opened=False,training_source_sha256=training_sources(sources(p)))


def verify_algebra(output,p):
    require(not (output/"failure_TECHNICAL_LOCK.json").exists(),"prior technical FAIL lock; owner review required")
    record = read_json(output/"ALGEBRA_CHECK.json")
    require(record["status"]=="PASS" and record["protocol"]==PROTOCOL and record["optimizer_updates"]==0
        and not record["VAL_opened"] and not record["TEST_opened"]
        and record["training_source_sha256"]==training_sources(sources(p)),"algebra check absent/failed/changed")
    return record


def native(output,c,source,repeat,p,device_name):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import TrainViews
    from concept_consistent_reweight.native import restore_clean,native_forward,base_objective,check_original_path
    from concept_consistent_reweight.audit import state_sha,verify_state,tensor_sha,array_sha
    verify_algebra(output,p)
    guard = Guard(c,source,output,repeat,p)
    rows,y,L,targets,names,attribute,meta,cache,cache_audit,inputs = data_bundle(output,c,source,repeat,p,guard)
    device = runtime(device_name)
    env = environment(device)
    require(env==cache_audit["environment"]==read_json(ROOT/repeat["paired_B_run"]/"environment.json"),
        "not the authenticated original B numerical/backend environment")
    teacher,initial = restore_clean(c,source,0,device)
    model,_ = make_student(c,source,"B",device)
    named = [(name,param) for name,param in model.named_parameters() if param.requires_grad]
    require(sum(param.numel() for _,param in named)==p["parameter_counts"]["student_trainable"],"parameter scope changed")
    before = dict(student=state_sha(model.state_dict()),teacher=state_sha(teacher.state_dict()))
    order = inputs[0][0][0]
    chosen = set([int(i) for i in order if L[i]][:8]+[int(i) for i in order if not L[i]][:8])
    indices = [int(i) for i in order if int(i) in chosen]
    require(len(indices)==16 and int(L[indices].sum())==8,"fixed TRAIN probe changed")
    dataset = TrainViews(rows,y,L,targets,c,0)
    loader = DataLoader(dataset,batch_sampler=[[(1,i) for i in indices]],num_workers=0,
        generator=torch.Generator().manual_seed(840002),pin_memory=True)
    batch = next(iter(loader))
    np.testing.assert_array_equal(batch["index"].numpy(),indices)
    np.testing.assert_array_equal(batch["L"].numpy(),L[indices])
    require(torch.isnan(batch["c"][~batch["L"]]).all(),"probe obtained U concept labels")
    flips = flip_mask(batch,c)
    primary = torch.from_numpy(cache["primary"][indices]).to(device)
    flipped = torch.from_numpy(cache["flipped"][indices]).to(device)
    hD = torch.cat((primary,torch.where(flips.to(device)[:,None],flipped,primary)),0)
    images = torch.cat((batch["primary"],batch["secondary"]),0).to(device)
    labels,legal,concepts = batch["y"].to(device),batch["L"].to(device),batch["c"].to(device)
    with torch.no_grad():
        tp,tz,tl = native_forward(teacher,images)
        old_error = check_original_path(teacher,images,(tp,tz,tl),c)
    outputs = model(images,hD)
    torch.testing.assert_close(outputs["p"],tp,atol=c["replay_p_atol"],rtol=0)
    torch.testing.assert_close(outputs["z"],tz,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(outputs["logits"],tl,atol=c["replay_logits_atol"],rtol=c["replay_logits_rtol"])
    require(torch.equal(outputs["logits"].argmax(1),tl.argmax(1)),"initial native predictions changed")
    torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)),outputs["logits"],atol=0,rtol=0)
    attrs = {key:torch.from_numpy(value).to(device) for key,value in attribute.items()}
    equivalence = original_equivalence(model,outputs,labels,concepts,legal,attrs,named,p)
    bundle = evidence(model,outputs,labels,concepts,legal,attrs)
    require(int(bundle["mask"][:,1:].sum())>0 and bool((bundle["h"]>1).any()),
        "fixed technical probe has no usable multiple-evidence coverage; stop review, do not replace samples")
    loss,terms,_ = base_objective(outputs["p"],outputs["logits"],tl,labels,concepts,legal,
        torch.ones(len(labels),device=device),c)
    routes = {arm:route_gate(model,outputs,labels,bundle,named,arm) for arm in p["arms"]}
    probe = gradient_probe(loss,bundle,named,p["extra_weight"])
    require(any(probe["effective_ranks"][1:]),"no usable added-rank parameter VJP in fixed TRAIN probe")
    gp, = torch.autograd.grad(torch.nn.functional.binary_cross_entropy(outputs["p"][:16][legal],concepts[legal]),
        outputs["p"],retain_graph=True)
    require((gp[16:]==0).all() and (gp[:16][~legal]==0).all(),"base concept BCE permission leak")
    for arm in p["arms"]:
        gradients = torch.autograd.grad(loss+.1*bundle[arm],[param for _,param in named],
            retain_graph=True,allow_unused=True)
        require(all(g is not None and torch.isfinite(g).all() for g in gradients),"total-loss gradient missing/nonfinite")
    require(all(param.grad is None for param in model.parameters()),"technical VJP contaminated .grad")
    assert_frozen(model)
    require(state_sha(model.state_dict())==before["student"] and state_sha(teacher.state_dict())==before["teacher"],
        "technical check changed parameters/BN")
    verify_state(teacher,initial)
    guard.clean()
    receipt = dict(status="PASS",protocol=PROTOCOL,probe_seed=0,epoch=1,images=16,two_view_images=32,
        legal_L_images=8,concept_U_images=8,optimizer_updates=0,performance_metrics_computed=False,
        indices_sha256=array_sha(np.asarray(indices,np.int64)),image_ids=[rows[i]["image_id"] for i in indices],
        primary_pixels_sha256=tensor_sha(batch["primary"]),secondary_pixels_sha256=tensor_sha(batch["secondary"]),
        actual_two_view_DINO_sha256=tensor_sha(hD),environment=env,K1_and_duplicate=equivalence,
        routes=routes,gradient_probe=probe,C0_original_path_max_error=old_error,
        initialization_max_logit_error=float((outputs["logits"]-tl).detach().abs().max()),
        same_state_M_S_mask_and_mass_matched=True,all_total_gradients_finite=True,
        parameters_and_BN_unchanged=True,TRAIN_U_concept_GT_used=0,VAL_opened=False,TEST_opened=False)
    fixed_json(output/"NATIVE_CHECK.json",receipt)
    marker = dict(status="PASS",protocol=PROTOCOL,optimizer_updates=0,VAL_opened=False,TEST_opened=False,
        training_source_sha256=training_sources(sources(p)),TRAIN_inputs=read_json(output/"TRAIN_INPUTS.json"),
        environment=env,artifact_sha256={name:sha(output/name) for name in ("ALGEBRA_CHECK.json","NATIVE_CHECK.json")},
        technical_only_not_performance_validation=True)
    fixed_json(output/"TECHNICAL_CHECK_COMPLETE.json",marker)
    print("TECHNICAL_CHECK_PASS optimizer_updates=0 no VAL/TEST; formal training remains a separate owner command",output,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("algebra","native"),default="algebra")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        require(not (output/"failure_TECHNICAL_LOCK.json").exists(),
            "prior technical FAIL lock: preserve this run and stop for owner review")
        c,source,repeat,p = config()
        init_run(output,c,p)
        if args.stage=="algebra":
            fixed_json(output/"ALGEBRA_CHECK.json",algebra(p))
            print("ALGEBRA_PASS synthetic CPU tensors/head only; no real model/VAL/TEST",output,flush=True)
        elif (output/"TECHNICAL_CHECK_COMPLETE.json").exists():
            from .method import verify_technical
            verify_technical(output,p)
            print("REUSE_TECHNICAL_PASS additional_model_forwards=0",output,flush=True)
        else:
            native(output,c,source,repeat,p,args.device)
    except BaseException as error:
        traceback.print_exc()
        failure = "failure_check_"+str(time.time_ns())+".json"
        json_new(output/failure,dict(status="FAIL_TECHNICAL",
            error=repr(error),traceback=traceback.format_exc(),formal_training_gate_passed=False,
            no_method_repair_or_performance_selection=True,VAL_opened=False,TEST_opened=False))
        lock = output/"failure_TECHNICAL_LOCK.json"
        if not lock.exists():
            json_new(lock,dict(status="FAIL_STOP",protocol=PROTOCOL,first_failure_file=failure,
                requires_owner_review=True,no_automatic_retry_or_training=True))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

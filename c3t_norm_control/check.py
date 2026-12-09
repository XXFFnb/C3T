"""Owner-run lightweight numerical checks. No optimizer updates, VAL, TEST or performance selection."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .method import (ROOT,PROTOCOL,require,sha,read_json,json_new,fixed_json,npz_new,
    setup,config,init_run,sources,training_sources,Guard,data_bundle,projection,reference_forward,
    make_student,assert_frozen,original_extra_loss,derivative_and_route_gate,projection_route_gate,magnitude_probe)


def algebra(p):
    import torch
    settings = p["numeric_check"]
    context = torch.tensor([[[1.1,-.4,.8,-.2,.7,-.6]]],dtype=torch.float64,requires_grad=True)
    radius = torch.tensor([[.9]],dtype=torch.float64)
    cotangent = torch.tensor([[[.3,-.7,.9,-.5,.4,.2]]],dtype=torch.float64)
    def scalar(value):
        part = projection(value[:,:,:3],value[:,:,3:],radius,p)
        return (torch.cat((part["positive"],part["negative"]),-1)*cotangent).sum()
    value = scalar(context)
    actual, = torch.autograd.grad(value,context)
    d = (context.detach()[:,:,:3]-context.detach()[:,:,3:])/2
    rho = d.norm(dim=-1)
    u = d/rho.unsqueeze(-1)
    gm = cotangent[:,:,:3]+cotangent[:,:,3:]
    gd_final = cotangent[:,:,:3]-cotangent[:,:,3:]
    gd = (radius/rho).unsqueeze(-1)*(gd_final-(gd_final*u).sum(-1,keepdim=True)*u)
    expected = torch.cat(((gm+gd)/2,(gm-gd)/2),-1)
    torch.testing.assert_close(actual,expected,atol=settings["pure_grad_atol"],rtol=settings["pure_grad_rtol"])
    finite_difference = torch.zeros_like(context)
    step = settings["pure_fd_step"]  # Finite-difference probe only; never a normalization denominator.
    for index in range(6):
        plus,minus = context.detach().clone(),context.detach().clone()
        plus[0,0,index] += step
        minus[0,0,index] -= step
        finite_difference[0,0,index] = (scalar(plus)-scalar(minus))/(2*step)
    torch.testing.assert_close(actual,finite_difference,atol=settings["pure_grad_atol"],rtol=settings["pure_grad_rtol"])
    cases = {}
    for key,ep,en in (
        ("zero_R_nonzero_raw",torch.tensor([[[1.,2.,3.]]],dtype=torch.float64),torch.tensor([[[-1.,.5,2.]]],dtype=torch.float64)),
        ("zero_R_zero_raw",torch.tensor([[[1.,2.,3.]]],dtype=torch.float64),torch.tensor([[[1.,2.,3.]]],dtype=torch.float64))):
        raw = torch.cat((ep,en),-1).requires_grad_(True)
        result = projection(raw[:,:,:3],raw[:,:,3:],torch.zeros((1,1),dtype=torch.float64),p)
        require(torch.equal(result["positive"],result["negative"]),"zero R is not exact")
        gradients, = torch.autograd.grad((torch.cat((result["positive"],result["negative"]),-1)*cotangent).sum(),raw)
        torch.testing.assert_close(gradients[:,:,:3]-gradients[:,:,3:],torch.zeros_like(ep),atol=1e-12,rtol=0)
        require(torch.isfinite(gradients).all(),"zero-R gradient nonfinite")
        cases[key] = "PASS"
    rejected = False
    try:
        same = torch.ones((1,1,3),dtype=torch.float64)
        projection(same,same,torch.ones((1,1),dtype=torch.float64),p)
    except RuntimeError as error:
        require("R>0 but raw d=0" in str(error),"unexpected zero-direction failure")
        rejected = True
    require(rejected,"undefined positive-R zero-raw direction was accepted")
    tiny = torch.tensor([[[1e-10,-2e-10,3e-10]]],dtype=torch.float32,requires_grad=True)
    near = projection(tiny,-tiny,torch.tensor([[1e-8]],dtype=torch.float64),p)
    gradient, = torch.autograd.grad(near["positive"].sum(),tiny)
    require(torch.isfinite(gradient).all(),"exact near-zero normalization VJP nonfinite")
    cases.update(positive_R_zero_raw_rejected=rejected,near_zero_exact_formula="PASS",
        no_epsilon_or_clamp=True,ordinary_forward_and_Jacobian="PASS")
    return dict(status="PASS",protocol=PROTOCOL,cases=cases,
        max_analytical_gradient_error=float((actual-expected).abs().max()),
        max_central_difference_gradient_error=float((actual-finite_difference).abs().max()),
        finite_difference_probe_step=step,denominator_additive=0,
        CPU_only=True,models_loaded=0,optimizer_updates=0,VAL_opened=False,TEST_opened=False,
        training_source_sha256=training_sources(sources(p)))


def verify_algebra(output,p):
    result = read_json(output/"ALGEBRA_CHECK.json")
    require(result["status"]=="PASS" and result["denominator_additive"]==0
        and result["optimizer_updates"]==0 and not result["VAL_opened"] and not result["TEST_opened"]
        and result["training_source_sha256"]==training_sources(sources(p)),
        "algebra gate absent, failed or from different code")
    return result


def native(output,c,source,repeat,p,device_name):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import TrainViews
    from concept_consistent_reweight.native import restore_clean,native_forward,base_objective,assert_frozen_modes
    from concept_consistent_reweight.audit import state_sha,tensor_sha,array_sha,verify_state
    from dino_sscbe.method import make_student as original_B
    from .method import runtime,environment,flip_mask
    verify_algebra(output,p)
    guard = Guard(c,source,output,repeat,p)
    rows,y,L,targets,names,attribute,meta,cache,cache_audit,inputs = data_bundle(output,c,source,repeat,p,guard)
    device = runtime(device_name)
    env = environment(device)
    require(env==cache_audit["environment"]==read_json(ROOT/repeat["paired_B_run"]/"environment.json"),
        "not the original B paired-run environment")
    teacher,initial = restore_clean(c,source,0,device)
    model,_ = make_student(c,source,"B",device,p)
    ordinary,_ = original_B(c,source,"B",device)
    before = dict(teacher=state_sha(teacher.state_dict()),fixed=state_sha(model.state_dict()),
        ordinary=state_sha(ordinary.state_dict()))
    order = inputs[0][0][0]
    take = set([int(i) for i in order if L[i]][:p["numeric_check"]["probe_L"]]+
               [int(i) for i in order if not L[i]][:p["numeric_check"]["probe_U"]])
    indices = [int(i) for i in order if int(i) in take]
    require(len(indices)==16 and int(L[indices].sum())==8,"fixed technical probe membership changed")
    dataset = TrainViews(rows,y,L,targets,c,0)
    loader = DataLoader(dataset,batch_sampler=[[(1,i) for i in indices]],num_workers=0,
        generator=torch.Generator().manual_seed(840002),pin_memory=True)
    batch = next(iter(loader))
    np.testing.assert_array_equal(batch["index"].numpy(),indices)
    np.testing.assert_array_equal(batch["L"].numpy(),L[indices])
    require(torch.isnan(batch["c"][~batch["L"]]).all(),"probe exposed U concept targets")
    flips = flip_mask(batch,c)
    primary = torch.from_numpy(cache["primary"][indices]).to(device)
    flipped = torch.from_numpy(cache["flipped"][indices]).to(device)
    hD = torch.cat((primary,torch.where(flips.to(device)[:,None],flipped,primary)),0)
    images = torch.cat((batch["primary"],batch["secondary"]),0).to(device)
    labels,legal,concepts = batch["y"].to(device),batch["L"].to(device),batch["c"].to(device)
    reference = reference_forward(teacher,images)
    with torch.no_grad():
        old_p,old_z,old_logits = native_forward(teacher,images)
        for key,expected in (("p",old_p),("z",old_z),("logits",old_logits)):
            torch.testing.assert_close(reference[key],expected,atol=0,rtol=0)
        original = ordinary(images,hD)
    outputs = model(images,hD,reference["radius"])
    for key in ("p","z","logits","positive","negative"):
        atol = c["replay_p_atol"] if key=="p" else c["replay_logits_atol"] if key=="logits" else 1e-5
        rtol = c["replay_logits_rtol"] if key=="logits" else 1e-5 if key in ("z","positive","negative") else 0
        torch.testing.assert_close(outputs[key],reference[key],atol=atol,rtol=rtol)
        torch.testing.assert_close(outputs[key],original[key],atol=atol,rtol=rtol)
    torch.testing.assert_close(outputs["logits"].argmax(1),reference["logits"].argmax(1),atol=0,rtol=0)
    # This checks the actual controlled probability input, not raw generator Contexts.
    rebuilt_p = torch.cat([model.core.sigmoid(model.core.concept_prob_generators[
        0 if model.core.shared_prob_gen else k](outputs["probability_context"][:,k].contiguous())) for k in range(112)],-1)
    torch.testing.assert_close(outputs["p"],rebuilt_p,atol=0,rtol=0)
    torch.testing.assert_close(model.core.c2y_model(outputs["z"].flatten(1)),outputs["logits"],atol=0,rtol=0)
    attr_gpu = {k:torch.from_numpy(v).to(device) for k,v in attribute.items()}
    potential,bundle = original_extra_loss("D",model,outputs,labels,concepts,legal,attr_gpu)
    named = [(name,param) for name,param in model.named_parameters() if param.requires_grad]
    raw_route = projection_route_gate(model,outputs,bundle)
    final_route = derivative_and_route_gate(model,outputs,labels,bundle,named)
    require(int(bundle["mask"].sum())>0 and raw_route["expected_tangent_norm"]>0,
        "fixed TRAIN probe has no usable C3T direction signal; stop for technical/design review, do not change samples")
    loss,terms,_ = base_objective(outputs["p"],outputs["logits"],reference["logits"],labels,concepts,legal,
        torch.ones(len(labels),device=device),c)
    magnitudes = magnitude_probe("D",loss,potential,outputs,legal,named,p["extra_weight"])
    gradients = torch.autograd.grad(loss+.1*potential,[v for _,v in named],retain_graph=True,allow_unused=True)
    require(all(g is not None and torch.isfinite(g).all() for g in gradients),"total-loss parameter gradient missing/nonfinite")
    for arm in p["arms"]:
        from .method import extra_loss
        extra,_ = extra_loss(arm,model,outputs,labels,concepts,legal,attr_gpu)
        torch.testing.assert_close(extra,potential if arm=="D_fixed" else potential*0,atol=0,rtol=0)
    # Non-initial Context fixture from these same inputs; no parameter is updated.
    ep,en = outputs["raw_positive"].detach(),outputs["raw_negative"].detach()
    midpoint,d = (ep.double()+en.double())/2,(ep.double()-en.double())/2
    changed = projection((midpoint+2*d).to(ep.dtype),(midpoint-2*d).to(en.dtype),reference["radius"],p)
    require(torch.isfinite(changed["positive"]).all(),"non-initial native Context fixture invalid")
    require(all(param.grad is None for param in model.parameters()),"VJP check contaminated .grad")
    assert_frozen(model)
    assert_frozen(ordinary)
    assert_frozen_modes(teacher,teacher=True)
    require(state_sha(model.state_dict())==before["fixed"] and state_sha(ordinary.state_dict())==before["ordinary"]
        and state_sha(teacher.state_dict())==before["teacher"],"technical check changed parameters or BN")
    verify_state(teacher,initial)
    guard.clean()
    # Permission VJP: original BCE only has primary authorized probability entries.
    gp, = torch.autograd.grad(torch.nn.functional.binary_cross_entropy(outputs["p"][:16][legal],concepts[legal]),
                              outputs["p"],retain_graph=True)
    require((gp[16:]==0).all() and (gp[:16][~legal]==0).all(),"BCE permission VJP failed")
    receipt = dict(status="PASS",protocol=PROTOCOL,probe_seed=0,epoch=1,images=16,two_view_images=32,
        legal_L_images=8,concept_U_images=8,optimizer_updates=0,performance_metrics_computed=False,
        image_ids=[rows[i]["image_id"] for i in indices],indices_sha256=array_sha(np.asarray(indices,np.int64)),
        primary_pixels_sha256=tensor_sha(batch["primary"]),secondary_pixels_sha256=tensor_sha(batch["secondary"]),
        features_sha256=tensor_sha(hD),environment=env,
        initial_C0_and_original_B_max_logit_error=float((outputs["logits"]-reference["logits"]).abs().max()),
        max_actual_radius_error=float(outputs["radius_abs_error"].max()),
        raw_projection_route=raw_route,final_native_C3T_route=final_route,gradient_magnitudes=magnitudes,
        original_C0_teacher_forward_reproduced=True,all_probability_logits_losses_controlled=True,
        all_total_gradients_finite=True,parameters_and_BN_unchanged=True,
        TRAIN_U_probability_BCE_gradient_leak=False,concept_GT_U_used=0,VAL_opened=False,TEST_opened=False)
    fixed_json(output/"NATIVE_CHECK.json",receipt)
    record = dict(status="PASS",protocol=PROTOCOL,optimizer_updates=0,VAL_opened=False,TEST_opened=False,
        training_source_sha256=training_sources(sources(p)),TRAIN_inputs=read_json(output/"TRAIN_INPUTS.json"),
        environment=env,artifact_sha256={"ALGEBRA_CHECK.json":sha(output/"ALGEBRA_CHECK.json"),
            "NATIVE_CHECK.json":sha(output/"NATIVE_CHECK.json")},technical_only_not_performance_validation=True)
    fixed_json(output/"TECHNICAL_CHECK_COMPLETE.json",record)
    print("TECHNICAL_CHECK_PASS optimizer_updates=0 no VAL/TEST; formal training is a separate owner command",output,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("algebra","native"),default="algebra")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    output = setup(args.run_tag)
    try:
        c,source,repeat,p = config()
        init_run(output,c,p)
        if args.stage=="algebra":
            fixed_json(output/"ALGEBRA_CHECK.json",algebra(p))
            print("ALGEBRA_PASS CPU-only small analytic tensors; no model/VAL/TEST",output,flush=True)
        elif (output/"TECHNICAL_CHECK_COMPLETE.json").exists():
            from .method import verify_technical
            verify_technical(output,p)
            print("REUSE_TECHNICAL_PASS additional_model_forwards=0",output,flush=True)
        else:
            native(output,c,source,repeat,p,args.device)
    except BaseException as error:
        traceback.print_exc()
        json_new(output/("failure_check_"+str(time.time_ns())+".json"),dict(status="FAIL_TECHNICAL",
            error=repr(error),traceback=traceback.format_exc(),formal_training_authorized_by_gate=False,
            no_epsilon_or_method_repair=True,VAL_opened=False,TEST_opened=False))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())

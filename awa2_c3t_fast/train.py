"""Owner-only paired FT0..3 × B/C/D/M; fixed final epoch20, no VAL/TEST access."""
from .common import *
from .runtime import arguments, identity, load_inputs, cpu_gate, native_gate, bind, failure


def native(core, cache_dir, rows, c, p, device):
    import copy
    import numpy as np
    import torch
    from .cache import load_dino, pool_forward
    from .data import canonical_views
    from .models import Student, from_features, ft_optimizer
    from awa2_c3t_generalization.objective import base_terms, evidence, analytical_context_gradient
    chosen = np.r_[np.flatnonzero(c['legal'])[:2],np.flatnonzero(~c['legal'])[:2]]
    pooled = np.load(cache_dir/'pool.npy',mmap_mode='r',allow_pickle=False)
    cls = np.load(cache_dir/'dino.npy',mmap_mode='r',allow_pickle=False)
    dino = load_dino(p,device)
    # Re-extract both actual canonical views; verify even if convolution batch
    # grouping changes low bits. Tolerances are technical gates, never tuned to scores.
    pixels = [canonical_views(rows[int(i)]['path']) for i in chosen]
    x = torch.cat([a for a,b in pixels]).to(device)
    dx = torch.cat([b for a,b in pixels]).to(device)
    with torch.no_grad():
        direct_pool = pool_forward(core.pre_concept_model,x)
        direct_dino = dino.forward_features(dx)['x_norm_clstoken']
    pool = torch.from_numpy(pooled[chosen].copy()).flatten(0,1).to(device)
    dinof = torch.from_numpy(cls[chosen].copy()).flatten(0,1).to(device)
    torch.testing.assert_close(pool,direct_pool,atol=3e-5,rtol=3e-5)
    torch.testing.assert_close(dinof,direct_dino,atol=3e-5,rtol=3e-5)
    # Primary-first, secondary-second layout, exactly the training base reference.
    n = len(chosen)
    pool = pool.reshape(n,2,512).transpose(0,1).reshape(2*n,512)
    dinof = dinof.reshape(n,2,768).transpose(0,1).reshape(2*n,768)
    torch.manual_seed(0)
    student = Student(copy.deepcopy(core)).to(device)
    ft_optimizer(student)  # Construct only, no step.
    outputs = student(pool,dinof)
    with torch.no_grad():
        teacher = from_features(core,core.pre_concept_model.fc(pool))['logits']
    torch.testing.assert_close(outputs['logits'],teacher,atol=0,rtol=0)
    y = torch.from_numpy(c['labels'][chosen]).to(device)
    targets = torch.from_numpy(c['targets'][chosen]).to(device)
    legal = torch.from_numpy(c['legal'][chosen]).to(device)
    attribute = {k:torch.from_numpy(c[k]).to(device) for k in ('states','reliable')}
    base = base_terms(outputs,teacher,y,targets,legal)
    routes = {}
    for k in (1,3):
        bundle = evidence(student.core.c2y_model[0],outputs,y,targets,legal,attribute,k)
        require(bundle['count'] > 0, 'native C3T probe has no authorized slots')
        values = [outputs[name] for name in ('positive','negative','p','z','logits')]+[
            student.core.c2y_model[0].weight,student.core.concept_prob_generators[0].weight]
        gradients = torch.autograd.grad(bundle['loss'],values,retain_graph=True,allow_unused=True)
        expect = analytical_context_gradient(bundle)
        torch.testing.assert_close(gradients[0][:n],expect,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(gradients[1][:n],-expect,atol=1e-6,rtol=1e-5)
        require(all(g is None for g in gradients[2:]), 'direct auxiliary head/probability gradient')
        routes[str(k)] = dict(valid_triples=bundle['count'], gradient_max_abs=float((gradients[0][:n]-expect).abs().max()))
    for arm in ('B','C','D','M'):
        terms = base_terms(student(pool,dinof),teacher,y,targets,legal)
        for key in base:
            torch.testing.assert_close(base[key],terms[key],atol=0,rtol=0)
    base['total'].backward()
    require(student.adapter[1].weight.grad.abs().sum()>0, 'adapter gradient lost through frozen FC')
    student.zero_grad(set_to_none=True)
    return dict(cache_vs_direct_tolerance=dict(atol=3e-5,rtol=3e-5), aux_routes=routes,
                base_identical_all_arms=True, zero_adapter_init_identical=True, optimizer_updates=0,
                trainable_parameters=5976819)


def main():
    parser = arguments(__doc__,('native','train'))
    # No performance-based seed or arm filtering option. All16 are predeclared.
    args = parser.parse_args()
    from .lineage import completed_stagea
    completed_stagea(args.stagea_run)
    out = output_dir(args.run_dir)
    configure_paths(out)
    from .guard import guard_for, worker_spec
    try:
        with guard_for(out,'ft_'+args.stage,stagea_run=args.stagea_run) as guard:
            cpu_gate()
            from .runtime import ft_initialization
            ft_initialization(args,out)
            device = owner_device(args.device,out,stagea_run=args.stagea_run)
            p,rows,c = load_inputs(guard)
            from .cache import load_stagea,check_cache,cache_identity
            cache_dir,audit = check_cache(out,cache_identity(out,p))
            core,stagea_sha = load_stagea(p,c,device,args.stagea_run)
            ident = identity(args,out,'finetune',epochs=20,batch_size=64,drop_last=False,
                             updates_per_model=9320,seeds=[0,1,2,3],arms=['B','C','D','M'],
                             StageA100_sha256=stagea_sha,cache_sha256=audit['sha256'])
            if args.stage == 'native':
                checks = native(core,cache_dir,rows,c,p,device)
                atomic_json(out/'FT_NATIVE_PASS.json',dict(status='PASS_FAST_FT_NATIVE',identity=ident,
                    optimizer_updates=0,checks=checks,VAL_opened=False,TEST_opened=False))
                print('AWA2_FAST_FT_NATIVE_PASS optimizer_updates=0',flush=True)
                return
            native_gate(out/'FT_NATIVE_PASS.json',ident)
            import copy
            import random
            import numpy as np
            import torch
            from .data import CacheRows,ft_schedule
            from .models import Student,ft_optimizer,ft_loss
            from .engine import run
            attribute = {k:torch.from_numpy(c[k]).to(device) for k in ('states','reliable')}
            core.eval().requires_grad_(False)
            for seed in (0,1,2,3):
                schedule = ft_schedule(len(rows),20,seed)
                for arm in ('B','C','D','M'):
                    directory = out/f'finetune_seed{seed}'/arm
                    directory.mkdir(parents=True,exist_ok=True)
                    arm_identity = dict(ident,seed=seed,arm=arm)
                    bind(directory,arm_identity)
                    if (directory/'TRAINING_COMPLETE.json').exists():
                        complete = read_json(directory/'TRAINING_COMPLETE.json')
                        require(complete['identity'] == arm_identity and complete['optimizer_updates'] == 9320
                                and sha(directory/'final_epoch20.pt') == complete['checkpoint_sha256'],
                                'completed FT arm changed')
                        print('REUSE_COMPLETE',seed,arm,flush=True)
                        continue
                    partial = (directory/'latest.pt').exists()
                    require(not partial or args.resume, 'partial FT arm requires --resume')
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    student = Student(copy.deepcopy(core)).to(device)
                    optimizer = ft_optimizer(student)
                    dataset = CacheRows(cache_dir,c,seed)
                    dataset.guard_spec = worker_spec(guard)
                    def objective(raw):
                        return ft_loss(student,core,raw,device,attribute,arm)
                    run(student,optimizer,None,dataset,schedule,directory,arm_identity,objective,
                        epochs=20,drop_last=False,device=device,resume=partial and args.resume)
                    del student,optimizer,dataset
            require(protected_identity() == read_json(PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json'), 'original files changed')
    except BaseException as error:
        failure(out,error)
        raise


if __name__ == '__main__':
    main()

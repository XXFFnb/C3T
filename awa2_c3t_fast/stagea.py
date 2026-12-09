"""Owner StageA100: legacy final gate or explicitly approved independent fresh run."""
from .common import *
from .runtime import arguments, settings, identity, bind, cpu_gate, native_gate, load_inputs, failure


def compare(reference, optimized, batch):
    import torch
    from .checkpoint import rng_state, restore_rng
    from .models import stagea_loss, checked_gradients
    from awa2_c3t_generalization.stagea_runtime import tensor_digest
    before = tensor_digest(reference.state_dict())
    rng = rng_state()
    reference.train()
    loss, terms = reference._run_step(batch, 0, train=True)
    loss.backward()
    restore_rng(rng)
    optimized.train()
    other, values = stagea_loss(optimized, batch)
    other.backward()
    torch.testing.assert_close(other, loss, atol=3e-6, rtol=3e-5)
    expected = torch.stack([terms[k] for k in ('loss','task_loss','c_loss_labeled','c_loss_unlabeled')])
    torch.testing.assert_close(values, expected, atol=3e-6, rtol=3e-5)
    max_error = 0.
    for (name,a), (other_name,b) in zip(reference.named_parameters(), optimized.named_parameters()):
        require(name == other_name and a.requires_grad == b.requires_grad, 'native layout changed')
        if a.requires_grad:
            torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=3e-5)
            max_error = max(max_error, float((a.grad-b.grad).abs().max()))
        else:
            require(a.grad is b.grad is None, 'frozen visual gradient')
    norms = checked_gradients(optimized, True)
    require(tensor_digest(reference.state_dict()) == before == tensor_digest(optimized.state_dict()),
            'zero-update native changed model/BN')
    reference.zero_grad(set_to_none=True)
    optimized.zero_grad(set_to_none=True)
    return dict(max_gradient_abs_error=max_error, loss_abs_error=float((loss-other).detach().abs()),
                trainable_parameters=sum(p.numel() for p in optimized.parameters() if p.requires_grad),
                gradient_norms=norms, no_updates=True, frozen_BN_and_state_unchanged=True)


def main():
    parser = arguments(__doc__, ('native','train'))
    parser.add_argument('--fresh-stagea',action='store_true',help='Independent fresh StageA; requires sealed positive switch plan')
    args = parser.parse_args()
    require(args.stagea_run is None, 'StageA initialization is fresh seed0, never a finetune checkpoint')
    if not args.fresh_stagea:
        owner_gate()
    out = output_dir(args.run_dir)
    configure_paths(out)
    from .guard import guard_for, worker_spec
    try:
        with guard_for(out, 'stagea_'+args.stage) as guard:
            cpu_gate()
            plan_sha = None
            if args.fresh_stagea:
                from .lineage import fresh_device,switch_authorization
                plan_sha = switch_authorization(out)
                plan = read_json(out/'SWITCH_APPROVAL.json')
                require(settings(args)==read_json(plan['benchmark'])['settings'],
                        'fresh StageA loader/diagnostic/checkpoint settings must match benchmark evidence')
                device = fresh_device(args.device,out)
            else:
                device = owner_device(args.device, out)
            p, rows, c = load_inputs(guard)
            ident = identity(args, out, 'stagea', epochs=100, batch_size=64, drop_last=True, updates=46500,
                             fresh_stagea=args.fresh_stagea,switch_plan_sha256=plan_sha,
                             initial_state_sha256=read_json(LIVE/'STAGEA_NATIVE_PASS.json')['initial_state_sha256'])
            from awa2_c3t_generalization.stagea import load_knn, optimizer_settings
            from awa2_c3t_generalization.stagea_model import fresh_model
            from .models import use_single_pass, stagea_loss
            from .data import StageAImages, schedule_for, to_device
            arrays, _ = load_knn(LIVE, c)
            model, initial = fresh_model(p, c['stagea_concept_weights'], device)
            require(initial == read_json(LIVE/'STAGEA_NATIVE_PASS.json')['initial_state_sha256'], 'seed0 init changed')
            if args.stage == 'native':
                import copy
                import numpy as np
                from torch.utils.data import default_collate
                fast = use_single_pass(copy.deepcopy(model))
                data = StageAImages(rows, c, arrays)
                indices = np.r_[np.flatnonzero(c['legal'])[:32], np.flatnonzero(~c['legal'])[:32]]
                raw = default_collate([data[(1,int(i))] for i in indices])
                checks = compare(model, fast, to_device(raw, device))
                native_receipt = dict(status='PASS_FAST_STAGEA_NATIVE', identity=ident,
                    optimizer_updates=0, checks=checks, VAL_opened=False, TEST_opened=False)
            else:
                native_gate(out/'STAGEA_NATIVE_PASS.json', ident)
                directory = out/'stagea'
                directory.mkdir(exist_ok=True)
                bind(directory, ident)
                require(not (directory/'TRAINING_COMPLETE.json').exists(), 'new StageA already complete; reuse final epoch100')
                model = use_single_pass(model)
                optimizer, scheduler = optimizer_settings(model)
                dataset = StageAImages(rows, c, arrays)
                dataset.guard_spec = worker_spec(guard)
                schedule = schedule_for(len(rows), 100, 0)
                from .engine import run
                from awa2_c3t_generalization.stagea_runtime import array_digest
                def objective(raw):
                    loss, terms = stagea_loss(model, to_device(raw, device))
                    return loss, terms, None
                def diagnostics(raw, bundle):
                    return dict(augmented_pixels_sha256=array_digest(raw[0].numpy()),
                                view_seed_sha256=array_digest(raw[7].numpy()))
                run(model, optimizer, scheduler, dataset, schedule, directory, ident, objective,
                    epochs=100, drop_last=True, device=device, resume=args.resume, diagnostic_extra=diagnostics)
            require(protected_identity() == read_json(PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json'), 'original files changed')
        # Publish only after the final provenance comparison AND guard.__exit__
        # succeed. A numerical comparison alone is not a completed native PASS.
        if args.stage == 'native':
            atomic_json(out/'STAGEA_NATIVE_PASS.json', native_receipt)
            print('AWA2_FAST_STAGEA_NATIVE_PASS optimizer_updates=0', flush=True)
    except BaseException as error:
        failure(out, error)
        raise


if __name__ == '__main__':
    main()

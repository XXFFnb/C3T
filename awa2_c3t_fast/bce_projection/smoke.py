"""Small synthetic CPU checks, including real Adam receipt and state formula."""
import argparse
import copy
from pathlib import Path

from ..common import atomic_json, configure_paths, require
from .protocol import DEFAULT_RUN, experiment_source


def checks(out):
    import numpy as np
    import torch
    from .. import checkpoint
    from ..data import CommittedSampler
    from .gradients import (ReceiptHook, add, adam_descent, adam_metrics, component,
                            dot, norm, parameters, surrogate, transform)
    torch.manual_seed(913)
    names = ('core.concept_context_generators.0.weight', 'adapter.1.weight',
             'core.concept_prob_generators.0.weight', 'core.c2y_model.0.weight')
    # Includes a non-conflict, conflict, zero BCE, zero C3T, and antiparallel edge.
    cases = []
    for b, t in (([1., 0.], [-1., 2.]), ([1., 0.], [1., 2.]),
                 ([0., 0.], [1., 2.]), ([1., 0.], [0., 0.]), ([1., 0.], [-2., 0.])):
        gb = (torch.tensor(b), torch.tensor(b), None, None)
        gt = (torch.tensor(t), torch.tensor(t), None, None)
        before = tuple(x.clone() for x in gb[:2]+gt[:2])
        gp, gn, summary = transform(names, gb, gt)
        for i in (0, 1):
            torch.testing.assert_close(norm([gp[i]]), norm([gn[i]]), rtol=1e-6, atol=1e-8)
            require(float(dot([gp[i]], [gb[i]])) >= -1e-8, 'orthogonality smoke failed')
        require(all(torch.equal(x, y) for x, y in zip(before, gb[:2]+gt[:2])), 'projection mutated inputs')
        cases.append(summary)

    # Two tensors in a module: must project once on their concatenation.
    multi_names = (names[0], 'core.concept_context_generators.0.bias', names[1])
    b = (torch.tensor([2., 0.]), torch.tensor([1.]), torch.tensor([0., 0.]))
    t = (torch.tensor([-1., 2.]), torch.tensor([3.]), torch.tensor([1., 0.]))
    p, _, summary = transform(multi_names, b, t)
    require(not summary['context']['triggered'] and all(torch.equal(x, y) for x, y in zip(t, p)),
            'projection was incorrectly applied per tensor rather than per module')

    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = torch.nn.Module()
            self.core.concept_context_generators = torch.nn.Linear(2, 2, bias=False)
            self.core.concept_prob_generators = torch.nn.Linear(2, 1, bias=False)
            self.core.c2y_model = torch.nn.Linear(2, 2, bias=False)
            self.adapter = torch.nn.Linear(2, 2, bias=False)
            self.frozen = torch.nn.Parameter(torch.tensor([3.]), requires_grad=False)
    model = Fixture()
    names, params = parameters(model)
    optimizer = torch.optim.Adam(params, lr=1e-3, betas=(.9, .999), eps=1e-8, weight_decay=0)
    hook = ReceiptHook(optimizer, model)
    schedule = np.arange(16).reshape(4, 4)
    sampler = CommittedSampler(schedule, 64, False)
    generator = torch.Generator().manual_seed(4)
    resumed = None
    errors, negative_adam = [], []
    for step in range(4):
        if step == 2:
            # Exercise the actual shared checkpoint loader, including Adam's
            # moments and committed sampler; this is a tiny synthetic model.
            path = out/'synthetic_resume.pt'
            identity = dict(fixture='BCE_PROJECTION_SYNTHETIC_ONLY')
            checkpoint.save(path, model, optimizer, None, sampler, generator,
                            identity, dict(updates=step))
            restored = Fixture()
            restored_names, restored_params = parameters(restored)
            restored_optimizer = torch.optim.Adam(restored_params, lr=1e-3)
            restored_sampler = CommittedSampler(schedule, 64, False)
            progress = checkpoint.load(path, restored, restored_optimizer, None,
                restored_sampler, torch.Generator(), identity)
            require(progress['updates'] == step and restored_sampler.state_dict() == sampler.state_dict()
                and names == restored_names, 'full-state synthetic resume cursor changed')
            require(all(torch.equal(p, q) for p, q in zip(params, restored_params)),
                    'full-state synthetic resume parameters changed')
            resumed = restored, restored_params, restored_optimizer
        optimizer.zero_grad(set_to_none=True)
        ce = sum((p.square().sum()*.7) for p in params)
        kl = sum((p.sum()*.03) for p in params)
        bce = sum((p.square().sum()*.2) for n, p in zip(names, params) if 'c2y_model' not in n)
        aux = sum((p.sum()*.025) for n, p in zip(names, params)
                  if 'concept_context' in n or n.startswith('adapter'))
        gb, gt = component(bce, params), component(aux, params)
        gp, gn, _ = transform(names, gb, gt)
        base_reference = torch.autograd.grad(ce+kl+bce, params, retain_graph=True)
        base = component(ce+kl+bce, params, retain_graph=False)
        require(all(torch.equal(x, y) for x, y in zip(base, base_reference)), 'base gradients changed')
        final = add(base, gp if step % 2 == 0 else gn)
        predicted = adam_descent(optimizer, params, final)
        metrics = adam_metrics(optimizer, names, params, base, gb, gt, gp, gn)
        negative_adam.append(metrics)
        value = surrogate(params, final, ce.detach()+kl.detach()+bce.detach()+aux.detach())
        value.backward()
        require(all(torch.equal(p.grad, g) for p, g in zip(params, final)), 'backward added or overwrote components')
        hook.expected = params, final
        before = [p.detach().clone() for p in params]
        optimizer.step()
        if step == 2:
            restored, restored_params, restored_optimizer = resumed
            restored_hook = ReceiptHook(restored_optimizer, restored)
            restored_final = tuple(g.clone() for g in final)
            surrogate(restored_params, restored_final, torch.tensor(0.)).backward()
            restored_hook.expected = restored_params, restored_final
            restored_optimizer.step()
            require(all(torch.equal(p, q) for p, q in zip(params, restored_params)),
                    'restored Adam received a different final gradient/update')
            for p, q in zip(params, restored_params):
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    require(torch.equal(optimizer.state[p][key], restored_optimizer.state[q][key]),
                            'restored Adam moments diverged')
            require(restored_hook.checked == 1, 'restored optimizer receipt missing')
            restored_hook.handle.remove()
        error = max(float((old-p.detach()-d).abs().max()) for old, p, d in zip(before, params, predicted))
        require(error < 8e-8, 'Adam next-step counterfactual disagrees with actual step')
        errors.append(error)
        sampler.commit()
        sampler.next_epoch()
    require(hook.checked == 4 and model.frozen.grad is None, 'Adam hook or frozen parameters failed')
    hook.handle.remove()
    # A counterexample: a positive BCE dot before diagonal scaling can become
    # negative afterwards. Protecting Euclidean gradients is not an Adam proof.
    gb, gp = torch.tensor([1., 1.]), torch.tensor([1., -1.])
    require(float(gb@gp) == 0 and float(gb@(torch.tensor([.1, 1.])*gp)) < 0,
            'Adam caveat counterexample failed')
    return dict(edge_cases=cases, module_projection_not_per_tensor=True,
        base_gradient_exact=True, injected_gradient_exact=True, Adam_receipt_checks=hook.checked,
        Adam_formula_max_errors=errors, Adam_Euclidean_counterexample=True,
        frozen_and_head_probability_paths_checked=True, full_state_resume_exact=True,
        synthetic_optimizer_updates=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    from ..common import PACKAGE
    require(out.is_relative_to(PACKAGE/'runs'), 'isolated output required')
    configure_paths(out)
    from ..guard import guard_for
    with guard_for(out, 'projection_cpu_smoke') as guard:
        import torch
        torch.set_num_threads(2)
        require(not torch.cuda.is_initialized(), 'CPU smoke initialized CUDA')
        for path in Path(__file__).parent.glob('*.py'):
            compile(path.read_text(), str(path), 'exec')
        result = checks(out)
        guard.clean()
        atomic_json(out/'CPU_SMOKE_PASS.json', dict(status='PASS_BCE_PROJECTION_SYNTHETIC_CPU',
            experiment_source=experiment_source(), tests=result, GPU_used=False,
            formal_optimizer_updates=0, TRAIN_updates=0, VAL_opened=False, TEST_opened=False))
        print('PASS_BCE_PROJECTION_CPU_SMOKE', result['Adam_formula_max_errors'], flush=True)


if __name__ == '__main__':
    main()

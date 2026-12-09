"""CPU-only equivalence and timing; no real-data optimizer steps, no CUDA."""
import argparse
import copy
import time
from pathlib import Path

from ..common import atomic_json, configure_paths, read_json, require, sha
from ..bce_projection.protocol import DEFAULT_RUN, STAGEA, source_files
from .protocol import speed_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    configure_paths(out)
    from ..bce_projection.prepare import validate_ready
    from ..lineage import completed_stagea
    ready = validate_ready(out, completed_stagea(args.stagea_run)['sha256'])
    from ..guard import guard_for
    with guard_for(out, 'projection_speed_cpu', extra=source_files(Path(ready['source_run'])),
                   stagea_run=args.stagea_run) as guard:
        import numpy as np
        import torch
        torch.set_num_threads(4)
        require(not torch.cuda.is_initialized(), 'CPU check cannot initialize CUDA')
        directory = out/'runtime/speed'
        directory.mkdir(parents=True, exist_ok=True)
        for path in Path(__file__).parent.glob('*.py'):
            compile(path.read_text(), str(path), 'exec')
        from ..bce_projection import gradients as reference
        from ..bce_projection.smoke import checks
        from ..bce_projection.train import build_objective
        from ..models import Student, ft_optimizer
        from ..cache import cache_identity, check_cache, load_stagea
        from ..runtime import load_inputs
        from ..data import CacheRows
        from awa2_c3t_generalization.stagea_runtime import tensor_digest
        from . import kernels
        methods = {name: getattr(reference, name) for name in
                   ('dot', 'norm', 'cosine', 'transform', 'surrogate')}
        old_receipt = reference.ReceiptHook.check
        baseline = directory/'reference_fixture'
        packed = directory/'packed_fixture'
        baseline.mkdir(exist_ok=True)
        packed.mkdir(exist_ok=True)
        old_smoke = checks(baseline)
        # Real full64, tail13, plus a preserved S-E3 final state. The exact
        # model forward/component gradient code stays untouched in both paths.
        p, _, c = load_inputs(guard)
        cache, _ = check_cache(out, cache_identity(out, p))
        teacher, _ = load_stagea(p, c, 'cpu', args.stagea_run)
        teacher.eval().requires_grad_(False)
        torch.manual_seed(0)
        model = Student(copy.deepcopy(teacher))
        dataset = CacheRows(cache, c, 0)
        schedule = np.load(out/'sampling/schedule_FT0.npy', allow_pickle=False)
        attrs = {k: torch.from_numpy(c[k]) for k in ('states', 'reliable')}
        optimizer = ft_optimizer(model)
        hook = reference.ReceiptHook(optimizer, model)
        audits = []
        timings = {}
        for snapshot in ('StageA0', 'S-E3_epoch20'):
            if snapshot != 'StageA0':
                saved = torch.load(Path(ready['source_run'])/'finetune_seed0/S-E3/final_epoch20.pt',
                                   map_location='cpu', weights_only=True)
                model.load_state_dict(saved['model'])
                optimizer.load_state_dict(saved['optimizer'])
                del saved
            before = tensor_digest(model.state_dict())
            for label, epoch, ids in (('full64', 1, schedule[0, :64]),
                                      ('tail13', 20, schedule[-1, -13:])):
                raw = torch.utils.data.default_collate([dataset[(epoch, int(i))] for i in ids])
                for arm in ('P', 'N'):
                    for name, method in methods.items():
                        setattr(reference, name, method)
                    reference.ReceiptHook.check = old_receipt
                    model.zero_grad(set_to_none=True)
                    state = dict(start_updates=0, calls=0, low_counts=dict(context=0, adapter=0), directory=directory)
                    started = time.perf_counter()
                    loss, terms, bundle = build_objective(model, teacher, raw, torch.device('cpu'),
                        attrs, arm, optimizer, state, hook)
                    loss.backward()
                    hook.check(optimizer, (), {})
                    original_seconds = time.perf_counter()-started
                    expected = tuple(p.grad.clone() for p in model.parameters() if p.requires_grad)
                    expected_terms = terms.clone()
                    expected_modules = bundle['projection_record']['modules']
                    del loss, bundle
                    kernels.install()
                    model.zero_grad(set_to_none=True)
                    state = dict(start_updates=0, calls=0, low_counts=dict(context=0, adapter=0), directory=directory)
                    started = time.perf_counter()
                    chosen_build = build_objective
                    if snapshot == 'S-E3_epoch20' and label == 'tail13' and arm == 'N':
                        from .train import verified_builder
                        fixture_root = directory/'verification_fixture'
                        (fixture_root/'runtime/speed').mkdir(parents=True, exist_ok=True)
                        chosen_build = verified_builder(build_objective, fixture_root, arm)
                    loss, terms, bundle = chosen_build(model, teacher, raw, torch.device('cpu'),
                        attrs, arm, optimizer, state, hook)
                    loss.backward()
                    hook.check(optimizer, (), {})
                    packed_seconds = time.perf_counter()-started
                    actual = tuple(p.grad for p in model.parameters() if p.requires_grad)
                    torch.testing.assert_close(terms, expected_terms, rtol=0, atol=0)
                    max_abs = max(float((a-b).abs().max()) for a, b in zip(actual, expected))
                    delta = methods['norm'](tuple(a-b for a, b in zip(actual, expected)))
                    relative = float(delta)/max(float(methods['norm'](expected)), 1e-30)
                    require(relative < 2e-7 and max_abs < 3e-7, 'packed final gradient differs')
                    require(all(bundle['projection_record']['modules'][m]['triggered'] ==
                        expected_modules[m]['triggered'] for m in ('context', 'adapter')), 'projection trigger changed')
                    audits.append(dict(snapshot=snapshot, batch=label, arm=arm,
                        forward_terms_exact=True, final_gradient_max_abs_error=max_abs,
                        final_gradient_relative_L2_error=relative,
                        original_CPU_seconds=original_seconds, packed_CPU_seconds=packed_seconds))
                    del loss, bundle, expected, actual
            require(tensor_digest(model.state_dict()) == before, 'CPU audit changed real parameters')
        hook.handle.remove()
        new_smoke = checks(packed)
        # Isolate housekeeping work from model forward/backward in a synthetic
        # module layout of the original dimensions. This is a CPU timing only.
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        names = tuple(n for n, _ in named)
        bce = tuple(torch.randn_like(p)*.01 if 'c2y_model.' not in n else None for n, p in named)
        aux = tuple(torch.randn_like(p)*.01 if 'concept_context_generators.' in n or 'adapter.' in n
                    else None for n, p in named)
        for mode, method in (('original', methods['transform']), ('packed', kernels.transform)):
            # Restore helper globals used by the original transform.
            for name, value in methods.items():
                setattr(reference, name, value)
            method(names, bce, aux)
            started = time.perf_counter()
            for _ in range(4):
                method(names, bce, aux)
            timings[mode+'_CPU_seconds_per_transform'] = (time.perf_counter()-started)/4
        require(not torch.cuda.is_initialized(), 'CUDA initialized during CPU check')
        guard.clean()
        atomic_json(directory/'CPU_SPEED_PASS.json', dict(status='PASS_PACKED_PROJECTION_CPU',
            speed_source=speed_source(), projection_ready_sha256=sha(out/'PROJECTION_READY.json'),
            checks=audits, old_synthetic_smoke=old_smoke, packed_synthetic_smoke=new_smoke,
            bookkeeping_CPU_timings=timings, formal_optimizer_updates=0, GPU_used=False,
            VAL_opened=False, TEST_opened=False, guard_denied_requests=len(guard.events),
            model_forward_unchanged=True, component_autograd_unchanged=True,
            actual_Adam_implementation_unchanged=True))
        print('PASS_PACKED_PROJECTION_CPU', audits, timings, flush=True)


if __name__ == '__main__':
    main()

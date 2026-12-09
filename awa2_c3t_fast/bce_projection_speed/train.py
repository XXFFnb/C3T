"""Owner execution adapter for audited packed gradient bookkeeping.

The original immutable train main, model, losses, sampling, optimizer and
checkpoints remain in use. Execution provenance is saved separately in runtime.
"""
import argparse
import time
from pathlib import Path

from ..common import atomic_json, read_json, require, sha
from ..bce_projection.protocol import DEFAULT_RUN
from .protocol import speed_source


def verified_builder(original_build, out, arm):
    """First actual batch: compare both runtimes before any optimizer step.

    Exact model arithmetic stays native. Packed float64 reduction order may
    differ, so numerical agreement is checked explicitly on the owner device.
    """
    import copy
    from types import SimpleNamespace
    from ..bce_projection import gradients
    from . import kernels
    # Captured from the on-disk original module, supplied by the guard installer.
    original_helpers = kernels.ORIGINAL_HELPERS
    checked = False
    timer = dict(start=None, completed=0)

    def build(*args, **kwargs):
        nonlocal checked
        require(not kwargs and len(args) == 9, 'unexpected objective interface')
        student, teacher, raw, device, attrs, selected_arm, optimizer, state, hook = args
        if timer['start'] is None:
            timer['start'] = time.perf_counter()

            def progress(opt, positional, keywords):
                timer['completed'] += 1
                n = timer['completed']
                if n % 100 == 0:
                    elapsed = time.perf_counter()-timer['start']
                    atomic_json(out/f'runtime/speed/SPEED_PROGRESS_{arm}.json', dict(
                        optimizer_updates_this_segment=n, current_update=state['start_updates']+n,
                        elapsed_seconds=elapsed, updates_per_second=n/elapsed,
                        speed_source=speed_source(), no_extra_optimizer_steps=True))
                    print('PACKED_SPEED', arm, state['start_updates']+n,
                          round(n/elapsed, 3), 'updates/s', flush=True)
            optimizer.register_step_post_hook(progress)
        before_state = dict(state, low_counts=copy.copy(state['low_counts'])) if not checked else None
        result = original_build(*args)
        if not checked:
            import torch
            expected_params, packed_grads = hook.expected
            shadow = SimpleNamespace(expected=None)
            try:
                for name, value in original_helpers.items():
                    setattr(gradients, name, value)
                native = original_build(student, teacher, raw, device, attrs, selected_arm,
                    optimizer, before_state, shadow)
            finally:
                kernels.install()
            torch.testing.assert_close(result[1], native[1], rtol=0, atol=0)
            require(all(p is q for p, q in zip(expected_params, shadow.expected[0])),
                    'runtime parameter ordering differs')
            native_grads = shadow.expected[1]
            delta = kernels.flat([a-b for a, b in zip(packed_grads, native_grads)])
            max_error = float(delta.abs().max())
            relative = float(kernels.norm([delta]))/max(float(kernels.norm(native_grads)), 1e-30)
            require(relative < 2e-7 and max_error < 3e-7, 'owner-device gradient equivalence failed')
            for module in ('context', 'adapter'):
                require(result[2]['projection_record']['modules'][module]['triggered'] ==
                        native[2]['projection_record']['modules'][module]['triggered'],
                        'owner-device projection trigger differs')
            atomic_json(out/f'runtime/speed/OWNER_PARITY_{arm}.json', dict(
                arm=arm, device=str(device), first_update=state['start_updates']+1,
                status='PASS_SAME_STATE_NATIVE_PACKED', source=speed_source(),
                forward_loss_terms_exact=True, final_gradient_max_abs_error=max_error,
                final_gradient_relative_L2_error=relative, extra_optimizer_steps=0))
            print('OWNER_NATIVE_PACKED_PARITY', arm, max_error, relative, flush=True)
            checked = True
        return result
    return build


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--arm', choices=('P', 'N'), required=True)
    parser.add_argument('--resume', action='store_true')
    args, _ = parser.parse_known_args()
    out = args.run_dir.resolve()
    passed = read_json(out/'runtime/speed/CPU_SPEED_PASS.json')
    require(passed['status'] == 'PASS_PACKED_PROJECTION_CPU'
        and passed['speed_source'] == speed_source()
        and passed['projection_ready_sha256'] == sha(out/'PROJECTION_READY.json')
        and not passed['GPU_used'] and passed['formal_optimizer_updates'] == 0,
        'matching packed CPU equivalence PASS required')
    from .. import guard as guarded
    original = guarded.guard_for

    class PackedGuard:
        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            result = self.inner.__enter__()
            from .kernels import install
            install()
            from ..bce_projection import train as original_train
            original_train.build_objective = verified_builder(original_train.build_objective, out, args.arm)
            pointer = out/'finetune_seed0'/args.arm/'latest.pt'
            atomic_json(out/f'runtime/speed/ACTIVATION_{args.arm}_{time.time_ns()}.json', dict(
                speed_source=speed_source(), CPU_PASS_sha256=sha(out/'runtime/speed/CPU_SPEED_PASS.json'),
                resume=args.resume, arm=args.arm, pointer=read_json(pointer) if pointer.exists() else None,
                scientific_identity_unchanged=True, component_autograd_unchanged=True,
                Adam_unchanged=True, no_AMP=True, no_TF32=True))
            print('BCE_PROJECTION_PACKED_RUNTIME', args.arm, 'resume', args.resume,
                  'same model/gradients/Adam/sampling/budget', flush=True)
            return result

        def __exit__(self, kind, error, traceback):
            return self.inner.__exit__(kind, error, traceback)

    def guard_for(*positional, **keywords):
        return PackedGuard(original(*positional, **keywords))

    guarded.guard_for = guard_for
    try:
        from ..bce_projection.train import main as original_main
        original_main()
    finally:
        guarded.guard_for = original


if __name__ == '__main__':
    main()

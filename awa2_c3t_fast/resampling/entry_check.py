"""Fresh guarded CPU check on four TRAIN feature rows; zero optimizer updates."""
import argparse
import copy
from pathlib import Path

from ..common import atomic_json, configure_paths, require
from .protocol import ARMS, DEFAULT_RUN, STAGEA, experiment_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--stagea-run', type=Path, default=STAGEA)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    from ..common import PACKAGE
    require(out.is_relative_to(PACKAGE/'runs'), 'CPU entry check must stay in isolated AwA2 runs')
    configure_paths(out)
    from ..lineage import completed_stagea
    from ..guard import guard_for
    selected = completed_stagea(args.stagea_run)
    with guard_for(out, 'resampling_cpu_entry', stagea_run=args.stagea_run) as guard:
        from .prepare import validate_ready
        validate_ready(out, selected['sha256'])
        from ..runtime import cpu_gate, ft_initialization, load_inputs
        cpu_gate()
        ft_initialization(args, out)
        from ..cache import cache_identity, check_cache, load_stagea
        from ..models import Student, ft_loss
        from ..data import CacheRows
        from ..improvements_e3.train import objective as original_e3
        from .train import objective
        from awa2_c3t_generalization.stagea_runtime import tensor_digest
        import numpy as np
        import torch
        torch.set_num_threads(2)
        require(not torch.cuda.is_initialized(), 'CPU entry check must never initialize CUDA')
        p, _, c = load_inputs(guard)
        cache, _ = check_cache(out, cache_identity(out, p))
        teacher, stagea_sha = load_stagea(p, c, 'cpu', args.stagea_run)
        teacher.eval().requires_grad_(False)
        indices = [int(np.flatnonzero(c['legal'])[0]), *np.flatnonzero(~c['legal'])[:3].tolist()]
        dataset = CacheRows(cache, c, 0)
        raw = torch.utils.data.default_collate([dataset[(1, i)] for i in indices])
        attributes = {k: torch.from_numpy(c[k]) for k in ('states', 'reliable')}
        initial_sha, audits = None, {}
        for arm in ARMS:
            torch.manual_seed(0)
            student = Student(copy.deepcopy(teacher))
            current = tensor_digest(student.state_dict())
            if initial_sha is None:
                initial_sha = current
            require(initial_sha == current, 'paired CPU initializations differ')
            loss, _, bundle = objective(student, teacher, raw, torch.device('cpu'),
                attributes, arm, dict(start_updates=99, calls=0))
            if arm == 'S-C':
                reference, _, _ = ft_loss(student, teacher, raw, 'cpu', attributes, 'C')
            else:
                reference, _, _ = original_e3(student, teacher, raw, 'cpu', attributes,
                                             dict(start_updates=99, calls=0))
            torch.testing.assert_close(loss, reference, rtol=0, atol=0)
            params = tuple(p for p in student.parameters() if p.requires_grad)
            new_grads = torch.autograd.grad(loss, params, allow_unused=True)
            old_grads = torch.autograd.grad(reference, params, allow_unused=True)
            for new, old in zip(new_grads, old_grads):
                require((new is None) == (old is None), 'old/new gradient connectivity differs')
                if new is not None:
                    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-8)
            audits[arm] = dict(loss=float(loss.detach()), old_new_loss_exact=True,
                old_new_parameter_gradients_match=True, audit=bundle['component_gradient_audit'])
            del student, loss, reference, new_grads, old_grads, bundle
        require(not torch.cuda.is_initialized(), 'CPU entry check initialized CUDA')
        guard.clean()
        atomic_json(out/'ENTRY_CPU_CHECK.json', dict(status='PASS_GUARDED_RESAMPLING_CPU_ENTRY',
            experiment_source=experiment_source(), StageA100_sha256=stagea_sha,
            initial_model_sha256=initial_sha, TRAIN_rows=4, audits=audits,
            GPU_used=False, optimizer_updates=0, VAL_opened=False, TEST_opened=False,
            guard_denied_requests=len(guard.events)))
        print('PASS_GUARDED_RESAMPLING_CPU_ENTRY', 'optimizer_updates=0', flush=True)


if __name__ == '__main__':
    main()

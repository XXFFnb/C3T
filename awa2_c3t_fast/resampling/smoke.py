"""Small synthetic CPU loss, gradient, exposure and resume checks; no real training."""
import copy
import csv
from pathlib import Path
import time

from ..common import atomic_json, require
from .protocol import AUDIT_DIR, experiment_source, resampled_schedule


def loss_checks():
    import torch
    from ..improvements_e3.smoke import SyntheticStudent, SyntheticTeacher
    from ..improvements_e3.train import objective as old_e3
    from ..models import ft_loss
    from .train import objective
    from .. import models as fast_models
    torch.manual_seed(731)
    batch, classes, concepts = 5, 5, 85
    y = torch.arange(batch)
    legal = torch.tensor([True, False, True, False, False])
    states = torch.randint(0, 2, (classes, concepts))
    targets = states[y].float()
    targets[~legal] = float('nan')
    attr = dict(states=states, reliable=torch.ones_like(states, dtype=torch.bool))
    student = SyntheticStudent(batch, classes, concepts, 32)
    teacher = SyntheticTeacher()
    raw = (torch.zeros(batch, 2, 512), torch.zeros(batch, 2, 768), y, targets, legal)
    teacher_logits = torch.randn(2*batch, classes)
    original = fast_models.from_features
    results = {}
    fast_models.from_features = lambda core, feature: dict(logits=teacher_logits)
    try:
        for arm in ('S-C', 'S-E3'):
            loss, terms, bundle = objective(student, teacher, raw, torch.device('cpu'), attr,
                                            arm, dict(start_updates=99, calls=0))
            if arm == 'S-C':
                reference, _, _ = ft_loss(student, teacher, raw, 'cpu', attr, 'C')
            else:
                reference, _, _ = old_e3(student, teacher, raw, 'cpu', attr,
                                         dict(start_updates=99, calls=0))
            torch.testing.assert_close(loss, reference, rtol=0, atol=0)
            params = tuple(student.parameters())
            a = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            b = torch.autograd.grad(reference, params, retain_graph=True, allow_unused=True)
            for left, right in zip(a, b):
                if left is None or right is None:
                    assert left is right
                else:
                    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-8)
            assert bundle['potential_valid_triples'] > 0
            assert bundle['count'] == (bundle['potential_valid_triples'] if arm == 'S-E3' else 0)
            audit = bundle['component_gradient_audit']
            assert audit['C3T_head_and_probability_direct_gradients_zero']
            assert audit['weighted_component_norms']['weighted_C3T'] == 0 if arm == 'S-C' else \
                audit['weighted_component_norms']['weighted_C3T'] > 0
            assert -1.000001 <= audit['potential_C3T_0025_vs_BCE_cosine'] <= 1.000001
            results[arm] = dict(loss=float(loss.detach()), audit=audit)
    finally:
        fast_models.from_features = original
    return results


def resume_fixture(out):
    import numpy as np
    import torch
    from .. import checkpoint
    from ..engine import run
    from .train import TRACE_FIELDS, open_trace

    class TinyData(torch.utils.data.Dataset):
        def __len__(self):
            return 130

        def __getitem__(self, key):
            epoch, index = key
            return (torch.tensor([index/130., epoch/2., 1.]), index % 4,
                    0., False, index < 4, index)

    labels, legal = np.arange(130) % 4, np.arange(130) < 4
    _, schedule, _ = resampled_schedule(labels, legal, 0, epochs=2)
    assert np.unique(schedule).size <= 130 and np.bincount(schedule.ravel()).max() > 2
    settings = dict(num_workers=0, persistent_workers=True, pin_memory=False,
                    prefetch_factor=2, diagnostic_every=2, checkpoint_every=1)
    identity = dict(stage='finetune', arm='SYNTHETIC_RESAMPLING_FIXTURE', seed=0, settings=settings)
    torch.manual_seed(713)
    initial = torch.nn.Linear(3, 4).state_dict()

    def execute(directory, resume=False):
        directory.mkdir(exist_ok=True)
        model = torch.nn.Linear(3, 4)
        model.load_state_dict(initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        def loss(raw):
            value = torch.nn.functional.cross_entropy(model(raw[0]), raw[1])
            return value, torch.stack([value.detach()]), None

        receipt = run(model, optimizer, None, TinyData(), schedule, directory,
            identity, loss, epochs=2, drop_last=False, device=torch.device('cpu'), resume=resume)
        return model.state_dict(), receipt

    full, receipt = execute(out/'full')
    original_save = checkpoint.save

    class FixtureCut(RuntimeError):
        pass

    def cut(path, *args, **kwargs):
        original_save(path, *args, **kwargs)
        if path.name == 'latest.pt' and args[-1]['updates'] == 2:
            raise FixtureCut('synthetic interruption AFTER durable checkpoint')

    checkpoint.save = cut
    try:
        try:
            execute(out/'resume')
        except FixtureCut:
            pass
        else:
            raise AssertionError('synthetic checkpoint interruption did not fire')
    finally:
        checkpoint.save = original_save
    resumed, resumed_receipt = execute(out/'resume', resume=True)
    for key in full:
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
    exposure = np.load(out/'resume/exposure.npy', allow_pickle=False)
    np.testing.assert_array_equal(exposure, np.bincount(schedule.ravel(), minlength=130))
    assert receipt['optimizer_updates'] == resumed_receipt['optimizer_updates'] == 6
    assert receipt['exposures'] == resumed_receipt['exposures'] == 260
    trace_dir = out/'trace_recovery'
    trace_dir.mkdir()
    stream, writer = open_trace(trace_dir, 0)
    with stream:
        for update in range(1, 5):
            writer.writerow(dict.fromkeys(TRACE_FIELDS, 0) | dict(update=update))
    stream, writer = open_trace(trace_dir, 2)
    with stream:
        writer.writerow(dict.fromkeys(TRACE_FIELDS, 0) | dict(update=3))
    with (trace_dir/'supervision_trace.csv').open(newline='') as stream:
        assert [int(r['update']) for r in csv.DictReader(stream)] == [1, 2, 3]
    assert len(list(trace_dir.glob('supervision_trace_uncommitted_*.csv'))) == 1
    return dict(exact_resume=True, fixture_updates=6, fixture_exposures=260,
                repeated_image_exposures_counted_correctly=True, trace_recovery=True)


def main():
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized(), 'CPU smoke must not initialize CUDA'
    for path in Path(__file__).parent.glob('*.py'):
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    output = AUDIT_DIR/'checks'/f'cpu_{time.time_ns()}'
    output.mkdir(parents=True)
    losses = loss_checks()
    fixtures = resume_fixture(output)
    require(not torch.cuda.is_initialized(), 'CUDA was unexpectedly initialized')
    atomic_json(AUDIT_DIR/'CPU_SMOKE_PASS.json', dict(status='PASS_RESAMPLING_CPU_SMOKE',
        experiment_source=experiment_source(), losses=losses, fixture=fixtures,
        fixture_path=str(output), GPU_used=False, formal_training_run=False,
        VAL_opened=False, TEST_opened=False))
    print('PASS_RESAMPLING_CPU_SMOKE', fixtures, flush=True)


if __name__ == '__main__':
    main()

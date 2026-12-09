"""Synthetic CPU pixels, dropout/RNG, SGD momentum and sampler resume checks."""
import os
import time
from .stagea import CPU_REPORT, HERE, code_identity, choose
from ..common import atomic_json, configure_paths, protected_identity, source_identity, require


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'hide CUDA for synthetic CPU preflight')
    out = HERE/'checks'
    out.mkdir(parents=True, exist_ok=True)
    configure_paths(out)
    from ..guard import guard_for
    with guard_for(out, 'turbo_cpu') as guard:
        import copy
        import torch
        from .. import checkpoint
        from ..preflight import fixture, assert_tree_equal
        from ..data import StageAImages, CommittedSampler, loader_for, schedule_for
        from ..guard import worker_spec
        torch.set_num_threads(1)
        case = out/('fixture_'+str(time.time_ns()))
        case.mkdir()
        rows, c, knn = fixture(case, count=16)
        data = StageAImages(rows, c, knn)
        data.guard_spec = worker_spec(guard)
        schedule = schedule_for(len(rows), 2, 17)
        options = dict(persistent_workers=True, pin_memory=False, prefetch_factor=2)
        def execute(workers, cut=None, saved=None):
            torch.manual_seed(41)
            model = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.Dropout(.2), torch.nn.Linear(7, 2))
            optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
            sampler = CommittedSampler(schedule, 4, True)
            generator = torch.Generator().manual_seed(1)
            history = []
            if saved:
                model.load_state_dict(saved[0]); optimizer.load_state_dict(saved[1]); scheduler.load_state_dict(saved[2])
                checkpoint.restore_rng(saved[3]); generator.set_state(saved[4]); sampler.load_state_dict(saved[5])
                history = copy.deepcopy(saved[6])
            loader = loader_for(data, sampler, dict(options, num_workers=workers), generator)
            first = saved is not None
            while sampler.epoch <= 2:
                if not (first and sampler.batch):
                    generator.manual_seed(sampler.epoch)
                iterator = checkpoint.resumed_iterator(loader, generator) if first else iter(loader)
                first = False
                while sampler.batch < sampler.steps:
                    raw = next(iterator)
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(raw[0].mean((2, 3))).square().mean()
                    loss.backward(); optimizer.step(); sampler.commit()
                    import hashlib
                    history.append((float(loss.detach()), raw[6].tolist(), raw[7].tolist(),
                                    hashlib.sha256(raw[0].numpy().tobytes()).hexdigest()))
                    if sampler.batch == sampler.steps:
                        scheduler.step(float(loss.detach())); sampler.next_epoch()
                        break
                    if len(history) == cut:
                        result = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(),
                            checkpoint.rng_state(), generator.get_state(), sampler.state_dict(), history))
                        # Drain before destroying the disposable loader; preserve RNG states in result.
                        for unused in iterator:
                            pass
                        del iterator, loader
                        return result
            result = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(),
                checkpoint.rng_state(), generator.get_state(), sampler.state_dict(), history))
            del iterator, loader
            return result
        full = execute(4)
        partial = execute(4, cut=2)
        assert_tree_equal(full, execute(8, saved=partial))
        for workers in (12, 16):
            assert_tree_equal(full, execute(workers))
        selected, _ = choose({'8': {'measured_batch_seconds': [.2, .2]},
                              '12': {'measured_batch_seconds': [.16, .16]},
                              '16': {'measured_batch_seconds': [.159, .159]}})
        require(selected == 12, 'near ties must prefer fewer workers')
        require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
        atomic_json(CPU_REPORT, dict(status='PASS_TURBO_LOADER_CPU', source=code_identity(), core_source=source_identity(),
            protected=protected_identity(), exact_CPU_pixels_and_view_seeds_workers=[4, 8, 12, 16],
            exact_CPU_dropout_model_SGD_momentum_scheduler_RNG_sampler_and_losses=True,
            mid_epoch_full_state_resume_4_to8=True, real_images_read=0, CUDA_initialized=False,
            optimizer_updates_on_real_data=0, GPU_native_required=True))
    print('TURBO_CPU_PASS workers4/8/12/16 exact pixels/state; native GPU comparison required', flush=True)


if __name__ == '__main__':
    main()

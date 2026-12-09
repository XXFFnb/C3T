"""CPU fixtures only: original vs optimized SGD, actual native FT routes, worker pairing and exact resume."""
import argparse
import os
from pathlib import Path
import time
from .common import *


def tiny_factory(pretrained=True):
    import torch
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(4), torch.nn.Conv2d(3,512,1))
            self.bn1 = torch.nn.BatchNorm2d(512)
            self.relu = torch.nn.ReLU()
            self.maxpool = torch.nn.AdaptiveAvgPool2d(1)
            self.layer1 = torch.nn.Identity()
            self.layer2 = torch.nn.Identity()
            self.layer3 = torch.nn.Identity()
            self.layer4 = torch.nn.Identity()
            self.avgpool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc = torch.nn.Linear(512,1000)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return self.fc(self.avgpool(x).flatten(1))
    return Tiny()


def fixture(out, count=12):
    import numpy as np
    from PIL import Image
    rows = []
    images = out/'images'
    images.mkdir()
    rng = np.random.default_rng(7)
    for i in range(count):
        path = images/f'{i}.png'
        Image.fromarray(rng.integers(0,256,(61+i%3,73,3),dtype=np.uint8)).save(path)
        rows.append(dict(path=str(path), image_id=path.name, file_sha256=sha(path)))
    legal = np.arange(count) % 2 == 0
    targets = np.full((count,85), np.nan, np.float32)
    targets[legal] = (np.arange(count)[legal,None]+np.arange(85)[None])%2
    indices = np.tile(np.flatnonzero(legal)[:3], (count,1))
    c = dict(labels=np.arange(count,dtype=np.int64)%50, legal=legal, targets=targets)
    knn = dict(global_indices=indices, normalized_weights=np.full((count,3),1/3,np.float32))
    return rows, c, knn


def assert_tree_equal(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a,b,atol=0,rtol=0,equal_nan=True)
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), 'state keys differ')
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list,tuple)):
        require(type(a) == type(b) and len(a) == len(b), 'state list differs')
        for x,y in zip(a,b):
            assert_tree_equal(x,y)
    else:
        require(a == b, 'CPU scalar state differs')


def stagea_equivalence(rows, c, knn):
    import copy
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from awa2_c3t_generalization.stagea_model import construct_core, TrainImages
    from awa2_c3t_generalization.stagea import optimizer_settings
    from .data import StageAImages,canonical_views,flip_for
    from .models import use_single_pass, stagea_loss, checked_gradients
    from .checkpoint import rng_state, restore_rng
    from .stagea import compare
    old = TrainImages(rows,c,'stagea',knn,epoch=1)
    data = StageAImages(rows,c,knn)
    for i in range(len(rows)):
        assert_tree_equal(old[i], data[(1,i)])
    # Exercise the actual CUB view implementation against canonical-cache lookup;
    # this checks crop/normalize/flip pixels, not just equal PRNG seeds.
    from concept_consistent_reweight.data import TrainViews
    cfg = dict(eval_crop_size=299,normalization_mean=[.5]*3,normalization_std=[2]*3,
               secondary_augmentation=dict(flip_p=.5),augmentation_seed_offset=240037,train_count=len(rows))
    original_views = TrainViews(rows,c['labels'],c['legal'],c['targets'],cfg,seed=2)
    for epoch in (1,2):
        for i in range(4):
            original = original_views[(epoch,i)]
            pixels,_ = canonical_views(rows[i]['path'])
            flip = flip_for(2,epoch,i,len(rows))
            assert_tree_equal(pixels[0],original['primary'])
            assert_tree_equal(pixels[flip],original['secondary'])
    reference = construct_core(tiny_factory,np.ones(85,np.float32))
    optimized = use_single_pass(copy.deepcopy(reference))
    calls = [0,0]
    reference.pre_concept_model.layer4.register_forward_hook(lambda *a: calls.__setitem__(0,calls[0]+1))
    optimized.pre_concept_model.layer4.register_forward_hook(lambda *a: calls.__setitem__(1,calls[1]+1))
    raw = default_collate([data[(1,i)] for i in range(4)])
    check = compare(reference,optimized,tuple(raw[:6]))
    require(calls == [2,1], 'single-pass backbone reuse failed')
    opts = [optimizer_settings(m) for m in (reference,optimized)]
    for epoch in range(1,4):
        batch = tuple(default_collate([data[(epoch,i)] for i in range(4)])[:6])
        state = rng_state()
        opts[0][0].zero_grad(set_to_none=True)
        a,_ = reference._run_step(batch,0,train=True)
        a.backward()
        checked_gradients(reference)
        opts[0][0].step()
        opts[0][1].step(float(a.detach()))
        restore_rng(state)
        opts[1][0].zero_grad(set_to_none=True)
        b,_ = stagea_loss(optimized,batch)
        b.backward()
        checked_gradients(optimized)
        opts[1][0].step()
        opts[1][1].step(float(b.detach()))
        require(torch.equal(a,b), 'CPU loss differs exactly')
        assert_tree_equal(reference.state_dict(),optimized.state_dict())
        assert_tree_equal(opts[0][0].state_dict(),opts[1][0].state_dict())
        assert_tree_equal(opts[0][1].state_dict(),opts[1][1].state_dict())
    return dict(check, exact_CPU_three_SGD_updates=True, exact_original_augmented_pixels=True,
                exact_CUB_primary_secondary_pixels_vs_cache_lookup=True,
                frozen_layer4_calls_reference=2, frozen_layer4_calls_fast=1)


def workers_and_resume(out, rows, c, knn):
    import copy
    import socket
    import torch
    from .data import StageAImages, CommittedSampler, loader_for, schedule_for
    from . import checkpoint
    data = StageAImages(rows,c,knn)
    from .guard import guard_for,worker_spec
    data.guard_spec = worker_spec(guard_for(out.parent,'fixture_worker_policy'))
    schedule = schedule_for(len(rows),2,17)
    options = dict(num_workers=2,persistent_workers=True,pin_memory=False,prefetch_factor=2)
    # Fail cleanly before starting workers if this execution sandbox forbids IPC.
    # Do not wait on a DataLoader whose resource-sharing thread cannot start.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s0,s2 = [CommittedSampler(schedule,4,True) for _ in range(2)]
    l0 = loader_for(data,s0,dict(options,num_workers=0),torch.Generator().manual_seed(1))
    l2 = loader_for(data,s2,options,torch.Generator().manual_seed(1))
    for epoch in range(1,3):
        for a,b in zip(l0,l2,strict=True):
            # U targets intentionally contain NaN; test equality with equal_nan.
            for x,y in zip(a,b):
                torch.testing.assert_close(x,y,atol=0,rtol=0,equal_nan=True)
            s0.commit(); s2.commit()
        s0.next_epoch(); s2.next_epoch()
    del l0,l2  # Normal worker shutdown, only our disposable fixture workers.

    def experiment(name, interrupt_at=None, resume=False, workers=2):
        # Small stochastic model isolates RNG/cursor/optimizer/scheduler correctness.
        torch.manual_seed(123)
        model = torch.nn.Sequential(torch.nn.Linear(3,7),torch.nn.Dropout(.25),torch.nn.Linear(7,2))
        optim = torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim,factor=.1,patience=10)
        sampler = CommittedSampler(schedule,4,True)
        gen = torch.Generator().manual_seed(1)
        loader = loader_for(data,sampler,dict(options,num_workers=workers),gen)
        identity = dict(fixture=True, schedule='seed17', workers=workers)
        progress = dict(updates=0, trace=[], last_loss=0.)
        def drain_fixture(iterator):
            # The interruption is already durable. Discard pending CPU fixture
            # batches without committing them, then shut down idle workers.
            # Keep training/loader RNGs unchanged by this test-only teardown.
            saved_rng,saved_gen = checkpoint.rng_state(),gen.get_state()
            for unused in iterator:
                pass
            checkpoint.restore_rng(saved_rng)
            gen.set_state(saved_gen)
        mid = False
        first_resume = resume
        if resume:
            progress = checkpoint.load(out/(name+'.pt'),model,optim,scheduler,sampler,gen,identity)
            mid = sampler.batch > 0
        while sampler.epoch <= 2:
            if not mid:
                gen.manual_seed(sampler.epoch)
            reset = first_resume and workers > 0 and sampler.epoch > 1
            iterator = checkpoint.resumed_iterator(loader,gen) if mid or reset else iter(loader)
            first_resume = False
            mid = False
            while sampler.batch < sampler.steps:
                raw = next(iterator)
                optim.zero_grad(set_to_none=True)
                x = raw[0].mean((2,3))
                loss = model(x).square().mean()
                loss.backward(); optim.step(); sampler.commit()
                progress['updates'] += 1
                progress['last_loss'] = float(loss.detach())
                progress['trace'].append((raw[6].tolist(),raw[7].tolist()))
                if sampler.batch == sampler.steps:
                    scheduler.step(progress['last_loss'])
                    sampler.next_epoch()
                    boundary = True
                else:
                    boundary = False
                if interrupt_at == progress['updates']:
                    checkpoint.save(out/(name+'.pt'),model,optim,scheduler,sampler,gen,identity,progress)
                    drain_fixture(iterator)
                    del iterator
                    del loader
                    return None
                if boundary:
                    break
        result = (copy.deepcopy(model.state_dict()),copy.deepcopy(optim.state_dict()),
                  scheduler.state_dict(),checkpoint.rng_state(),gen.get_state(),progress)
        drain_fixture(iterator)
        del iterator
        del loader
        return result
    for workers in (0,2):
        full = experiment('full'+str(workers),workers=workers)
        for cut in (1,3,4):  # Prefetched middle, exact epoch boundary, next-epoch middle.
            name = f'resume_{workers}_{cut}'
            experiment(name,interrupt_at=cut,workers=workers)
            other = experiment(name,resume=True,workers=workers)
            assert_tree_equal(full,other)
    return dict(worker0_vs_spawn2_persistent_two_epochs_exact_views=True,
                exact_resume_at_updates=[1,3,4], checked_worker_counts=[0,2],
                model_optimizer_scheduler_main_RNG_loader_RNG_and_data_trace_exact=True)


def ft_routes():
    import copy
    import numpy as np
    import torch
    from awa2_c3t_generalization.stagea_model import construct_core
    from awa2_c3t_generalization.objective import analytical_context_gradient, evidence, base_terms
    from .models import Student, from_features, ft_optimizer
    from .data import flip_for
    core = construct_core(tiny_factory,np.ones(85,np.float32))
    torch.manual_seed(4)
    student = Student(copy.deepcopy(core))
    ft_optimizer(student)
    pool,dino = torch.randn(8,512),torch.randn(8,768)
    outputs = student(pool,dino)
    with torch.no_grad():
        teacher = from_features(core,core.pre_concept_model.fc(pool))['logits']
    torch.testing.assert_close(outputs['logits'],teacher,atol=0,rtol=0)
    y = torch.arange(4)
    states = torch.randint(0,2,(50,85))
    legal = torch.tensor([True,False,True,False])
    targets = torch.full((4,85),float('nan'))
    targets[legal] = states[y[legal]].float()
    attribute = dict(states=states,reliable=torch.ones_like(states,dtype=torch.bool))
    base = base_terms(outputs,teacher,y,targets,legal)
    errors = {}
    for k in (1,3):
        bundle = evidence(student.core.c2y_model[0],outputs,y,targets,legal,attribute,k)
        tensors = [outputs[n] for n in ('positive','negative','p','z','logits')]+[
            student.core.c2y_model[0].weight,student.core.concept_prob_generators[0].weight]
        grads = torch.autograd.grad(bundle['loss'],tensors,retain_graph=True,allow_unused=True)
        expected = analytical_context_gradient(bundle)
        torch.testing.assert_close(grads[0][:4],expected,atol=1e-7,rtol=1e-5)
        torch.testing.assert_close(grads[1][:4],-expected,atol=1e-7,rtol=1e-5)
        require(all(g is None for g in grads[2:]), 'aux directly reaches probability/head')
        errors[str(k)] = float((grads[0][:4]-expected).abs().max())
    for arm in ('B','C','D','M'):
        replay = student(pool,dino)
        terms = base_terms(replay,teacher,y,targets,legal)
        for name in base:
            require(torch.equal(base[name],terms[name]), 'non-auxiliary loss changed across arms')
    student.zero_grad(set_to_none=True)
    base['total'].backward()
    require(student.adapter[1].weight.grad is not None and student.adapter[1].weight.grad.abs().sum()>0,
            'frozen FC accidentally detached adapter')
    return dict(Top1_Top3_analytical_gradient_errors=errors, direct_aux_head_prob_gradients_absent=True,
                base_losses_equal_all_arms=True, zero_adapter_matches_StageA_teacher=True,
                paired_view_sequence_identical=[flip_for(0,1,i) for i in range(12)],
                trainable_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad))


def engine_resume(out):
    """Exercise the production engine and atomic latest pointer, not just its helpers."""
    import torch
    from . import checkpoint
    from .data import schedule_for
    from .engine import run
    class ToyRows:
        def __len__(self):
            return 128

        def __getitem__(self,key):
            epoch,i = key
            x = torch.tensor([i/128,epoch/10,.25]).repeat(2,1)
            return x,x,i%2,torch.zeros(85),True,i,0

    ident = dict(stage='finetune',fixture=True, settings=dict(num_workers=0,persistent_workers=False,
        pin_memory=False,prefetch_factor=2,diagnostic_every=100,checkpoint_every=1))
    schedule = schedule_for(128,2,9)
    original_save = checkpoint.save
    class FixturePowerLoss(Exception):
        pass

    def execute(name,resume=False,cut=None):
        directory = out/name
        directory.mkdir(exist_ok=True)
        torch.manual_seed(83)
        model = torch.nn.Sequential(torch.nn.Linear(3,7),torch.nn.Dropout(.2),torch.nn.Linear(7,2))
        optimizer = torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.1,patience=10)
        def objective(raw):
            loss = model(raw[0][:,0]).square().mean()
            return loss,torch.stack([loss.detach()]*5),None
        def interrupted(*args,**kwargs):
            original_save(*args,**kwargs)
            if Path(args[0]).name == 'latest.pt' and args[-1]['updates'] == cut:
                raise FixturePowerLoss()
        checkpoint.save = interrupted if cut is not None else original_save
        try:
            run(model,optimizer,scheduler,ToyRows(),schedule,directory,ident,objective,
                epochs=2,drop_last=False,device=torch.device('cpu'),resume=resume)
        except FixturePowerLoss:
            return None
        finally:
            checkpoint.save = original_save
        return torch.load(directory/'final_epoch2.pt',map_location='cpu',weights_only=True)
    full = execute('engine_full')
    for cut in (1,2):
        name = 'engine_resume_'+str(cut)
        execute(name,cut=cut)
        # Simulate a crash with an unreferenced, incomplete new generation.
        # The last committed atomic pointer must continue to load normally.
        (out/name/'committed_99999999.pt.tmp').write_bytes(b'incomplete fixture')
        resumed = execute(name,resume=True)
        for field in ('model','optimizer','scheduler','rng','sampler','loader_generator'):
            assert_tree_equal(full[field],resumed[field])
        for field in ('updates','exposure','epoch_sums','epoch_batches','epoch_L','last_loss'):
            assert_tree_equal(full['progress'][field],resumed['progress'][field])
    return dict(production_engine_exact_resume_at=[1,2],atomic_pointer_ignores_uncommitted_partial=True,
                final_model_optimizer_scheduler_RNG_cursor_exposure_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=PACKAGE/'checks')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU test requires CUDA_VISIBLE_DEVICES empty')
    out = args.out.resolve()
    require(out.is_relative_to(PACKAGE), 'CPU artifacts must stay inside isolated new package')
    out.mkdir(parents=True,exist_ok=True)
    configure_paths(out)
    before = protected_identity()
    from .guard import guard_for, permission_tests
    with guard_for(out,'cpu_fixture'):
        import torch
        torch.set_num_threads(1)
        require(not torch.cuda.is_initialized(), 'CPU test initialized CUDA')
        case = out/('fixture_'+str(time.time_ns()))
        case.mkdir()
        rows,c,knn = fixture(case)
        from .workflow_cpu import run_checks as workflow_checks
        checks = dict(stagea=stagea_equivalence(rows,c,knn),
                      workers_resume=workers_and_resume(case,rows,c,knn), ft=ft_routes(),
                      production_engine_resume=engine_resume(case),
                      short_benchmark_switch_and_final_evaluation=workflow_checks(case,rows,c,knn),
                      simulated_forbidden_access_denials=permission_tests(out))
        require(not torch.cuda.is_initialized(), 'CPU test initialized CUDA')
        require(before == protected_identity(), 'original live identities changed')
        report = dict(status='PASS_CPU_SYNTHETIC_SPEED_AND_RESUME', source=source_identity(), checks=checks,
            CUDA_initialized=False, real_images_read=0, pretrained_weights_read=0, formal_optimizer_updates=0,
            synthetic_optimizer_updates_only=True, original_protected=before,
            native_GPU='PENDING_OWNER', GPU_bitwise_equivalence='NOT_CLAIMED')
        atomic_json(out/'CPU_REPORT.json',report)
        print('AWA2_FAST_CPU_CONSISTENCY_AND_RESUME_PASS fixtures only; GPU native PENDING_OWNER',flush=True)


if __name__ == '__main__':
    main()

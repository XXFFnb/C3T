"""Owner short TRAIN benchmark before original completion. Never an optimizer update or training gate."""
import time
from pathlib import Path
from .common import *
from .runtime import arguments,settings,cpu_gate,load_inputs


def environment_match(out):
    old,new = read_json(LIVE/'environment.json'),read_json(out/'environment.json')
    fields = ('python','torch','torchvision','pillow','cuda','cudnn','deterministic','FP32','TF32','AMP')
    require(all(new[k] == old[k] for k in fields), 'benchmark software/FP32 environment differs from original')
    return dict(software_FP32_match=True,same_GPU_model=(old['GPU']==new['GPU']),
                old_GPU=old['GPU'],benchmark_GPU=new['GPU'])


def run_e2e(model, loader, sampler, device, *, warmup, batches, max_seconds, diagnostic_every):
    """Testable shared core. DataLoader wait/augment/H2D/backward/checks are timed."""
    import torch
    from .data import to_device
    from .models import stagea_loss,checked_gradients
    from awa2_c3t_generalization.stagea_runtime import array_digest
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    model.train()
    sync()
    session_start = time.perf_counter()
    iterator = iter(loader)
    measured,warmed,loads,trace = [],[],[],[]
    for i in range(warmup+batches):
        if time.perf_counter()-session_start >= max_seconds:
            break
        sync()
        start = time.perf_counter()
        raw = next(iterator)
        loaded = time.perf_counter()
        batch = to_device(raw,device)
        model.zero_grad(set_to_none=True)
        loss,_ = stagea_loss(model,batch)
        require(torch.isfinite(loss), 'nonfinite benchmark objective')
        loss.backward()
        record = (i+1) % diagnostic_every == 0
        checked_gradients(model,record)
        if record:
            array_digest(raw[0].numpy())
        sync()
        elapsed = time.perf_counter()-start
        sampler.commit()  # Consumed benchmark batch, NOT an optimizer update.
        trace.extend(raw[6].tolist())
        if i < warmup:
            warmed.append(elapsed)
        else:
            measured.append(elapsed)
            loads.append(loaded-start)
    model.zero_grad(set_to_none=True)
    sync()
    return dict(measured_batch_seconds=measured,warmup_batch_seconds=warmed,loader_wait_seconds=loads,
                consumed_TRAIN_indices=trace,loop_seconds=time.perf_counter()-session_start,
                completed_measured_batches=len(measured),optimizer_updates=0,
                timed_components=['real_loader_wait_decode_random_augmentation','H2D','zero_grad',
                                  'forward_original_FP32_loss','backward','required_finite_gradient_checks',
                                  'scheduled_diagnostics','GPU_completion_wait'],
                optimizer_step_timed=False,checkpoint_timed_separately=True)


def checkpoint_proxy(model,directory,schedule,options):
    """Serialize a full-size SGD momentum proxy without executing any optimizer step."""
    import torch
    from .checkpoint import save
    from .data import CommittedSampler
    from awa2_c3t_generalization.stagea import optimizer_settings
    optimizer,scheduler = optimizer_settings(model)
    # A zero-update native SGD has empty state. Allocate dummy momentum solely
    # to measure realistic checkpoint bytes; never use this object for training.
    for group in optimizer.param_groups:
        for parameter in group['params']:
            optimizer.state[parameter]['momentum_buffer'] = torch.zeros_like(parameter)
    sampler = CommittedSampler(schedule)
    generator = torch.Generator().manual_seed(1)
    progress = dict(updates=0,exposure=torch.zeros(schedule.shape[1],dtype=torch.int32),
                    benchmark_only=True,dummy_momentum_not_training_state=True)
    start = time.perf_counter()
    # Exercise the actual generation+hash+atomic-pointer path, not just torch.save.
    # This is outside every formal stagea/finetune directory and carries an
    # incompatible benchmark-only identity, so formal resume cannot consume it.
    proxy_dir = directory/'checkpoint_proxy_NOT_TRAINING'
    proxy_dir.mkdir(exist_ok=False)
    target = proxy_dir/'latest.pt'
    save(target,model,optimizer,scheduler,sampler,generator,
         dict(benchmark_only=True,not_a_training_or_native_gate=True,settings=options),progress)
    elapsed = time.perf_counter()-start
    payload = proxy_dir/read_json(target)['file']
    return dict(seconds=elapsed,bytes=payload.stat().st_size,momentum='full_size_zero_proxy',
                optimizer_updates=0,usable_for_resume=False)


def main():
    parser = arguments(__doc__,('e2e',))
    parser.set_defaults(num_workers=2)
    parser.add_argument('--sharing',choices=('concurrent','exclusive'),default='concurrent')
    parser.add_argument('--owner-confirm-exclusive',action='store_true',help='Owner declares target GPU has no other computation')
    parser.add_argument('--batches',type=int,default=20)
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--max-seconds',type=float,default=120)
    args = parser.parse_args()
    require(20 <= args.batches <= 40 and 1 <= args.warmup <= 5 and 20 <= args.max_seconds <= 180,
            'short benchmark must be20..40 measured batches,1..5 warmups,20..180 seconds loop limit')
    require(0 <= args.num_workers <= 4, 'short benchmark permits at most4 CPU workers')
    require(args.sharing != 'exclusive' or args.owner_confirm_exclusive,
            'exclusive timing requires explicit owner declaration; never infer it from concurrent timings')
    require(args.stagea_run is None and not args.resume, 'benchmark cannot load/resume trained models')
    protected = protected_identity()
    out = output_dir(args.run_dir)
    require(not (out/'INPUTS_READY.json').exists() and not (out/'stagea').exists()
            and not (out/'BENCHMARK_ONLY.json').exists() and not (out/'BENCHMARK_FAILED.json').exists(),
            'use a NEW dedicated benchmark directory')
    configure_paths(out)
    from .guard import guard_for,worker_spec
    from .monitor import read_progress
    try:
        with guard_for(out,'short_benchmark_only') as guard:
            cpu_gate()
            original_before = read_progress()
            wall_start = time.perf_counter()
            p,rows,c = load_inputs(guard)
            import numpy as np
            import torch
            from .data import StageAImages,CommittedSampler,loader_for,schedule_for,options_from,to_device
            from awa2_c3t_generalization.stagea import load_knn
            from awa2_c3t_generalization.stagea_model import fresh_model
            from awa2_c3t_generalization.stagea_runtime import tensor_digest
            from .models import use_single_pass
            from .stagea import compare
            # Explicit exception is ONLY for this bounded benchmark; formal
            # owner_device()/data/native gates remain required elsewhere.
            from awa2_c3t_generalization.stagea_runtime import owner_device as native_device
            device = native_device(args.device,out)
            env = environment_match(out)
            free,total = torch.cuda.mem_get_info(device)
            require(free >= 8*1024**3, 'less than8GiB free; do not risk original job or change batch64')
            cap = min(6*1024**3,free-2*1024**3)
            torch.cuda.set_per_process_memory_fraction(cap/total,device)
            arrays,_ = load_knn(LIVE,c)
            schedule = schedule_for(len(rows),1,0)[:,:(args.warmup+args.batches)*64]
            probe_ids = np.r_[np.flatnonzero(c['legal'])[:32],np.flatnonzero(~c['legal'])[:32]]
            selected = sorted(set(schedule.flatten().tolist()) | set(probe_ids.tolist()))
            guard.images = {Path(rows[i]['path']) for i in selected}
            hashes = []
            for i in selected:
                row = rows[i]
                require(sha(row['path']) == row['file_sha256'], 'benchmark TRAIN image hash changed: '+row['image_id'])
                hashes.append(dict(index=i,image_id=row['image_id'],sha256=row['file_sha256']))
            atomic_json(out/'SELECTED_TRAIN_HASHES.json',hashes)
            data = StageAImages(rows,c,arrays)
            data.guard_spec = worker_spec(guard)
            import copy
            from torch.utils.data import default_collate
            reference,initial = fresh_model(p,c['stagea_concept_weights'],device)
            require(initial == read_json(LIVE/'STAGEA_NATIVE_PASS.json')['initial_state_sha256'], 'benchmark init differs from seed0')
            fast = use_single_pass(copy.deepcopy(reference))
            batch = to_device(default_collate([data[(1,int(i))] for i in probe_ids]),device)
            numerical = compare(reference,fast,batch)
            del reference,batch
            sampler = CommittedSampler(schedule)
            loader = loader_for(data,sampler,options_from(args),torch.Generator().manual_seed(1))
            results = run_e2e(fast,loader,sampler,device,warmup=args.warmup,batches=args.batches,
                              max_seconds=args.max_seconds,diagnostic_every=args.diagnostic_every)
            del loader
            require(tensor_digest(fast.state_dict()) == initial, 'benchmark changed model or frozen BN state')
            proxy = checkpoint_proxy(fast,out,schedule,settings(args))
            values = np.asarray(results['measured_batch_seconds'])
            require(len(values) >= 1, 'no measured batches; preserve failed benchmark')
            upper = max(float(np.percentile(values,95)),float(values.mean()+2*values.std(ddof=1)/len(values)**.5)
                        if len(values)>1 else float(values[0]))
            report = dict(status='COMPLETE_BENCHMARK_ONLY_ZERO_UPDATES',benchmark_only=True,
                sharing=args.sharing,owner_declared_exclusive=args.owner_confirm_exclusive,
                GPU_exclusivity_independently_verified=False,source=source_identity(),protected=protected,
                settings=settings(args),environment=read_json(out/'environment.json'),environment_match=env,
                original_before=original_before,original_after=read_progress(),numerical_check=numerical,
                selected_TRAIN_hashes_sha256=sha(out/'SELECTED_TRAIN_HASHES.json'),
                raw_data_and_split_receipt=protected['data_PASS_sha256'],
                mean_seconds=float(values.mean()),p95_seconds=float(np.percentile(values,95)),
                conservative_seconds=upper,checkpoint_proxy=proxy,
                setup_and_numerical_and_checkpoint_and_loop_seconds=time.perf_counter()-wall_start,
                allocator_cap_bytes=int(cap),free_bytes_before_model=int(free),
                optimizer_updates=0,formal_training_authorized=False,VAL_opened=False,TEST_opened=False,
                concurrent_is_not_exclusive_speed=True,loop=results)
            require(protected_identity() == protected, 'original pinned inputs changed')
            atomic_json(out/'BENCHMARK_ONLY.json',report)
            print('AWA2_SHORT_E2E_ZERO_UPDATE_BENCHMARK',out/'BENCHMARK_ONLY.json',
                  'mean',report['mean_seconds'],'p95',report['p95_seconds'],'sharing',args.sharing,flush=True)
    except BaseException as error:
        atomic_json(out/'BENCHMARK_FAILED.json',dict(error=repr(error),optimizer_updates=0,
            training_authorized=False,VAL_opened=False,TEST_opened=False))
        raise


if __name__ == '__main__':
    main()

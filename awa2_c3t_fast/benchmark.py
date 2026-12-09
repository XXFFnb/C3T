"""Owner disposable StageA throughput test AFTER old job completes; zero optimizer updates."""
import time
from .common import *
from .runtime import arguments,load_inputs,cpu_gate,identity,failure


def main():
    parser = arguments(__doc__,('loader','gpu'))
    parser.add_argument('--batches',type=int,default=20)
    args = parser.parse_args()
    require(2 <= args.batches <= 50, 'bounded disposable benchmark:2..50 batches')
    owner_gate()
    out = output_dir(args.run_dir)
    configure_paths(out)
    from .guard import guard_for,worker_spec
    with guard_for(out,'benchmark_'+args.stage) as guard:
        import torch
        import numpy as np
        cpu_gate()
        p,rows,c = load_inputs(guard)
        from awa2_c3t_generalization.stagea import load_knn
        from .data import StageAImages,CommittedSampler,loader_for,schedule_for,to_device,options_from
        arrays,_ = load_knn(LIVE,c)
        dataset = StageAImages(rows,c,arrays)
        dataset.guard_spec = worker_spec(guard)
        sampler = CommittedSampler(schedule_for(len(rows),1,0))
        gen = torch.Generator().manual_seed(1)
        loader = loader_for(dataset,sampler,options_from(args),gen)
        times = []
        iterator = iter(loader)
        for i in range(args.batches):
            start = time.perf_counter()
            raw = next(iterator)
            times.append(time.perf_counter()-start)
            sampler.commit()
        result = dict(optimizer_updates=0, loader_settings=options_from(args),
            loader_seconds_mean_warm=sum(times[1:])/len(times[1:]),loader_first_batch_seconds=times[0])
        del iterator,loader
        if args.stage == 'gpu':
            device = owner_device(args.device,out)
            import copy
            from awa2_c3t_generalization.stagea_model import fresh_model,gradients
            from awa2_c3t_generalization.stagea_runtime import array_digest
            from .models import use_single_pass,stagea_loss,checked_gradients
            from .stagea import compare
            from .checkpoint import rng_state,restore_rng
            old,_ = fresh_model(p,c['stagea_concept_weights'],device)
            fast = use_single_pass(copy.deepcopy(old))
            batch = to_device(raw,device)
            result['numerical_check'] = compare(old,fast,batch)
            start_state = rng_state()
            for name,model in (('original',old),('fast',fast)):
                restore_rng(start_state)
                durations = []
                components = []
                for step in range(args.batches+2):
                    model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    a,b,c_event,d = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    a.record()
                    if name == 'original':
                        loss,_ = model._run_step(batch,0,train=True)
                    else:
                        loss,_ = stagea_loss(model,batch)
                    b.record()
                    loss.backward()
                    c_event.record()
                    if name == 'original':
                        gradients(model)
                        array_digest(raw[0].numpy())
                    else:
                        checked_gradients(model,False)
                    d.record()
                    torch.cuda.synchronize(device)
                    if step >= 2:
                        durations.append(time.perf_counter()-start)
                        components.append([a.elapsed_time(b),b.elapsed_time(c_event),c_event.elapsed_time(d)])
                result[name] = dict(seconds_per_batch=sum(durations)/len(durations),
                    cuda_event_ms_mean=np.mean(components,axis=0).tolist(),
                    component_order=['forward_loss','backward','gradient_checks_and_diagnostics'])
            result['measured_same_batch_speed_ratio'] = result['original']['seconds_per_batch']/result['fast']['seconds_per_batch']
            result['not_end_to_end_training_forecast'] = True
        atomic_json(out/('BENCHMARK_'+args.stage+'_'+str(time.time_ns())+'.json'),result)
        print(__import__('json').dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()

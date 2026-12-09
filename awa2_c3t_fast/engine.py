"""Unchanged optimizer steps; sparse diagnostics and full-state resume."""
import csv
import json
import time
import numpy as np
import torch
from . import checkpoint
from .common import atomic_json, require, sha
from .data import CommittedSampler, loader_for
from .models import checked_gradients


def run(model, optimizer, scheduler, dataset, schedule, directory, identity, loss_fn,
        *, epochs, drop_last, device, resume=False, diagnostic_extra=None):
    options = identity['settings']
    sampler = CommittedSampler(schedule, 64, drop_last)
    gen = torch.Generator().manual_seed(1)
    loader = loader_for(dataset, sampler, options, gen)
    progress = dict(updates=0, exposure=torch.zeros(len(dataset), dtype=torch.int32),
                    epoch_sums=None, epoch_batches=0, epoch_L=0, last_loss=None,
                    elapsed_seconds=0., epoch_rows=[], valid_triples=0, valid_unique=0, legal_slots=0)
    latest = directory/'latest.pt'
    resuming_mid_epoch = False
    first_resumed_iterator = resume
    if resume:
        progress = checkpoint.load(latest, model, optimizer, scheduler, sampler, gen, identity)
        for key in ('epoch_sums','last_loss'):
            if isinstance(progress[key], torch.Tensor):
                progress[key] = progress[key].to(device)
        resuming_mid_epoch = sampler.batch > 0
    else:
        require(not latest.exists(), 'existing run requires explicit --resume')
    # All schedule entries are persisted once, independent of sparse diagnostics.
    schedule_path = directory/'schedule.npy'
    if schedule_path.exists():
        require(np.array_equal(np.load(schedule_path, allow_pickle=False), schedule), 'schedule changed')
    else:
        np.save(schedule_path, schedule, allow_pickle=False)
    frozen = {n: p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    frozen_buffers = {n: b.detach().clone() for n,b in model.named_buffers()}
    start = time.perf_counter()
    previous_elapsed = progress['elapsed_seconds']
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    # Reopening sparse logs after a crash is explicit. Position columns disambiguate
    # any records beyond the last durable checkpoint; checkpoint remains authoritative.
    mode = 'a' if resume else 'x'
    with (directory/'diagnostics.csv').open(mode, newline='', encoding='utf-8') as stream:
        fields = ['epoch','batch','updates','loss_terms','gradient_norms','extra']
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not resume:
            writer.writeheader()
        while sampler.epoch <= epochs:
            epoch = sampler.epoch
            model.train()
            if not resuming_mid_epoch:
                gen.manual_seed(epoch)
            persistent_reset = (first_resumed_iterator and options['num_workers'] > 0
                                and options['persistent_workers'] and epoch > 1)
            iterator = (checkpoint.resumed_iterator(loader, gen)
                        if resuming_mid_epoch or persistent_reset else iter(loader))
            first_resumed_iterator = False
            resuming_mid_epoch = False
            epoch_start = time.perf_counter()
            while sampler.batch < sampler.steps:
                raw = next(iterator)
                expected = schedule[epoch-1, sampler.batch*64:(sampler.batch+1)*64]
                ids = raw[6] if identity['stage'] == 'stagea' else raw[5]
                require(np.array_equal(ids.numpy(), expected), 'consumed data order changed')
                optimizer.zero_grad(set_to_none=True)
                loss, terms, bundle = loss_fn(raw)
                require(torch.isfinite(loss), 'nonfinite objective; STOP without clipping')
                recording = ((progress['updates']+1) % options['diagnostic_every'] == 0 or sampler.batch+1 == sampler.steps)
                aux_norm = None
                if recording and bundle is not None:
                    params = [p for p in model.parameters() if p.requires_grad]
                    extra_grad = torch.autograd.grad(.1*bundle['loss'],params,allow_unused=True,retain_graph=True)
                    squared = [g.detach().double().square().sum() for g in extra_grad if g is not None]
                    aux_norm = float(torch.stack(squared).sum().sqrt()) if squared else 0.
                loss.backward()
                norms = checked_gradients(model, recording)
                optimizer.step()
                sampler.commit()
                progress['updates'] += 1
                progress['exposure'][ids] += 1
                progress['epoch_batches'] += 1
                lmask = raw[3] if identity['stage'] == 'stagea' else raw[4]
                progress['epoch_L'] += int(lmask.sum())  # CPU mask: no CUDA synchronization.
                progress['epoch_sums'] = terms.clone() if progress['epoch_sums'] is None else progress['epoch_sums'] + terms
                progress['last_loss'] = loss.detach().clone()
                if bundle is not None:
                    progress['valid_triples'] += bundle['count']
                    progress['valid_unique'] += bundle['unique_slots']
                    progress['legal_slots'] += bundle['legal_L_concept_slots']
                if recording:
                    extra = diagnostic_extra(raw, bundle) if diagnostic_extra else {}
                    if aux_norm is not None:
                        extra['weighted_auxiliary_gradient_norm'] = aux_norm
                    writer.writerow(dict(epoch=epoch, batch=sampler.batch, updates=progress['updates'],
                        loss_terms=json.dumps(terms.cpu().tolist()), gradient_norms=json.dumps(norms), extra=json.dumps(extra)))
                    stream.flush()
                    print('AWA2_FAST', identity['stage'], identity.get('arm',''), identity.get('seed',0),
                          'epoch', epoch, '/', epochs, 'step', sampler.batch, '/', sampler.steps,
                          'updates', progress['updates'], 'loss', round(float(loss.detach()),6), 'VAL/TEST unopened', flush=True)
                # Last batch is finalized first, so a checkpoint never repeats scheduler.step.
                if sampler.batch < sampler.steps and progress['updates'] % options['checkpoint_every'] == 0:
                    progress['elapsed_seconds'] = previous_elapsed + time.perf_counter()-start
                    checkpoint.save(latest, model, optimizer, scheduler, sampler, gen, identity, progress)
            require(progress['epoch_batches'] == sampler.steps, 'epoch budget changed')
            flags = [torch.isfinite(p).all() for p in model.parameters()]
            require(torch.stack(flags).all(), 'nonfinite model parameters')
            for name, param in model.named_parameters():
                if name in frozen:
                    require(torch.equal(param.detach(), frozen[name]), 'frozen parameter changed: '+name)
            for name, buffer in model.named_buffers():
                require(torch.equal(buffer, frozen_buffers[name]), 'frozen BN/buffer changed: '+name)
            last = float(progress['last_loss'])
            if scheduler is not None:
                scheduler.step(last)  # Identical original last TRAIN loss, not epoch mean.
            row = dict(epoch=epoch, updates=progress['updates'],
                terms=(progress['epoch_sums']/sampler.steps).cpu().tolist(), L_images=progress['epoch_L'],
                last_TRAIN_loss=last, lr=[g['lr'] for g in optimizer.param_groups],
                current_segment_seconds=time.perf_counter()-epoch_start)
            progress['epoch_rows'].append(row)
            progress['epoch_sums'], progress['epoch_batches'], progress['epoch_L'] = None, 0, 0
            sampler.next_epoch()
            progress['elapsed_seconds'] = previous_elapsed + time.perf_counter()-start
            checkpoint.save(latest, model, optimizer, scheduler, sampler, gen, identity, progress)
            atomic_json(directory/'epoch_curves.json', progress['epoch_rows'])
        require(progress['updates'] == epochs*sampler.steps, 'final update budget changed')
        exposures = epochs * (sampler.steps*64 if drop_last else len(dataset))
        require(int(progress['exposure'].sum()) == exposures, 'exposure budget changed')
        state_audit = {}
        if identity['stage']=='stagea':
            from awa2_c3t_generalization.stagea_runtime import tensor_digest
            final_state = tensor_digest(model.state_dict())
            require(final_state!=identity['initial_state_sha256'],'StageA updates did not change model state')
            state_audit = dict(initial_state_sha256=identity['initial_state_sha256'],final_state_sha256=final_state)
        final = directory/f'final_epoch{epochs}.pt'
        checkpoint.save(final, model, optimizer, scheduler, sampler, gen, identity, progress)
        np.save(directory/'exposure.npy', progress['exposure'].numpy(), allow_pickle=False)
        receipt = dict(status='COMPLETE_FIXED_FINAL_EPOCH', identity=identity, epoch=epochs,
            optimizer_updates=progress['updates'], exposures=exposures, checkpoint_sha256=sha(final),
            seconds=previous_elapsed+time.perf_counter()-start, VALIDATION_opened=False, TEST_opened=False,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            total_parameters=sum(p.numel() for p in model.parameters()),**state_audit,
            class_attribute_proxy_only=True, valid_triples=progress['valid_triples'],
            unique_supervised_slots=progress['valid_unique'], legal_L_slots=progress['legal_slots'],
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None,
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)) if device.type=='cuda' else None)
        atomic_json(directory/'TRAINING_COMPLETE.json', receipt)
        return receipt

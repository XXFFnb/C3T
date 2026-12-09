"""Atomic full-state checkpoints with committed data cursor and strict identity."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from .common import atomic_json, read_json, require, sha


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=(n[0], n[1].tolist(), n[2], n[3], n[4]),
                torch=torch.random.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.random.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        require(torch.cuda.is_initialized(), 'CUDA resume requires initialized identical devices')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def save(path, model, optimizer, scheduler, sampler, loader_gen, identity, progress):
    path = Path(path)
    latest = path if path.name == 'latest.pt' else None
    if latest is not None:
        # Immutable generation first, then one atomic pointer. A crash between
        # payload and sidecar writes leaves the previous pointer usable.
        path = path.with_name(f'committed_{progress["updates"]:08d}.pt')
    payload = dict(format='AWA2_FAST_FULL_STATE_V1', identity=identity,
        model=model.state_dict(), optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        rng=rng_state(), sampler=sampler.state_dict(), loader_generator=loader_gen.get_state(),
        progress=progress, precision='FP32', AMP=False)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    atomic_json(path.with_suffix('.json'), dict(format=payload['format'], sha256=sha(path),
        sampler=payload['sampler'], optimizer_updates=progress['updates'], identity=identity))
    # Directory fsync makes the rename durable on a normal local filesystem.
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if latest is not None:
        atomic_json(latest,dict(file=path.name,sha256=sha(path),format='ATOMIC_CHECKPOINT_POINTER_V1'))
        fd = os.open(path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        # Retain two durable generations; never grow to dozens of GB of periodic
        # snapshots. A stale unreferenced partial generation is harmless.
        generations = sorted(path.parent.glob('committed_*.pt'))
        for old in generations[:-2]:
            if old != path:
                old.unlink()
                old.with_suffix('.json').unlink(missing_ok=True)


def load(path, model, optimizer, scheduler, sampler, loader_gen, identity):
    path = Path(path)
    if path.name == 'latest.pt':
        pointer = read_json(path)
        require(pointer['format'] == 'ATOMIC_CHECKPOINT_POINTER_V1'
                and Path(pointer['file']).name == pointer['file'], 'invalid atomic checkpoint pointer')
        path = path.parent/pointer['file']
        require(sha(path) == pointer['sha256'], 'checkpoint pointer target changed')
    require(sha(path) == read_json(path.with_suffix('.json'))['sha256'], 'checkpoint identity/corruption')
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(state['format'] == 'AWA2_FAST_FULL_STATE_V1' and state['identity'] == identity,
            'resume source/data/config/environment differs')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    require((scheduler is None) == (state['scheduler'] is None), 'scheduler identity changed')
    if scheduler is not None:
        scheduler.load_state_dict(state['scheduler'])
    sampler.load_state_dict(state['sampler'])
    loader_gen.set_state(state['loader_generator'])
    restore_rng(state['rng'])
    return state['progress']


def resumed_iterator(loader, loader_gen):
    # Creating a replacement iterator consumes a loader base seed. Restore it;
    # views never depend on the worker base seed, only (epoch,index).
    main, private = rng_state(), loader_gen.get_state()
    iterator = iter(loader)
    loader_gen.set_state(private)
    restore_rng(main)
    return iterator

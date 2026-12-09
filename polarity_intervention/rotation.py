"""Spherical rotation on all eligible slots. No task targets, rivals or image attributes are inputs."""
from dataclasses import dataclass
import numpy as np

from .common import RANDOM_SEEDS, SETTINGS, require

TANGENT_EPS = 1e-12


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x, length):
    return np.divide(x, length[...,None], out=np.zeros_like(x), where=length[...,None] > 0)


def semantic_head(weight, states, reliable):
    w = np.asarray(weight, dtype=np.float64)
    require(w.shape[:2] == states.shape == reliable.shape and np.isfinite(w).all() and
            np.isin(states[reliable], (0,1)).all(), 'invalid head or proxy')
    pos, neg = reliable & (states == 1), reliable & (states == 0)
    pc, nc = pos.sum(0), neg.sum(0)
    plus = np.einsum('ck,ckj->kj', pos, w)/np.maximum(pc,1)[:,None]
    minus = np.einsum('ck,ckj->kj', neg, w)/np.maximum(nc,1)[:,None]
    diff = plus-minus
    length = norm(diff)
    valid = (pc > 0) & (nc > 0) & (length > 0)
    g = unit(diff, length)
    g[~valid] = 0.
    require(np.isfinite(g).all() and np.allclose(norm(g[valid]),1.,atol=1e-12,rtol=0), 'semantic unit direction')
    support = [dict(concept=k, positive_classes=int(pc[k]), negative_classes=int(nc[k]),
                    unreliable_classes=int((~reliable[:,k]).sum()), mean_difference_norm=float(length[k])
                    if pc[k] and nc[k] else None, valid=bool(valid[k]),
                    missing_positive=bool(pc[k] == 0), missing_negative=bool(nc[k] == 0),
                    zero_difference=bool(pc[k] and nc[k] and length[k] == 0)) for k in range(len(pc))]
    return g, valid, support


def checked(mask, name):
    if mask.any():
        raise ArithmeticError(f'{name}, count={mask.sum()}, local coordinates={np.argwhere(mask).tolist()}')


@dataclass
class Geometry:
    center: np.ndarray
    half: np.ndarray
    radius: np.ndarray
    x: np.ndarray
    tangent: np.ndarray
    theta: np.ndarray
    active: np.ndarray
    reasons: dict


def decompose(positive, negative, g, supported):
    checked(~(np.isfinite(positive).all(-1) & np.isfinite(negative).all(-1)), 'nonfinite context')
    plus, minus = positive.astype('d'), negative.astype('d')
    center, half = (plus+minus)*.5, (plus-minus)*.5
    radius = norm(half)
    x = unit(half, radius)
    dot = (x*g).sum(-1)
    projection = g-dot[...,None]*x
    projection -= (projection*x).sum(-1,keepdims=True)*x
    length = norm(projection)
    defined = supported[None,:] & (radius > 0)
    active = defined & (length > TANGENT_EPS)
    tangent = unit(projection, length)
    theta = np.where(active, np.arctan2(length, dot), 0.)
    reasons = dict(unsupported_g=np.broadcast_to(~supported, radius.shape), zero_half=radius == 0,
                   parallel=defined & ~active & (dot >= 0), antipodal=defined & ~active & (dot < 0))
    return Geometry(center, half, radius, x, tangent, theta, active, reasons)


def random_tangent(geo, seed, first_row):
    # The row ordinal is the sealed Phase 1 order. Each image has an independent, repeatable stream.
    noise = np.stack([np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, first_row+i])))
                      .standard_normal(geo.x.shape[1:]) for i in range(len(geo.x))])
    projected = noise - (noise*geo.x).sum(-1,keepdims=True)*geo.x
    length = norm(projected)
    checked(geo.active & (length <= TANGENT_EPS), f'degenerate random tangent seed {seed}')
    return unit(projected, length)


def rotate(geo, tangent, fraction, positive, negative):
    alpha = fraction*geo.theta
    half = geo.radius[...,None]*(np.cos(alpha)[...,None]*geo.x + np.sin(alpha)[...,None]*tangent)
    moved = geo.active & (alpha != 0)
    # The identity map must retain even a tiny endpoint next to a much larger one.
    plus = positive.astype(np.float32, copy=True)
    minus = negative.astype(np.float32, copy=True)
    np.add(geo.center, half, out=plus, where=moved[...,None])
    np.subtract(geo.center, half, out=minus, where=moved[...,None])
    noop = ~moved
    checked(noop & ((plus != positive).any(-1) | (minus != negative).any(-1)), 'no-op reconstruction mismatch')
    p, n = plus.astype('d'), minus.astype('d')
    realized = (p-n)*.5
    radius = norm(realized)
    scale = np.maximum(1., norm(geo.center)+geo.radius)
    center_err = norm((p+n)*.5-geo.center)/scale
    radius_err = np.abs(radius-geo.radius)/scale
    new_x = unit(realized, radius)
    cosine = (new_x*geo.x).sum(-1)
    observed = np.arctan2(norm(new_x-cosine[...,None]*geo.x), cosine)
    angle_err = np.where(geo.active, np.abs(observed-alpha), 0.)
    target = np.cos(alpha)[...,None]*geo.x + np.sin(alpha)[...,None]*tangent
    arc_err = np.where(geo.active, norm(new_x-target), 0.)
    checked(~np.isfinite(center_err+radius_err+angle_err), 'nonfinite reconstruction')
    checked(geo.active & (radius == 0), 'collapsed half')
    checked(center_err > 2e-7, 'center drift')
    checked(radius_err > 2e-7, 'half norm drift')
    checked(angle_err > 2e-5, 'realized angle mismatch (radians)')
    checked(arc_err > 2e-5, 'oriented arc mismatch')
    return plus, minus, dict(center_scaled=float(center_err.max()), norm_scaled=float(radius_err.max()),
                             angle_rad=float(angle_err.max()), arc_unit_error=float(arc_err.max()))


def variants(positive, negative, g, valid, first_row):
    geo = decompose(positive, negative, g, valid)
    tangents = {s:random_tangent(geo,s,first_row) for s in RANDOM_SEEDS}
    for arm, fraction, seed in SETTINGS:
        if arm == 'A':
            yield positive, negative, {}, geo
            continue
        tangent = tangents[seed] if arm == 'C' else (geo.tangent if arm == 'B' else -geo.tangent)
        try:
            plus, minus, errors = rotate(geo, tangent, fraction, positive, negative)
        except ArithmeticError as exc:
            raise ArithmeticError(f'{arm}, fraction={fraction}, random_seed={seed}: {exc}') from exc
        yield plus, minus, errors, geo

"""Certified FP64 projection and image-specific evaluation on a fixed rival set."""
from functools import lru_cache
from itertools import combinations

import numpy as np

METRICS = ('mean_cos', 'negative_fraction', 'min_cos', 'worst_signed', 'rho', 'gap')
RESIDUALS = ('simplex_residual', 'kkt', 'rho_dual_gap')
CACHE_SIZE = 4096
UPPER = {n:np.triu_indices(n, 1) for n in range(2, 11)}


def solve_hull(units):
    u = np.asarray(units, dtype=np.float64)
    if u.ndim != 2 or len(u) not in UPPER or not np.isfinite(u).all():
        raise ArithmeticError('invalid rival matrix')
    gram = u @ u.T
    if not np.allclose(gram.diagonal(), 1., atol=1e-12, rtol=0):
        raise ArithmeticError('non-unit rival')
    n = len(u)
    pair = gram[UPPER[n]]
    for size in range(n, 0, -1):
        for face in combinations(range(n), size):
            index = list(face)
            system = np.ones((size + 1, size + 1))
            system[:-1, :-1] = gram[np.ix_(index, index)]
            system[-1, -1] = 0
            rhs = np.zeros(size + 1)
            rhs[-1] = 1
            alpha = np.linalg.lstsq(system, rhs, rcond=None)[0][:-1]
            if not np.isfinite(alpha).all() or alpha.min() < -1e-12:
                continue
            alpha = np.maximum(alpha, 0.)
            if abs(alpha.sum() - 1) > 1e-10:
                continue
            alpha /= alpha.sum()
            point = alpha @ u[index]
            rho = np.linalg.norm(point)
            products = u @ point
            kkt = max(0., rho**2 - products.min(), np.max(np.abs(products[index] - rho**2)))
            simplex = max(abs(alpha.sum() - 1), -alpha.min(), 0.)
            if simplex > 1e-12 or kkt > 1e-11:
                continue
            # Feasible primal point and dual direction (or zero) bound the norm itself.
            lower = max(0., (u @ (point/rho)).min()) if rho > 0 else 0.
            if rho - lower > 1e-10 and size > 1:
                # Cancellation near the origin can rotate point/rho. Recover a feasible dual
                # direction orthogonal to the candidate face, without changing alpha or rho.
                edges = (u[index[1:]] - u[index[0]]).T
                direction = point/rho
                normal = direction - edges @ np.linalg.lstsq(edges, direction, rcond=None)[0]
                norm = np.linalg.norm(normal)
                if norm > 0:
                    lower = max(lower, (u @ (normal/norm)).min())
            error = abs(rho - lower)
            if error <= 1e-10:
                if rho > 1 + 1e-12:
                    raise ArithmeticError('invalid hull norm')
                stats = dict(mean_cos=pair.mean(), negative_fraction=(pair < 0).mean(), min_cos=pair.min(),
                             rho=rho, simplex_residual=simplex, kkt=kkt, rho_dual_gap=error)
                return u, gram, pair.tolist(), stats
    raise ArithmeticError('no certified simplex solution')


def endpoint_cache(weight, proxy):
    """One private LRU per frozen (seed, arm, W, proxy); keys use sorted distinct class IDs."""
    @lru_cache(maxsize=CACHE_SIZE)
    def lookup(label, concept, rivals):
        ix = list(rivals)
        v = weight[label, concept].astype(np.float64) - weight[ix, concept].astype(np.float64)
        t = proxy[label, concept] - proxy[ix, concept]
        norms = np.linalg.norm(v, axis=1)
        if (norms == 0).any() or not np.isin(t, (-1, 1)).all():
            raise ArithmeticError('invalid shared rival')
        return solve_hull(v * (t / norms)[:, None])
    return lookup


def image_geometry(hull, direction, rank_order=None):
    """rank_order maps B rank to canonical hull rows. Never cache this image-dependent result."""
    u, gram, pair, stats = hull
    if rank_order is not None:
        i, j = UPPER[len(u)]
        order = np.asarray(rank_order)
        pair = gram[order[i], order[j]].tolist()
    actual, gap = None, None
    if direction is not None:
        direction = np.asarray(direction, dtype=np.float64)
        if (direction.shape != (u.shape[1],) or not np.isfinite(direction).all()
                or abs(np.linalg.norm(direction) - 1.) > 1e-12):
            raise ArithmeticError('invalid context direction')
        actual = (u @ direction).min()
        gap = stats['rho'] - actual
        if gap < -1e-10:
            raise ArithmeticError('context exceeds geometric bound')
    return dict(stats, pair_cos=pair, worst_signed=actual, gap=gap)


def geometry(u, direction):
    return image_geometry(solve_hull(u), direction)


def check():
    e, f, g = np.eye(3)
    for rows, d, expected in [
        ([e, e], e, (1, 0, 1, 1, 1, 0)),
        ([e, -e], e, (-1, 1, -1, -1, 0, 1)),
        ([e, f], (e + f)/np.sqrt(2), (0, 0, 0, 2**-.5, 2**-.5, 0)),
        ([e, f, g], e, (0, 0, 0, 0, 3**-.5, 3**-.5)),
    ]:
        for order in (rows, rows[::-1]):
            result = geometry(order, d)
            np.testing.assert_allclose([result[k] for k in METRICS], expected, atol=1e-12, rtol=0)
    near = e + 1e-9*f
    near /= np.linalg.norm(near)
    if geometry([e, near, -e], g)['rho'] > 1e-9:
        raise ArithmeticError('near-degenerate hull')


if __name__ == '__main__':
    check()
    print('Synthetic geometry checks passed')

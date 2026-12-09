"""Position descriptions on the common complete-case support of all three endpoints."""
import numpy as np

from .math import METRICS

VARIABLES = ('rho', 'worst_signed', 'gap')
LEVELS = (5, 25, 50, 75, 95)
THRESHOLDS = (('worst_signed_le_0', 'worst_signed', 0.),
              ('rho_le_0p1', 'rho', .1), ('rho_le_0p2', 'rho', .2))
QUANTILES = tuple(f'{m}_p{q:02d}' for m in VARIABLES for q in LEVELS)
RATES = tuple(name for name, _, _ in THRESHOLDS)
HITS = tuple(name+'_count' for name in RATES)
DESCRIPTORS = (*QUANTILES, *RATES)
INDEX = [METRICS.index(m) for m in VARIABLES]


def position_statistics(values):
    """Input axes: positions, endpoints, (rho, worst_signed, gap). Counts and ratios are distinct."""
    n, arms, width = values.shape
    if width != len(VARIABLES) or not np.isfinite(values).all():
        raise ValueError('invalid position distribution')
    if not n:
        return [dict.fromkeys(DESCRIPTORS) | dict.fromkeys(HITS, 0) for _ in range(arms)]
    quantiles = np.quantile(values, np.asarray(LEVELS)/100., axis=0, method='linear')
    records = [dict(zip(QUANTILES, quantiles[:, a, :].T.ravel())) for a in range(arms)]
    for name, field, cutoff in THRESHOLDS:
        hits = (values[:, :, VARIABLES.index(field)] <= cutoff).sum(axis=0)
        for row, count in zip(records, hits):
            row[name+'_count'] = int(count)
            row[name] = int(count)/n
    return records

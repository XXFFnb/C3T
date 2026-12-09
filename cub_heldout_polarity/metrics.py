"""Paired triples, explicit zero norm policy, no model-dependent masks."""
def rivals(logits, y, k):
    import numpy as np
    scores = logits.copy()
    scores[np.arange(len(y)), y] = -np.inf
    # Stable descending order: lowest class index wins exact ties.
    return np.argsort(-scores, axis=1, kind='stable')[:, :k]


def coordinate(states, reliable, y, r):
    import numpy as np
    sy, sr = states[y, None], states[r]
    t = sy-sr
    mask = reliable[y, None]&reliable[r]&np.isin(t, [-1, 1])
    return t.astype(np.float64), mask


def measure(weight, delta, y, r, t, mask):
    import numpy as np
    v = weight[y, None].astype(np.float64)-weight[r].astype(np.float64)
    d = delta.astype(np.float64)[:, None]
    q = (v*d).sum(-1)
    dn = np.linalg.norm(d, axis=-1)
    vn = np.linalg.norm(v, axis=-1)
    zero_d, zero_v = np.broadcast_to(dn==0, mask.shape), vn==0
    defined = ~(zero_d|zero_v)
    aligned = np.zeros_like(q)
    np.divide(t*q, vn*dn, out=aligned, where=defined)
    return dict(signed_q=t*q, alignment=aligned, delta_norm=np.broadcast_to(dn, mask.shape).copy(),
        v_norm=vn, zero_delta=zero_d.copy(), zero_v=zero_v, defined=defined, mask=mask)


def summary(values, selector=None):
    import numpy as np
    mask = values['mask'].copy()
    if selector is not None:
        mask &= selector
    n = int(mask.sum())
    z = int((mask&~values['defined']).sum())
    d = values['delta_norm'][mask]
    q = values['signed_q'][mask]
    a = values['alignment'][mask]
    result = dict(valid_triples=n, eligible_images=int(mask.reshape(len(mask), -1).any(1).sum()),
        zero_delta_slots=int((mask&values['zero_delta']).sum()), zero_v_slots=int((mask&values['zero_v']).sum()),
        zero_either_slots=z, alignment_defined_slots=n-z,
        R_sign=float((q>0).mean()) if n else None,
        R_align=float(a.mean()) if n else None,
        R_align_defined_only=float(values['alignment'][mask&values['defined']].mean()) if n>z else None,
        polarity_violation_rate=float((q<0).mean()) if n else None,
        polarity_nonagreement_rate=float((q<=0).mean()) if n else None,
        exact_zero_signed_q=int((q==0).sum()))
    for name, x in [('signed_q',q), ('delta_norm',d), ('alignment',a)]:
        result[name+'_mean'] = float(x.mean()) if n else None
        result[name+'_std'] = float(x.std()) if n else None
        for label, p in [('min',0),('p01',.01),('p05',.05),('p25',.25),('p50',.5),('p75',.75),('p95',.95),('p99',.99),('max',1)]:
            result[name+'_'+label] = float(np.quantile(x,p)) if n else None
    return result

"""Batch gradient bookkeeping without changing model, losses, or Adam.

No numerical packages are imported until a guarded owner/CPU process calls a
function. Model forward and component autograd are the original implementation.
"""
from functools import lru_cache

from ..common import require
from ..bce_projection.protocol import MODULES, group_name


def flat(values, reference=None):
    import torch
    if reference is None:
        items = [v.detach().reshape(-1) for v in values if v is not None]
    else:
        items = [(v if v is not None else torch.zeros_like(r)).detach().reshape(-1)
                 for v, r in zip(values, reference)]
    return torch.cat(items) if items else torch.zeros(0, dtype=torch.float64)


def dot(a, b):
    import torch
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return torch.tensor(0., dtype=torch.float64)
    return (flat([x for x, _ in pairs]).double()*flat([y for _, y in pairs]).double()).sum()


def norm(values):
    value = flat(values).double()
    return value.square().sum().sqrt()


def cosine(a, b):
    import torch
    # One host transfer, with consistent missing-gradient handling.
    an, bn, inner = torch.stack([norm(a), norm(b), dot(a, b)]).cpu().tolist()
    return inner/(an*bn) if an and bn else None


@lru_cache(maxsize=4)
def module_indices(names):
    result = {m: tuple(i for i, n in enumerate(names) if group_name(n) == m) for m in MODULES}
    require(all(result.values()), 'missing projection module')
    return result


def transform(names, bce, raw):
    """Same modulewise formula; packed vector math and one stats transfer/module."""
    import torch
    names = tuple(names)
    projected, control, records = list(raw), list(raw), {}
    escaped = [g for n, g in zip(names, raw) if group_name(n) not in MODULES and g is not None]
    if escaped:
        require(not bool(flat(escaped).count_nonzero()), 'C3T escaped context/adapter')
    for module, ids in module_indices(names).items():
        refs = tuple(raw[i] if raw[i] is not None else bce[i] for i in ids)
        active = [j for j, r in enumerate(refs) if r is not None]
        if not active:
            # Actual native modules are nonempty, but zero/disconnected cases
            # are supported for synthetic and future fail-closed checks.
            records[module] = dict(BCE_norm=0., raw_norm=0., projected_norm=0., control_norm=0.,
                raw_BCE_dot=0., projected_BCE_dot=0., raw_BCE_cosine=None,
                projected_BCE_cosine=None, control_BCE_cosine=None, coefficient=0.,
                norm_scale=0., triggered=False, retained_ratio=None, low_retention=False)
            continue
        used = [ids[j] for j in active]
        shapes = [refs[j].shape for j in active]
        sizes = [refs[j].numel() for j in active]
        r = [refs[j] for j in active]
        bv = flat([bce[i] for i in used], r)
        tv = flat([raw[i] for i in used], r)
        bd, td = bv.double(), tv.double()
        b2, t2, inner = bd.square().sum(), td.square().sum(), (bd*td).sum()
        alpha = torch.where((b2 > 0) & (inner < 0),
            inner/torch.where(b2 > 0, b2, b2+1), inner*0).detach()
        pv = (tv-alpha.to(tv.dtype)*bv).detach()
        pd = pv.double()
        p2 = pd.square().sum()
        scale = torch.where(t2 > 0, (p2/torch.where(t2 > 0, t2, t2+1)).sqrt(), t2*0).detach()
        nv = (tv*scale.to(tv.dtype)).detach()
        nd = nv.double()
        # All assertions remain; they operate on the same statistics download.
        stats = torch.stack([b2, t2, inner, p2, (pd*bd).sum(), nd.square().sum(),
            (nd*bd).sum(), alpha, scale]).cpu().tolist()
        import math
        require(all(math.isfinite(x) for x in stats), 'nonfinite projection input/output')
        b2h, t2h, bh, p2h, pb, n2h, nb, ah, sh = stats
        bn, tn, pn, nn = math.sqrt(b2h), math.sqrt(t2h), math.sqrt(p2h), math.sqrt(n2h)
        require(pb >= -2e-6*pn*bn-1e-14, 'projected C3T conflicts with BCE beyond FP tolerance')
        require(abs(pn-nn) <= 3e-6*max(pn, nn)+1e-12, 'P/N module auxiliary norms differ')
        require(pn <= tn*(1+3e-6)+1e-12, 'projection enlarged auxiliary norm')
        for i, shape, p, n in zip(used, shapes, pv.split(sizes), nv.split(sizes)):
            projected[i] = p.view(shape)
            control[i] = None if raw[i] is None else n.view(shape)
        records[module] = dict(BCE_norm=bn, raw_norm=tn, projected_norm=pn, control_norm=nn,
            raw_BCE_dot=bh, projected_BCE_dot=pb,
            raw_BCE_cosine=bh/(tn*bn) if tn and bn else None,
            projected_BCE_cosine=pb/(pn*bn) if pn and bn else None,
            control_BCE_cosine=nb/(nn*bn) if nn and bn else None,
            coefficient=ah, norm_scale=sh, triggered=bool(bh < 0 and b2h > 0),
            retained_ratio=pn/tn if tn else None, low_retention=bool(tn > 0 and pn/tn < .10))
    return tuple(projected), tuple(control), records


_transport = None


def surrogate(params, grads, value):
    """One custom autograd node, exact detached first-order gradient receipt."""
    global _transport
    import torch
    if _transport is None:
        class Transport(torch.autograd.Function):
            @staticmethod
            def forward(ctx, descriptive, supplied, *parameters):
                ctx.supplied = tuple(None if g is None else g.detach() for g in supplied)
                return descriptive.detach().clone()

            @staticmethod
            def backward(ctx, scale):
                ids = [i for i, g in enumerate(ctx.supplied) if g is not None]
                values = torch._foreach_mul([ctx.supplied[i] for i in ids], scale)
                answer = [None]*len(ctx.supplied)
                for i, g in zip(ids, values):
                    answer[i] = g
                return (None, None, *answer)
        _transport = Transport
    require(any(g is not None for g in grads), 'empty injected gradient')
    return _transport.apply(value.detach(), grads, *params)


def checked_gradients(model, record=False):
    """Keep all missing/frozen/nonfinite checks, one packed finite reduction."""
    import torch
    named = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            require(p.grad is None, 'frozen parameter received gradient: '+name)
        else:
            require(p.grad is not None, 'missing gradient: '+name)
            named.append((name, p.grad))
    require(named and bool(torch.isfinite(flat([g for _, g in named])).all()),
        'nonfinite gradient; no clipping or repair')
    if record:
        # Diagnostic reduction is retained exactly at the original sparse rate.
        grouped = {}
        for name, grad in named:
            grouped.setdefault(group_name(name), []).append(grad.detach().double().square().sum())
        lengths = [len(v) for v in grouped.values()]
        values = torch.stack([v for row in grouped.values() for v in row]).cpu().tolist()
        result, offset = {}, 0
        for name, length in zip(grouped, lengths):
            result[name] = sum(values[offset:offset+length])**.5
            offset += length
        return result
    return {}


def receipt_check(self, optimizer, args, kwargs):
    """Exact elementwise Adam receipt, packed into one GPU equality operation."""
    import torch
    require(self.expected is not None, 'optimizer.step without a prepared gradient receipt')
    params, grads = self.expected
    require(all(p.grad is not None and g is not None for p, g in zip(params, grads)),
        'Adam received missing gradients')
    require(torch.equal(flat([p.grad for p in params]), flat(grads)),
        'Adam received overwritten, duplicated or incorrect gradients')
    require(all(p.grad is None for p in self.model.parameters() if not p.requires_grad),
        'frozen parameter received a gradient')
    self.expected = None
    self.checked += 1


ORIGINAL_HELPERS = None


def install():
    """Called only after the original TRAIN guard was installed."""
    global ORIGINAL_HELPERS
    from ..bce_projection import gradients
    from .. import engine
    if ORIGINAL_HELPERS is None:
        ORIGINAL_HELPERS = {name: getattr(gradients, name) for name in
                            ('dot', 'norm', 'cosine', 'transform', 'surrogate')}
    for name in ('dot', 'norm', 'cosine', 'transform', 'surrogate'):
        setattr(gradients, name, globals()[name])
    gradients.ReceiptHook.check = receipt_check
    engine.checked_gradients = checked_gradients

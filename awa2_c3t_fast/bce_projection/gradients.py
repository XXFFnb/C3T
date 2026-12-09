"""First-order gradient transformation and non-mutating Adam counterfactuals."""
from ..common import require
from .protocol import MODULES, group_name


def dot(a, b):
    import torch
    values = [(x.detach().double()*y.detach().double()).sum()
              for x, y in zip(a, b) if x is not None and y is not None]
    return torch.stack(values).sum() if values else torch.tensor(0., dtype=torch.float64)


def norm(a):
    return dot(a, a).sqrt()


def cosine(a, b):
    na, nb = float(norm(a)), float(norm(b))
    return float(dot(a, b))/(na*nb) if na and nb else None


def parameters(model):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    require(named and all(group_name(n) != 'frozen' for n, _ in named), 'unknown trainable parameter')
    return tuple(n for n, _ in named), tuple(p for _, p in named)


def component(value, params, retain_graph=True):
    import torch
    return tuple(None if g is None else g.detach() for g in torch.autograd.grad(
        value, params, retain_graph=retain_graph, create_graph=False, allow_unused=True))


def transform(names, bce, raw):
    """Each module is ONE concatenated vector, never a tensor-by-tensor projection.

    Returns BOTH alternatives at the SAME state, without changing either input.
    Reduction in float64; resulting optimizer gradients preserve parameter dtype.
    """
    import torch
    projected, control, records = list(raw), list(raw), {}
    for name, g in zip(names, raw):
        if group_name(name) not in MODULES:
            require(g is None or not bool(g.count_nonzero()), 'C3T escaped context/adapter')
    for module in MODULES:
        ids = [i for i, n in enumerate(names) if group_name(n) == module]
        require(bool(ids), 'missing protected module: '+module)
        bb, tt = tuple(bce[i] for i in ids), tuple(raw[i] for i in ids)
        b2, t2, inner = dot(bb, bb), dot(tt, tt), dot(bb, tt)
        require(bool(torch.isfinite(torch.stack([b2, t2, inner])).all()), 'nonfinite projection input')
        # Zero denominators are replaced ONLY for numerical evaluation of where;
        # the coefficient is exactly zero whenever ||g_B||=0 or dot>=0.
        alpha = torch.where((b2 > 0) & (inner < 0), inner/torch.where(b2 > 0, b2, b2+1), inner*0).detach()
        for i in ids:
            if raw[i] is None and bce[i] is None:
                projected[i] = None
            else:
                t = raw[i] if raw[i] is not None else torch.zeros_like(bce[i])
                b = bce[i] if bce[i] is not None else torch.zeros_like(t)
                projected[i] = (t-alpha.to(t.dtype)*b).detach()
        pp = tuple(projected[i] for i in ids)
        p2 = dot(pp, pp)
        scale = torch.where(t2 > 0, (p2/torch.where(t2 > 0, t2, t2+1)).sqrt(), t2*0).detach()
        for i in ids:
            control[i] = None if raw[i] is None else (raw[i]*scale.to(raw[i].dtype)).detach()
        nn = tuple(control[i] for i in ids)
        pb, pn, tn, bn, nnorm = float(dot(pp, bb)), float(p2.sqrt()), float(t2.sqrt()), float(b2.sqrt()), float(norm(nn))
        require(pb >= -2e-6*pn*bn-1e-14, 'projected C3T conflicts with BCE beyond FP tolerance')
        require(abs(pn-nnorm) <= 3e-6*max(pn, nnorm)+1e-12, 'P/N module auxiliary norms differ')
        require(pn <= tn*(1+3e-6)+1e-12, 'projection enlarged auxiliary norm')
        records[module] = dict(BCE_norm=bn, raw_norm=tn, projected_norm=pn, control_norm=nnorm,
            raw_BCE_dot=float(inner), projected_BCE_dot=pb,
            raw_BCE_cosine=float(inner)/(tn*bn) if tn and bn else None,
            projected_BCE_cosine=pb/(pn*bn) if pn and bn else None,
            control_BCE_cosine=cosine(nn, bb), coefficient=float(alpha),
            norm_scale=float(scale), triggered=bool(inner < 0 and b2 > 0),
            retained_ratio=pn/tn if tn else None,
            low_retention=bool(tn > 0 and pn/tn < .10))
    return tuple(projected), tuple(control), records


def add(base, auxiliary):
    return tuple((b+a).detach() if a is not None and b is not None else
                 b if a is None else a for b, a in zip(base, auxiliary))


def surrogate(params, grads, value):
    """Forward value is descriptive; backward is exactly the frozen gradient.

    This is NOT a claim that projected vector fields are gradients of a fixed
    scalar objective. No coefficient, autograd gradient, or parameter difference
    is differentiated through a second time.
    """
    import torch
    terms = [((p-p.detach())*g.detach()).sum() for p, g in zip(params, grads) if g is not None]
    require(bool(terms), 'empty injected gradient')
    return value.detach()+torch.stack(terms).sum()


def adam_descent(optimizer, params, grads):
    """Positive descent vector D(g), so parameter change is -D(g).

    Exact next-step Adam formula at the current moments, not a frozen-diagonal
    approximation. No optimizer state, RNG, parameter, or .grad is mutated.
    """
    import torch
    index = {id(p): (p, g) for p, g in zip(params, grads)}
    answer = {}
    with torch.no_grad():
        for group in optimizer.param_groups:
            require(not group.get('amsgrad', False) and not group.get('maximize', False)
                    and group['weight_decay'] == 0 and not group.get('differentiable', False),
                    'only the original Adam configuration is supported')
            b1, b2 = group['betas']
            for p in group['params']:
                require(id(p) in index, 'optimizer parameter mapping changed')
                g = index[id(p)][1]
                if g is None:
                    answer[id(p)] = None
                    continue
                state = optimizer.state.get(p, {})
                step = float(state.get('step', 0))+1
                m = state.get('exp_avg', torch.zeros_like(p))
                v = state.get('exp_avg_sq', torch.zeros_like(p))
                mt = b1*m+(1-b1)*g
                vt = b2*v+(1-b2)*g.square()
                answer[id(p)] = (group['lr']*(mt/(1-b1**step))/
                    ((vt/(1-b2**step)).sqrt()+group['eps'])).detach()
    return tuple(answer[id(p)] for p in params)


def adam_metrics(optimizer, names, params, base, bce, raw, projected, control):
    """Same optimizer state and batch: base-only versus three auxiliary choices.

    The incremental descent is D(base+aux)-D(base); positive BCE dot would help
    BCE to first order. It need NOT be positive after Euclidean projection.
    """
    baseline = adam_descent(optimizer, params, base)
    result = {}
    for arm, aux in (('raw', raw), ('P', projected), ('N', control)):
        total = adam_descent(optimizer, params, add(base, aux))
        increment = tuple(None if a is None else a-b for a, b in zip(total, baseline))
        result[arm] = {}
        for module in MODULES:
            ids = [i for i, name in enumerate(names) if group_name(name) == module]
            bb, dd = tuple(bce[i] for i in ids), tuple(increment[i] for i in ids)
            result[arm][module] = dict(incremental_descent_norm=float(norm(dd)),
                incremental_BCE_dot=float(dot(bb, dd)), incremental_BCE_cosine=cosine(bb, dd),
                total_descent_BCE_cosine=cosine(bb, tuple(total[i] for i in ids)))
    return result


class ReceiptHook:
    """Verify what Adam actually receives, EVERY update, before optimizer.step."""
    def __init__(self, optimizer, model):
        self.model = model
        self.expected = None
        self.checked = 0
        self.handle = optimizer.register_step_pre_hook(self.check)

    def check(self, optimizer, args, kwargs):
        import torch
        require(self.expected is not None, 'optimizer.step without a prepared gradient receipt')
        params, grads = self.expected
        require(all(p.grad is not None and g is not None for p, g in zip(params, grads)),
                'Adam received missing gradients')
        flags = [torch.eq(p.grad, g).all() for p, g in zip(params, grads)]
        require(bool(torch.stack(flags).all()), 'Adam received overwritten, duplicated or incorrect gradients')
        require(all(p.grad is None for p in self.model.parameters() if not p.requires_grad),
                'frozen parameter received a gradient')
        self.expected = None
        self.checked += 1

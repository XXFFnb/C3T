"""Generate all predictions without access to VAL task or concept labels."""
import argparse
import csv
from collections import Counter
import hashlib
import os
from pathlib import Path
import tempfile

from cub_heldout_polarity.common import read, sha, write
from .common import (ATTR, KEYS, OUT, PHASE1, PRED_INPUTS, PRIMARY, PROXY, RANDOM_SEEDS, SCHEMA, SEAL_SHA, SETTINGS,
                     boundary, inputs, proxy_arrays, require, source_hashes)


def native_heads(positive, negative, state, original_p):
    import torch
    import torch.nn.functional as F
    plus, minus = torch.from_numpy(positive), torch.from_numpy(negative)
    ctx = torch.cat((plus,minus), dim=-1)
    prob = torch.cat([torch.sigmoid(F.linear(ctx[:,k].contiguous(), state['concept_prob_generators.0.weight'],
                     state['concept_prob_generators.0.bias'])) for k in range(ctx.shape[1])], dim=-1)
    def classify(p):
        z = plus*p.unsqueeze(-1) + minus*(1-p.unsqueeze(-1))
        return F.linear(z.flatten(1), state['c2y_model.0.weight'], state['c2y_model.0.bias']).numpy()
    return prob.numpy(), classify(prob), classify(torch.from_numpy(original_p))


def endpoint_arrays(key):
    import numpy as np
    with np.load(PHASE1/(key+'.npz'), allow_pickle=False) as archive:
        needed = {'positive','negative','W','logits','p'}
        require(set(archive.files) == needed, 'unexpected native archive members '+key)
        data = {name:archive[name] for name in needed}
    shapes = dict(positive=(1198,112,32), negative=(1198,112,32), W=(200,112,32),
                  logits=(1198,200), p=(1198,112))
    for name, shape in shapes.items():
        a = data[name]
        require(a.shape == shape and a.dtype == np.float32, key+' '+name+' shape/dtype')
        bad = ~np.isfinite(a)
        require(not bad.any(), f'{key} {name} nonfinite elements={bad.sum()}')
    require(((data['p'] >= 0) & (data['p'] <= 1)).all(), 'invalid archived probability')
    return data


def digest_context(digest, plus, minus):
    digest.update(plus.tobytes(order='C'))
    digest.update(minus.tobytes(order='C'))


def predict_endpoint(out, key, identity, proxy, reliable, exceptions):
    import numpy as np
    import torch
    from cub_heldout_polarity.evaluate import load_endpoint
    from .rotation import checked, semantic_head, variants
    data = endpoint_arrays(key)
    state = load_endpoint(identity)['state_dict']
    w = state['c2y_model.0.weight'].numpy().reshape(data['W'].shape)
    require(np.array_equal(w, data['W']) and state['concept_prob_generators.0.weight'].shape == (1,64)
            and state['c2y_model.0.bias'].shape == (200,), key+' native heads')
    g, valid, support = semantic_head(w,proxy,reliable)
    size = len(SETTINGS)
    probabilities = np.empty((size,*data['p'].shape), np.float32)
    logits = np.empty((size,*data['logits'].shape), np.float32)
    fixed = np.empty_like(logits)
    digests = [hashlib.sha256() for _ in SETTINGS]
    counts, maxima = Counter(), [Counter() for _ in SETTINGS]
    with torch.inference_mode():
        for i in range(0, len(data['p']), 16):
            sl = slice(i,i+16)
            try:
                for j,(plus,minus,errors,geo) in enumerate(variants(data['positive'][sl],data['negative'][sl],g,valid,i)):
                    p, l, lf = native_heads(plus,minus,state,data['p'][sl])
                    for field, values in [('p',p),('native logits',l),('fixed-p logits',lf)]:
                        checked(~np.isfinite(values), f'nonfinite {field} {SETTINGS[j]}')
                    if j == 0:
                        counts['active'] += int(geo.active.sum())
                        for reason, mask in geo.reasons.items():
                            counts[reason] += int(mask.sum())
                            exceptions.writerows((key,i+image,k,reason) for image,k in np.argwhere(mask))
                    if SETTINGS[j][1] == 0.:
                        dp = float(np.abs(p-data['p'][sl]).max())
                        dl = max(float(np.abs(a-data['logits'][sl]).max()) for a in (l,lf))
                        errors.update(replay_p_abs=dp,replay_logit_abs=dl)
                        require(dp <= 3e-6 and all(np.allclose(a,data['logits'][sl],atol=3e-4,rtol=1e-5)
                            and np.array_equal(a.argmax(1), data['logits'][sl].argmax(1)) for a in (l,lf))
                            and np.array_equal(p >= .5,data['p'][sl] >= .5), 'original/zero replay')
                        if j:
                            require(np.array_equal(l,logits[0,sl]) and np.array_equal(p,probabilities[0,sl])
                                    and np.array_equal(lf,fixed[0,sl]), 'zero rotation differs from A')
                    for field, value in errors.items():
                        maxima[j][field] = max(maxima[j][field],value)
                    probabilities[j,sl], logits[j,sl], fixed[j,sl] = p,l,lf
                    digest_context(digests[j],plus,minus)
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f'{key}, first image row {i}: {exc}') from exc
    np.savez(out/(key+'.npz'), p=probabilities, logits=logits, fixed_logits=fixed)
    return dict(support=support, position_counts=counts, conditions=[
        dict(setting=setting, maxima=m, context_sha256=d.hexdigest()) for setting,m,d in zip(SETTINGS,maxima,digests)])


def execute(out, check_only=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'use CPU-only command')
    with boundary(out, PRED_INPUTS) as access:
        info, artifacts = inputs(access)
        if check_only:
            access.clean()
            print('12 matched StageA0 endpoints and sealed context archives verified. No forward pass.')
            return
        import torch
        import numpy as np
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        proxy,reliable = proxy_arrays()
        config = dict(schema=SCHEMA, settings=SETTINGS, sources=source_hashes(), phase1_summary_sha256=SEAL_SHA,
                      checkpoints=info, native_archives={k:artifacts[k+'.npz'] for k in KEYS},
                      proxy_sha256=sha(PROXY), proxy_receipt_sha256=sha(ATTR), batch_size=16, threads=4,
                      torch=str(torch.__version__), numpy=np.__version__, random_generator='PCG64(seed,row)',
                      primary=dict(model='M',control='B',fraction=PRIMARY,probability='native_p'),
                      random_seeds=RANDOM_SEEDS, task_split='VAL1198', concept_scoring='VAL1196 certainty-4',
                      screening=dict(min_gain_pp=.5,min_improving_FTs=3,semantic_minus_random_mean_pp='>0',
                                     concept='all FT nondecreasing sufficient; any decline requires review'))
        write(out/'config.json',config)
        audit = {}
        with (out/'position_exceptions.csv').open('x',newline='') as stream:
            exceptions = csv.writer(stream)
            exceptions.writerow(['endpoint','VAL_row','concept','reason'])
            for key in KEYS:
                audit[key] = predict_endpoint(out,key,info[key],proxy,reliable,exceptions)
                print(key, 'predictions frozen',flush=True)
        require(not torch.cuda.is_initialized(), 'CUDA initialized')
        access.clean()
        write(out/'prediction_audit.json',dict(endpoints=audit, VAL_task_labels_read=0, VAL_concept_labels_read=0,
              TEST_reads=0, denials=len(access.events), authorized_inputs=sorted(map(str,access.allowed))))
    names = ['config.json','prediction_audit.json','position_exceptions.csv',*(k+'.npz' for k in KEYS)]
    write(out/'PREDICTIONS_COMPLETE.json',dict(schema=SCHEMA,sha256={n:sha(out/n) for n in names}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    check=parser.parse_args().check_inputs
    out = Path(tempfile.mkdtemp(prefix='polarity_input_check_')) if check else OUT
    if not check:
        out.mkdir(parents=True,exist_ok=False)
    try:
        execute(out,check)
    except Exception as exc:
        write(out/'STOP.json',dict(reason=str(exc)))
        raise


if __name__ == '__main__':
    main()

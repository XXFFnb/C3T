"""CPU-only fixed-reference held-out polarity evaluation; never trains or opens TEST."""
import argparse
import json
import os
from pathlib import Path
import time
from .common import (ROOT, PACKAGE, DEFAULT, MAIN, TOP3, ORIGIN, STAGEA_SHA, METHODS,
                     require, sha, read, write, rows, setup, identities, input_paths, guard)


def load_endpoint(identity):
    import torch
    path = ROOT/identity['path']
    require(sha(path)==identity['checkpoint_sha256'], 'checkpoint SHA '+str(path))
    require(sha(path.parent/'training_audit.json')==identity['training_audit_sha256'], 'training audit SHA')
    packed = torch.load(path, map_location='cpu', weights_only=False)
    require(packed['epoch']==20 and packed['global_step']==1500 and packed['arm']==identity['arm']
            and packed['initial_checkpoint_sha256']==STAGEA_SHA, 'fixed endpoint metadata')
    seed = packed.get('finetune_seed',packed.get('seed'))
    require(seed==identity['finetune_seed'], 'FT seed metadata')
    require(all(v.device.type=='cpu' for v in packed['state_dict'].values()), 'CPU weights only')
    return packed


def replay(p, logits, old, name):
    import numpy as np
    require(np.isfinite(p).all() and np.isfinite(logits).all(), 'finite native replay '+name)
    delta_l, delta_p = float(np.max(np.abs(logits-old['logits']))), float(np.max(np.abs(p-old['p'])))
    changed=np.flatnonzero(logits.argmax(1)!=old['logits'].argmax(1))
    return dict(max_abs_logits=delta_l, max_abs_probabilities=delta_p,
                all_task_predictions_identical=bool(len(changed)==0),changed_task_prediction_indices=changed.tolist(),
                changed_task_predictions=len(changed),
                historical_GPU_logit_tolerance_met=bool(np.allclose(logits,old['logits'],atol=.0003,rtol=1e-5)),
                historical_GPU_probability_tolerance_met=bool(np.allclose(p,old['p'],atol=3e-6,rtol=0)),
                historical_GPU_logit_atol=.0003,historical_GPU_logit_rtol=1e-5,historical_GPU_probability_atol=3e-6,
                CPU_functional_module_arithmetic_parity_checked_in_smoke=True,
                historical_GPU_tolerance_is_reported_not_redefined=True)


def pool_cache(out, image_rows, backbone, dino, state, adapter, saved, batch_size):
    import io
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from .native import pool_forward, forward, backbone_digest
    identity = dict(image_ids=[r['image_id'] for r in image_rows],
                    image_sha256=[r['image_sha256'] for r in image_rows],
                    backbone_tensor_sha256=backbone_digest(state),
                    preprocess='RGB_CenterCrop299_ToTensor_Normalize_mean0.5_std2.0', device='cpu')
    receipt_path, cache_path = out/'pool_cache.json', out/'pool512.npy'
    if receipt_path.exists():
        receipt = read(receipt_path)
        require(receipt['identity']==identity and sha(cache_path)==receipt['sha256'], 'pool cache identity')
        value = np.load(cache_path, allow_pickle=False)
        require(value.shape==(len(image_rows),512), 'pool cache shape')
        print('REUSE_CPU_POOL_CACHE', value.shape, flush=True)
        return value
    transform = transforms.Compose([transforms.CenterCrop(299), transforms.ToTensor(),
                                     transforms.Normalize([.5]*3,[2.]*3)])
    pools, start = [], time.monotonic()
    for lo in range(0,len(image_rows),batch_size):
        block = image_rows[lo:lo+batch_size]
        pixels = []
        for r in block:
            path = ROOT/'data/CUB_200_2011/images'/r['physical_key']
            content = path.read_bytes()
            import hashlib
            require(hashlib.sha256(content).hexdigest()==r['image_sha256'], 'image bytes '+r['image_id'])
            with Image.open(io.BytesIO(content)) as im:
                pixels.append(transform(im.convert('RGB')))
        value = pool_forward(backbone, torch.stack(pixels))
        pools.append(value.numpy())
        if lo==0:
            p, logits, _, _ = forward(state,adapter,value,torch.from_numpy(dino[:len(block)]))
            old = {k:v[:len(block)] for k,v in saved.items()}
            print('FIRST_BATCH_REPLAY', json.dumps(replay(p.numpy(),logits.numpy(),old,'seed0_B first batch')), flush=True)
        if lo==0 or (lo//batch_size+1)%8==0 or lo+len(block)==len(image_rows):
            print(f'CPU_POOL {lo+len(block)}/{len(image_rows)} elapsed={time.monotonic()-start:.1f}s',flush=True)
    value = np.concatenate(pools)
    with cache_path.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
    write(receipt_path, dict(identity=identity,sha256=sha(cache_path),images=len(image_rows)))
    return value


def run(args):
    out = args.run_dir.resolve()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', "launch with CUDA_VISIBLE_DEVICES='' (CPU only)")
    setup(out)
    info = identities()
    val_rows = rows(TOP3/'evaluation/image_manifest.csv')
    train_manifest = rows(ORIGIN/'TRAIN_manifest.csv')
    train_rows = [r for r in train_manifest if r['concept_L']=='True']
    image_rows = val_rows+train_rows
    inputs = input_paths(info)
    with guard(out, inputs, image_rows) as audit:
        import numpy as np
        import torch
        from .data import attribute_reference, saved_predictions, features, array_sha
        from .native import backbone_digest, make_backbone, forward
        from .metrics import rivals, coordinate, measure
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        require(not torch.cuda.is_initialized(), 'CUDA must remain uninitialized')
        before = {str(p.relative_to(ROOT)):sha(p) for p in inputs}
        for root, seal_name, filenames in [(MAIN,'FINAL_VAL_COMPLETE.json',[
            'checkpoint_identities.json','split_access_and_duplicate_sensitivity_audit.json']),
            (TOP3,'VAL_COMPLETE.json',['checkpoint_identities.json','image_manifest.csv'])]:
            seal = read(root/seal_name)['artifact_sha256']
            require(all(sha(root/'evaluation'/n)==seal[n] for n in filenames), 'prior evaluation seal')
        states, reliable, actual_train_rows, attribute_audit = attribute_reference()
        require(actual_train_rows==train_rows, 'legal TRAIN-L image alignment')
        saved, accessed = saved_predictions(val_rows)
        dino = features(val_rows,train_rows)
        require(len(val_rows)==1198 and len(train_rows)==600, 'split sizes')
        duplicate = read(MAIN/'evaluation/split_access_and_duplicate_sensitivity_audit.json')['inherited_same_bytes']
        vr = [r for r in val_rows if r['image_id']==str(duplicate['val_image_id'])]
        tr = [r for r in train_manifest if r['image_id']==str(duplicate['train_image_id'])]
        require(len(vr)==len(tr)==1 and vr[0]['image_sha256']==tr[0]['image_sha256']==duplicate['sha256'], 'duplicate identity')
        protocol = dict(protocol='cub-heldout-polarity-stagea0-ft0123-v1',device='cpu',seeds=list(range(4)),
            methods=list(METHODS),epoch=20,updates=1500,stagea0_sha256=STAGEA_SHA,
            references=['fixed_B_Top1','fixed_B_Top3'], rivals='saved same-seed B nontrue logits, stable descending; class-index tie',
            semantic_reference='TRAIN-L600 only; 3/class unanimous finite binary; no VAL concepts',
            mask='reliable[y,k] & reliable[r,k] & (a_y,k-a_r,k in {-1,+1}); shared across all methods',
            sign='mean(t*q>0), strict zero threshold',violation='mean(t*q<0); nonagreement mean(t*q<=0)',
            alignment='mean(t*cos(v,Delta)); zero-norm valid slots retained with alignment 0',
            geometry_precision='native FP32 context endpoints cast separately to FP64 before subtraction; FP64 geometry',
            averaging='micro across valid image-rival-concept triples per seed; unweighted mean and sample SD across 4 seeds',
            partitions=['VAL1198','VAL1197','TRAIN_L600_in_sample_only'],
            duplicate=duplicate, excluded_from_VAL1197=[str(duplicate['val_image_id'])],
            TRAIN_L_reference='current B logits at same fixed epoch20, same mask rule; descriptive in-sample control only',
            no_threshold_selection=True,no_checkpoint_selection=True,TEST_opened=False,VAL_concept_labels_read=False)
        write(out/'PROTOCOL.json',protocol)
        write(out/'INPUT_SHA256.json',before)
        write(out/'ATTRIBUTE_AUDIT.json',attribute_audit)
        write(out/'ACCESSED_NPZ_MEMBERS.json',accessed)
        packed = load_endpoint(info['seed0_B'])
        frozen_digest = backbone_digest(packed['state_dict'])
        backbone = make_backbone(packed['state_dict'])
        with torch.inference_mode():
            pool = pool_cache(out,image_rows,backbone,dino,packed['state_dict'],packed['adapter_state_dict'],
                              saved['seed0_B'],args.batch_size)
        del backbone, packed
        labels = np.array([int(r['class_id']) for r in image_rows],np.int64)
        ids = np.array([r['image_id'] for r in image_rows])
        references, replays = {}, {}
        allfiles = {}
        for seed in range(4):
            for arm in METHODS:
                key = f'seed{seed}_{arm}'
                packed = load_endpoint(info[key])
                state, adapter = packed['state_dict'], packed['adapter_state_dict']
                require(backbone_digest(state)==frozen_digest, 'all16 backbone/fc tensor equality '+key)
                ps, ls, ds = [], [], []
                with torch.inference_mode():
                    for lo in range(0,len(image_rows),args.batch_size):
                        p, logits, positive, negative = forward(state,adapter,torch.from_numpy(pool[lo:lo+args.batch_size]),
                                                               torch.from_numpy(dino[lo:lo+args.batch_size]))
                        ps.append(p.numpy());ls.append(logits.numpy())
                        ds.append((positive.double()-negative.double()).numpy())
                p, logits, delta = np.concatenate(ps),np.concatenate(ls),np.concatenate(ds)
                replays[key] = replay(p[:1198],logits[:1198],saved[key],key)
                if arm=='B':
                    references[seed] = np.concatenate([rivals(saved[key]['logits'],labels[:1198],3),
                                                      rivals(logits[1198:],labels[1198:],3)])
                r = references[seed]
                t, mask = coordinate(states,reliable,labels,r)
                w = state['c2y_model.0.weight'].numpy().reshape(200,112,32)
                values = measure(w,delta,labels,r,t,mask)
                require(all(np.isfinite(values[k]).all() for k in ('signed_q','alignment','delta_norm','v_norm')),
                        'finite geometry '+key)
                target = out/(key+'.npz')
                with target.open('wb') as stream:
                    np.savez_compressed(stream,**values,image_ids=ids,labels=labels,rivals=r,semantic_sign=t,
                                        logits=logits,historical_VAL_logits=saved[key]['logits'],p=p,
                                        all_context_delta_norm=np.linalg.norm(delta,axis=-1))
                allfiles[target.name] = sha(target)
                changed=replays[key]['changed_task_prediction_indices']
                replays[key].update(changed_task_image_ids=[str(ids[i]) for i in changed],
                                    historical_changed_predictions=saved[key]['logits'][changed].argmax(1).tolist(),
                                    CPU_changed_predictions=logits[changed].argmax(1).tolist(),
                                    backbone_tensor_sha256=frozen_digest,common_triple_mask_sha256=array_sha(mask),
                                    common_rivals_sha256=array_sha(r),checkpoint_sha256=info[key]['checkpoint_sha256'])
                print(f'ENDPOINT {key} task_correct={int((logits[:1198].argmax(1)==labels[:1198]).sum())}/1198 '
                      f'valid_Top3={int(mask[:1198].sum())} replay={replays[key]["max_abs_logits"]:.3g}',flush=True)
                del packed,state,adapter,p,logits,delta,values
        for seed in range(4):
            for field in ('common_triple_mask_sha256','common_rivals_sha256'):
                require(len({replays[f'seed{seed}_{a}'][field] for a in METHODS})==1, 'shared triples '+field)
        after = {str(p.relative_to(ROOT)):sha(p) for p in inputs}
        require(after==before,'historical inputs changed during read-only evaluation')
        require(not torch.cuda.is_initialized(),'CUDA initialized')
        write(out/'REPLAY_AUDIT.json',replays)
        audit.clean()
        write(out/'COMPLETE.json',dict(status='COMPLETE',artifact_sha256=allfiles,
            protocol_sha256=sha(out/'PROTOCOL.json'),input_hashes_unchanged=True,
            frozen_backbone_all16_equal=True,CUDA_initialized=False,TEST_opened=False,
            VAL_concept_labels_read=False,TRAIN_U_concepts_indexed=0,
            environment=dict(torch=torch.__version__,numpy=np.__version__,threads=args.threads),
            checkpoint_identities=info))
        print('COMPLETE',out,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=16)
    args = parser.parse_args()
    require(args.threads>0 and args.batch_size>0,'positive CPU settings')
    run(args)


if __name__=='__main__':
    main()

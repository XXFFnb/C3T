"""Owner GPU only: exact two canonical FT views, no StageA random-view substitution."""
from pathlib import Path
from .common import *
from .runtime import arguments, identity, load_inputs, cpu_gate, prepared_identity, failure


def load_stagea(p, contract, device, stagea_run=None):
    import torch
    from awa2_c3t_generalization.stagea_model import fresh_model
    from awa2_c3t_generalization.stagea_runtime import tensor_digest
    from .lineage import completed_stagea
    selected = completed_stagea(stagea_run)
    ready = selected['receipt']
    path = Path(selected['checkpoint'])
    packed = torch.load(path, map_location='cpu', weights_only=True)
    model, _ = fresh_model(p,contract['stagea_concept_weights'],'cpu')
    frozen = tensor_digest(model.pre_concept_model.state_dict())
    if selected['kind']=='original':
        require(packed['epoch']==100 and packed['optimizer_updates']==46500
                and packed['RUN_sha256']==sha(LIVE/'RUN.json'), 'original StageA100 provenance/budget invalid')
        model.load_state_dict(packed['state_dict'],strict=True)
        require(tensor_digest(model.state_dict())==ready['final_state_sha256'], 'original StageA100 state mismatch')
    else:
        require(packed['format']=='AWA2_FAST_FULL_STATE_V1' and packed['identity']==ready['identity']
                and packed['precision']=='FP32' and packed['AMP'] is False
                and packed['sampler']['epoch']==101 and packed['sampler']['next_batch']==0
                and packed['progress']['updates']==46500
                and int(packed['progress']['exposure'].sum())==2976000, 'fast StageA100 full-state budget mismatch')
        model.load_state_dict(packed['model'],strict=True)
        require(tensor_digest(model.state_dict())==ready['final_state_sha256']
                and ready['initial_state_sha256']!=ready['final_state_sha256'],'fast final StageA state audit mismatch')
    require(tensor_digest(model.pre_concept_model.state_dict())==frozen,'selected StageA changed official frozen ResNet34/FC/BN')
    return model.to(device).eval(), selected['sha256']


def load_dino(p, device):
    import importlib
    import os
    import sys
    import torch
    from awa2_c3t_generalization.common import resource_path
    spec = p['resources']['dinov2_vitb14']
    ident_path, repo = resource_path(spec['identity']), resource_path(spec['repo'])
    require(sha(ident_path) == spec['identity_sha256'], 'DINO source identity changed')
    registered = read_json(ident_path)
    require(registered['commit'] == spec['commit'], 'DINO commit changed')
    for name, expected in registered['source_sha256'].items():
        require(sha(repo/name) == expected, 'DINO official source changed: '+name)
    require(sha(resource_path(spec['path'])) == spec['sha256'], 'DINO pretrained weight changed')
    os.environ['XFORMERS_DISABLED'] = '1'  # Same source/backend choice as CUB.
    sys.path.insert(0,str(repo))
    backbones = importlib.import_module('dinov2.hub.backbones')
    require(Path(backbones.__file__).resolve().is_relative_to(repo), 'DINO import shadowed')
    model = backbones.dinov2_vitb14(pretrained=False)
    model.load_state_dict(torch.load(resource_path(spec['path']),map_location='cpu',weights_only=True),strict=True)
    require(model.embed_dim == 768 and model.patch_size == 14 and model.num_register_tokens == 0,
            'DINO architecture changed')
    return model.eval().requires_grad_(False).to(device)


def pool_forward(backbone, images):
    import torch
    x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
    x = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(x))))
    return backbone.avgpool(x).flatten(1)


def check_cache(out, ident):
    import numpy as np
    path = out/'cache'
    audit = read_json(path/'COMPLETE.json')
    require(audit['status'] == 'COMPLETE_TWO_ACTUAL_FT_VIEWS' and audit['identity'] == ident,
            'FT cache identity mismatch')
    for name in ('pool.npy','dino.npy','view_receipts.json'):
        require(sha(path/name) == audit['sha256'][name], 'FT view cache changed: '+name)
    for name,width in (('pool.npy',512),('dino.npy',768)):
        a = np.load(path/name,mmap_mode='r',allow_pickle=False)
        require(a.shape == (29773,2,width) and a.dtype == np.float32 and np.isfinite(a).all(), 'FT feature cache shape/value invalid')
    return path, audit


def cache_identity(out, p):
    return dict(source=source_identity(), input_sha256=prepared_identity(out),
                environment=read_json(out/'environment.json'),
                resnet34=p['resources']['resnet34'], dinov2=p['resources']['dinov2_vitb14'],
                view='RGB_CenterCrop299_then_identity_or_hflip; same_actual_PIL_view_to_both_encoders',
                random_view_seed='(240037+seed*10000019+(((epoch-1)*29773+index)*2+1))%2**32; CPU rand(1)<0.5',
                precision='FP32_no_AMP_no_TF32', TEST_access=False, VAL_access=False)


def main():
    args = arguments(__doc__,('build',)).parse_args()
    from .lineage import completed_stagea
    completed_stagea(args.stagea_run)
    out = output_dir(args.run_dir)
    configure_paths(out)
    from .guard import guard_for,worker_spec
    try:
        with guard_for(out,'cache',stagea_run=args.stagea_run) as guard:
            cpu_gate()
            from .runtime import ft_initialization
            ft_initialization(args,out)
            device = owner_device(args.device,out,stagea_run=args.stagea_run)
            p,rows,c = load_inputs(guard)
            ident = cache_identity(out,p)
            if (out/'cache/COMPLETE.json').exists():
                check_cache(out,ident)
                print('REUSE_VERIFIED_FT_VIEW_CACHE updates=0')
                return
            directory = out/'cache'
            directory.mkdir(exist_ok=False)  # Never silently reuse partial cache.
            import time
            import numpy as np
            import torch
            from .data import FeatureImages,worker_init,options_from
            from torch.utils.data import DataLoader
            from awa2_c3t_generalization.stagea_runtime import array_digest, tensor_digest
            core,_ = load_stagea(p,c,device,args.stagea_run)
            dino = load_dino(p,device)
            before = tensor_digest(core.pre_concept_model.state_dict())
            dinobefore = tensor_digest(dino.state_dict())
            pool = np.lib.format.open_memmap(directory/'pool.npy',mode='w+',dtype=np.float32,shape=(len(rows),2,512))
            features = np.lib.format.open_memmap(directory/'dino.npy',mode='w+',dtype=np.float32,shape=(len(rows),2,768))
            records = []
            start = time.perf_counter()
            dataset = FeatureImages(rows)
            dataset.guard_spec = worker_spec(guard)
            opts = options_from(args)
            kwargs = dict(batch_size=32,shuffle=False,num_workers=opts['num_workers'],pin_memory=opts['pin_memory'],
                          worker_init_fn=worker_init,generator=torch.Generator().manual_seed(271828))
            if opts['num_workers']:
                kwargs.update(multiprocessing_context='spawn',persistent_workers=opts['persistent_workers'],
                              prefetch_factor=opts['prefetch_factor'],timeout=60)
            loader = DataLoader(dataset,**kwargs)
            # Batches of32 image IDs =64 actual views; only preprocessing pass.
            # Formal optimizer batch remains64 images throughout all experiments.
            with torch.no_grad():
                for step,(indices,primary_cpu,dino_cpu) in enumerate(loader):
                    begin = step*32
                    chunk = rows[begin:begin+len(indices)]
                    require(indices.tolist()==list(range(begin,begin+len(chunk))),'canonical cache row order drift')
                    primary = primary_cpu.flatten(0,1).to(device,non_blocking=True)
                    secondary = dino_cpu.flatten(0,1).to(device,non_blocking=True)
                    pooled = pool_forward(core.pre_concept_model,primary)
                    cls = dino.forward_features(secondary)['x_norm_clstoken']
                    require(torch.isfinite(pooled).all() and torch.isfinite(cls).all(), 'nonfinite visual cache')
                    pool[begin:begin+len(chunk)] = pooled.reshape(-1,2,512).cpu().numpy()
                    features[begin:begin+len(chunk)] = cls.reshape(-1,2,768).cpu().numpy()
                    for row,a,b in zip(chunk,primary_cpu,dino_cpu):
                        records.append(dict(image_id=row['image_id'],raw_sha256=row['file_sha256'],
                            primary_pixels=[array_digest(x.numpy()) for x in a],
                            dino_pixels=[array_digest(x.numpy()) for x in b]))
                    if begin//32 % 10 == 0:
                        print('FT_CANONICAL_VIEW_CACHE',min(begin+32,len(rows)),'/',len(rows),'updates=0',flush=True)
            pool.flush(); features.flush()
            del pool,features,loader
            require(tensor_digest(core.pre_concept_model.state_dict()) == before
                    and tensor_digest(dino.state_dict()) == dinobefore, 'frozen encoder/BN changed')
            atomic_json(directory/'view_receipts.json',records)
            atomic_json(directory/'COMPLETE.json',dict(status='COMPLETE_TWO_ACTUAL_FT_VIEWS',identity=ident,
                sha256={name:sha(directory/name) for name in ('pool.npy','dino.npy','view_receipts.json')},
                resnet_state_sha256=before,dino_state_sha256=dinobefore,seconds=time.perf_counter()-start,
                optimizer_updates=0, image_count=len(rows),views_per_image=2,loader_settings=opts,
                StageA_random_views_replaced=False,VAL_opened=False,TEST_opened=False))
            print('AWA2_FAST_FT_VIEW_CACHE_COMPLETE optimizer_updates=0',flush=True)
    except BaseException as error:
        failure(out,error)
        raise


if __name__ == '__main__':
    main()

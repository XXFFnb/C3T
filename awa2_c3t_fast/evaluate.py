"""Owner fixed final epoch20 VAL evaluation, ONLY after every predeclared FT model is sealed. TEST is closed."""
import csv
import time
from pathlib import Path
from .common import *
from .runtime import arguments,cpu_gate,load_inputs,ft_initialization


def seal_models(out,selected_sha):
    """No torch, no VAL access: refuse a missing arm before any evaluation data read."""
    from .runtime import prepared_identity
    input_sha = prepared_identity(out)
    entries = []
    for seed in range(4):
        for arm in 'BCDM':
            directory = out/f'finetune_seed{seed}'/arm
            receipt = read_json(directory/'TRAINING_COMPLETE.json')
            ident = receipt['identity']
            require(receipt['status']=='COMPLETE_FIXED_FINAL_EPOCH' and receipt['epoch']==20
                    and receipt['optimizer_updates']==9320 and receipt['exposures']==595460,
                    'all16 final FT budgets must complete before VAL')
            require(ident['source']==source_identity() and ident['protected']==protected_identity()
                    and ident['StageA100_sha256']==selected_sha and ident['seed']==seed and ident['arm']==arm
                    and ident['seeds']==[0,1,2,3] and ident['arms']==['B','C','D','M'], 'FT model provenance mismatch')
            require(ident['epochs']==20 and ident['batch_size']==64 and not ident['drop_last']
                    and not receipt['VALIDATION_opened'] and not receipt['TEST_opened'], 'FT split/budget violation')
            require(ident['input_sha256']==input_sha,'FT input hash audit no longer matches final models')
            require(receipt['trainable_parameters']==5976819,'FT scope mismatch')
            checkpoint = directory/'final_epoch20.pt'
            require(sha(checkpoint)==receipt['checkpoint_sha256'],'final FT checkpoint changed')
            entries.append(dict(seed=seed,arm=arm,path=str(checkpoint),sha256=receipt['checkpoint_sha256'],receipt=receipt))
    common = [{k:v for k,v in item['receipt']['identity'].items() if k not in ('seed','arm')} for item in entries]
    require(all(v==common[0] for v in common),'unpaired FT identities/settings')
    from .runtime import native_gate
    native_gate(out/'FT_NATIVE_PASS.json',common[0])
    return dict(status='ALL16_FIXED_FINAL_MODELS_SEALED',source=source_identity(),
                selected_StageA_sha256=selected_sha,models=entries,TEST_access=False)


def evaluation_guard(out,stagea_run):
    from .guard import guard_for,TrainGuard
    from .common import PREPARED
    base = guard_for(out,'final_VAL',stagea_run=stagea_run)
    class FinalValGuard(TrainGuard):
        def audit(self,event,args):
            if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
                path = Path(os.fsdecode(args[0])).resolve()
                if path==PREPARED/'VAL.csv':
                    mode,flags = args[1:3]
                    writing = (isinstance(mode,str) and any(c in mode for c in 'wax+')) or (
                        isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
                    if self.phase=='EVALUATION_ONLY' and getattr(self,'all16_sealed',False) and not writing:
                        return  # Exact manifest, only after fixed-final seal; TEST/raw tables still denied.
                    self.deny(event,args)
            return super().audit(event,args)
    return FinalValGuard(out,'final_VAL',base.allowed,base.final,base.image_root)


def val_inputs(guard,contract):
    import numpy as np
    from .common import PREPARED
    require(guard.phase=='EVALUATION_ONLY' and guard.all16_sealed,'final-model seal required before reading VAL')
    seal = read_json(PREPARED/'PLAN_SEAL.json')
    require(sha(PREPARED/'VAL.csv')==seal['artifacts_sha256']['VAL.csv'],'fixed VAL manifest changed')
    with (PREPARED/'VAL.csv').open(newline='',encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows)==3700 and len({r['image_id'] for r in rows})==3700
            and all(r['split']=='VAL' for r in rows),'fixed VAL inventory invalid')
    for row in rows:
        path = (guard.image_root/row['image_id']).resolve()
        require(path.is_relative_to(guard.image_root),'invalid VAL path')
        row['path'] = str(path)
    guard.images = {Path(row['path']) for row in rows}
    labels = np.asarray([int(r['class_id']) for r in rows],np.int64)
    require(set(labels)==set(range(50)),'VAL must be closed-set all50 classes')
    # Explicit class-level proxy from TRAIN-L150, never raw VAL/TEST attributes.
    targets = contract['states'][labels].copy()
    require(contract['reliable'].all() and targets.shape==(3700,85),'unreliable class attribute proxy')
    return rows,labels,targets


def val_cache(out,guard,p,rows,contract,device,stagea_run,seal_sha):
    import numpy as np
    import torch
    from .cache import load_stagea,load_dino,pool_forward
    from .data import canonical_primary
    from .common import PREPARED
    directory = out/'evaluation/VAL_cache'
    identity = dict(source=source_identity(),final_models_seal_sha256=seal_sha,
                    VAL_manifest_sha256=sha(PREPARED/'VAL.csv'),environment=read_json(out/'environment.json'),
                    crop='same actual RGB CenterCrop299 primary, DINO Resize224 BICUBIC',precision='FP32',TEST=False)
    if (directory/'COMPLETE.json').exists():
        receipt = read_json(directory/'COMPLETE.json')
        require(receipt['identity']==identity,'VAL cache identity changed')
        for name in ('pool.npy','dino.npy','RAW_VAL_HASHES.json'):
            require(sha(directory/name)==receipt['sha256'][name],'VAL cache changed')
    else:
        directory.mkdir(exist_ok=False)
        core,_ = load_stagea(p,contract,device,stagea_run)
        dino = load_dino(p,device)
        pool = np.lib.format.open_memmap(directory/'pool.npy',mode='w+',dtype=np.float32,shape=(3700,512))
        cls = np.lib.format.open_memmap(directory/'dino.npy',mode='w+',dtype=np.float32,shape=(3700,768))
        hashes = []
        with torch.inference_mode():
            for begin in range(0,len(rows),32):
                chunk = rows[begin:begin+32]
                for row in chunk:
                    require(sha(row['path'])==row['file_sha256'],'VAL file hash changed')
                    hashes.append(dict(image_id=row['image_id'],sha256=row['file_sha256']))
                views = [canonical_primary(row['path']) for row in chunk]
                x = torch.stack([a for a,b in views]).to(device)
                dx = torch.stack([b for a,b in views]).to(device)
                hp = pool_forward(core.pre_concept_model,x)
                hd = dino.forward_features(dx)['x_norm_clstoken']
                require(torch.isfinite(hp).all() and torch.isfinite(hd).all(),'nonfinite VAL features')
                pool[begin:begin+len(chunk)] = hp.cpu().numpy()
                cls[begin:begin+len(chunk)] = hd.cpu().numpy()
                if begin%320==0:
                    print('FIXED_FINAL_VAL_CACHE',begin,'/',len(rows),'optimizer_updates=0',flush=True)
        pool.flush();cls.flush()
        del pool,cls,core,dino
        atomic_json(directory/'RAW_VAL_HASHES.json',hashes)
        atomic_json(directory/'COMPLETE.json',dict(identity=identity,
            sha256={name:sha(directory/name) for name in ('pool.npy','dino.npy','RAW_VAL_HASHES.json')},
            TEST_opened=False,training_supervision=False))
    pool,cls = [np.load(directory/name,mmap_mode='r',allow_pickle=False) for name in ('pool.npy','dino.npy')]
    require(pool.shape==(3700,512) and cls.shape==(3700,768) and pool.dtype==cls.dtype==np.float32
            and np.isfinite(pool).all() and np.isfinite(cls).all(),'VAL cache shape/finite failure')
    return pool,cls


def write_csv(path,rows):
    import io
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    data = stream.getvalue().encode('utf-8')
    path = Path(path)
    if path.exists():
        require(path.read_bytes()==data,'existing derived final CSV differs; preserve and review')
        return
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('wb') as target:
        target.write(data);target.flush();os.fsync(target.fileno())
    os.replace(temporary,path)


def main():
    args = arguments(__doc__,('final-val',)).parse_args()
    from .lineage import completed_stagea
    completed_stagea(args.stagea_run)
    out = output_dir(args.run_dir)
    configure_paths(out)
    with evaluation_guard(out,args.stagea_run) as guard:
        cpu_gate()
        selected = ft_initialization(args,out)
        sealed = seal_models(out,selected['sha256'])  # Before VAL or CUDA initialization.
        directory = out/'evaluation'
        directory.mkdir(exist_ok=True)
        from .runtime import bind
        bind(directory,sealed)
        if (directory/'COMPLETE.json').exists():
            complete = read_json(directory/'COMPLETE.json')
            require(complete['final_models_seal_sha256']==sha(directory/'IDENTITY.json')
                    and complete['source']==source_identity()
                    and complete['RESULTS_sha256']==sha(directory/'RESULTS.json'),'evaluation seal/results changed')
            for name,expected in complete['output_sha256'].items():
                require(sha(directory/name)==expected,'final evaluation CSV changed')
            print('REUSE_COMPLETE_ALL16_FIXED_FINAL_VAL',flush=True)
            return
        guard.all16_sealed = True
        guard.phase = 'EVALUATION_ONLY'
        device = owner_device(args.device,out,stagea_run=args.stagea_run)
        p,_,contract = load_inputs(guard)
        rows,labels,concepts = val_inputs(guard,contract)
        start = time.perf_counter()
        pool,cls = val_cache(out,guard,p,rows,contract,device,args.stagea_run,sha(directory/'IDENTITY.json'))
        import copy
        import numpy as np
        import torch
        from .cache import load_stagea
        from .models import Student
        from .metrics import compute_metrics,summarize
        teacher,_ = load_stagea(p,contract,'cpu',args.stagea_run)
        metric_rows,resource_rows = [],[]
        with torch.inference_mode():
            for entry in sealed['models']:
                packed = torch.load(entry['path'],map_location='cpu',weights_only=True)
                require(packed['identity']==entry['receipt']['identity'] and packed['precision']=='FP32'
                        and packed['AMP'] is False and packed['progress']['updates']==9320
                        and packed['sampler']['epoch']==21 and packed['sampler']['next_batch']==0,'final FT checkpoint budget mismatch')
                model = Student(copy.deepcopy(teacher))
                model.load_state_dict(packed['model'],strict=True)
                del packed
                model.eval().requires_grad_(False).to(device)
                predictions,concept_predictions = [],[]
                for begin in range(0,len(rows),128):
                    hp = torch.from_numpy(pool[begin:begin+128].copy()).to(device)
                    hd = torch.from_numpy(cls[begin:begin+128].copy()).to(device)
                    output = model(hp,hd)
                    require(torch.isfinite(output['p']).all() and torch.isfinite(output['logits']).all(),'nonfinite final predictions')
                    predictions.extend(output['logits'].argmax(1).cpu().tolist())
                    concept_predictions.append((output['p']>=.5).cpu().numpy())
                scores = compute_metrics(labels,np.asarray(predictions),concepts,np.concatenate(concept_predictions))
                metric_rows.append(dict(seed=entry['seed'],arm=entry['arm'],**scores))
                r = entry['receipt']
                resource_rows.append(dict(seed=entry['seed'],arm=entry['arm'],updates=r['optimizer_updates'],
                    active_training_seconds=r['seconds'],trainable_parameters=r['trainable_parameters'],
                    peak_allocated_bytes=r['peak_allocated_bytes'],peak_reserved_bytes=r['peak_reserved_bytes'],
                    TRAIN_L_images=150,TRAIN_images=29773,TRAIN_L_fraction=150/29773,
                    legal_C3T_unique_slot_coverage=(r['unique_supervised_slots']/r['legal_L_slots'] if r['legal_L_slots'] else None),
                    legal_C3T_valid_triples=r['valid_triples'],legal_L_slots=r['legal_L_slots']))
                print('FIXED_FINAL_VAL',entry['seed'],entry['arm'],scores,flush=True)
                del model
        summary,paired,paired_summary = summarize(metric_rows)
        outputs = {'metrics_per_seed.csv':metric_rows,'metrics_mean_sample_std.csv':summary,
                   'paired_per_seed.csv':paired,'paired_mean_sample_std.csv':paired_summary,'resources_and_coverage.csv':resource_rows}
        for values in outputs.values():
            for row in values:
                row['concept_label_note']='class-level attribute proxy; not image-level truth or faithfulness'
        # Atomic result bundle first; CSVs are derived display artifacts and no scores
        # are read to change the definition, seeds, checkpoints or hyperparameters.
        bundle = dict(per_seed=metric_rows,summary=summary,paired=paired,
            paired_summary=paired_summary,resources=resource_rows,concept_note='class-level attribute proxy, NOT image-level faithfulness',
            units='percent; paired differences percentage points; sample std ddof1',
            gradient_audits='FT_NATIVE_PASS.json and each arm diagnostics.csv weighted_auxiliary_gradient_norm')
        if (directory/'RESULTS.json').exists():
            require(read_json(directory/'RESULTS.json')==bundle,'existing final scores changed; preserve and review')
        else:
            atomic_json(directory/'RESULTS.json',bundle)
        for name,values in outputs.items():
            write_csv(directory/name,values)
        atomic_json(directory/'COMPLETE.json',dict(status='COMPLETE_ALL16_FIXED_FINAL_VAL',
            final_models_seal_sha256=sha(directory/'IDENTITY.json'),RESULTS_sha256=sha(directory/'RESULTS.json'),
            source=source_identity(),seconds=time.perf_counter()-start,checkpoint_selection='final_epoch20_all16',
            concept_ground_truth='TRAIN_L-derived class-level proxy',TEST_opened=False,optimizer_updates=0,
            output_sha256={name:sha(directory/name) for name in outputs}))


if __name__ == '__main__':
    main()

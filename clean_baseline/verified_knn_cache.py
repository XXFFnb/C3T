"""Reuse only a fully certified current clean cache; preserve legacy KNN values."""

import hashlib
import json

import numpy as np

from clean_baseline.audit_inputs import sha256
from clean_baseline.run_context import array_digest


def certified_cache_loader(context, root, pretrained_files):
    source=root/'clean_baseline/runs/stagea_seed0_execution'
    prior=json.loads((root/'SSCBM_CLEAN_STAGEA_SEED0_EXECUTION_PROVENANCE.json').read_text())
    manifest=json.loads((source/'knn_sources.json').read_text())
    receipt=prior['integration']['knn']
    assert sha256(source/'knn_provenance.npz')==receipt['file_sha256'], 'KNN NPZ hash differs'
    assert sha256(source/'knn_sources.json')==receipt['sources_file_sha256'], 'KNN sources hash differs'
    assert manifest['input_sha256']==context.sources['input_sha256'], 'Cache input manifest differs'
    assert all(sha256(root/name)==expected for name,expected in manifest['input_sha256'].items()), 'Cache input bytes differ'
    assert manifest['pretrained_weights']==context.state['pretrained_weights']
    assert all(sha256(pretrained_files[name])==entry['sha256'] for name,entry in manifest['pretrained_weights'].items())
    assert sha256(root/'data/cub_loader.py')==prior['input_hashes']['data/cub_loader.py'], 'KNN implementation differs'
    assert sha256(root/'clean_baseline/cub.py')==prior['source_hashes']['clean_baseline/cub.py'], 'Clean loader differs'
    assert receipt['exact_local_global_mapping'] and receipt['references_only_L'] and receipt['k']==3
    assert manifest['knn_preprocessing']=='legacy nearest_neighbors_resnet: Resize(256), CenterCrop(224), ToTensor, ImageNet Normalize; eval/no_grad'
    assert any(v['model']=='resnet50' and v['status']=='PASS' for v in prior['pretrained_verifications'])
    with np.load(source/'knn_provenance.npz',allow_pickle=False) as archive:
        required={'features','reference_features','distances','local_indices','reference_global_indices','global_indices','normalized_weights'}
        assert set(archive.files)==required, 'Missing or unknown cache arrays'
        arrays={name:archive[name].copy() for name in required}
    for name in required-{'normalized_weights'}:
        key=name+'_sha256'
        assert key in manifest and array_digest(arrays[name])==manifest[key], f'Array hash differs: {name}'
    distances=arrays['distances']; weights=1/(distances+1e-6)
    weights=weights/weights.sum(1,keepdims=True)
    assert np.array_equal(weights,arrays['normalized_weights']), 'Original inverse-distance normalization differs'
    assert arrays['features'].shape==(4796,1000) and arrays['local_indices'].shape==(4796,3)
    context.state['KNN_cache']=dict(status='HASHES_VERIFIED_AWAITING_DATASET_BINDING',source=str(source.relative_to(root)),
        npz_sha256=receipt['file_sha256'],manifest_sha256=receipt['sources_file_sha256'],
        source_run_id=receipt['run_id'],K=3,metric='cosine',distance_epsilon=1e-6,
        cache_inputs_rehashed=True,weights_preserved_exactly=True,cache_regenerated=False,
        old_GPU_failed_target_not_captured=True)

    def cached_neighbors(dataset,k=3):
        assert dataset.clean_training and k==3
        reference=np.asarray(dataset.labeled_global_indices,dtype=np.int64)
        assert np.array_equal(reference,arrays['reference_global_indices']), 'L membership changed'
        order=hashlib.sha256(json.dumps([r['img_path'] for r in dataset.data],ensure_ascii=False).encode()).hexdigest()
        assert order==manifest['train_image_order_sha256'], 'Training image order changed'
        assert array_digest(reference)==manifest['reference_membership_sha256']
        assert all(not np.any(row['attribute_label']) for i,row in enumerate(dataset.data) if not dataset.l_choice[i])
        context.record_fit(arrays['reference_features'])
        context.record_query(arrays['features'],distances,arrays['local_indices'])
        context.validate_neighbors(reference,arrays['global_indices'],np.array([dataset.l_choice[i] for i in range(len(dataset))]),k=3)
        context.sources.update(cache_source_run_id=receipt['run_id'],train_image_order_sha256=order,
                               reference_membership_sha256=array_digest(reference),knn_preprocessing=manifest['knn_preprocessing'])
        context.state['KNN_cache']['status']='PASS'
        return [dict(indices=local.copy(),weights=weight.copy()) for local,weight in zip(arrays['local_indices'],arrays['normalized_weights'])]
    return cached_neighbors

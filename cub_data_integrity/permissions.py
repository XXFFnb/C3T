"""Documentary/runtime-receipt scope vs unresolved upstream proxy provenance."""
import ast
from collections import Counter
from .common import (ROOT,ORIGIN,MAIN,TOP3,STAGEA_SHA,METHODS,identities,read,rows,sha,require,csv_write,write)

SOURCES = [
    'data/cub_loader.py','clean_baseline/cub.py','clean_baseline/sscbm.py','clean_baseline/stagea_seed0.py',
    'concept_consistent_reweight/data.py','concept_consistent_reweight/native.py','concept_consistent_reweight/audit.py',
    'c3t/method.py','c3t/train.py','c3t_finetune_seeds/train.py','multi_competitor_c3t/method.py',
    'multi_competitor_c3t/train.py','dino_sscbe/train.py','cem/cem/data/CUB200/data_processing.py']


def paths(info):
    return [ROOT/n for n in SOURCES]+[
        ROOT/'SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json',
        ROOT/'clean_baseline/evidence/input_provenance.json',ROOT/'clean_baseline/evidence/data_audit_details.json',
        ORIGIN/'concept_order.json',ORIGIN/'TRAIN_L_attribute_members.csv',ORIGIN/'TRAIN_L_attributes.npz',
        ORIGIN/'TRAIN_ONLY_PREFLIGHT.json',MAIN/'evaluation/checkpoint_identities.json',TOP3/'evaluation/checkpoint_identities.json',
        MAIN/'RUN.json',TOP3/'RUN.json']+[(ROOT/v['path']).parent/'training_audit.json' for v in info.values()]


def analyze(out,index,info):
    import numpy as np
    tree=ast.parse((ROOT/'data/cub_loader.py').read_text())
    constants={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in {'SELECTED_CONCEPTS','CONCEPT_SEMANTICS'}:
                    constants[target.id]=ast.literal_eval(node.value)
    selected=constants['SELECTED_CONCEPTS'];names=constants['CONCEPT_SEMANTICS']
    require(len(selected)==len(set(selected))==112,'112 unique original concept indices')
    order=read(ORIGIN/'concept_order.json');preflight=read(ORIGIN/'TRAIN_ONLY_PREFLIGHT.json')
    require(sha(ORIGIN/'concept_order.json')==preflight['concept_order_sha256'],'concept order SHA')
    for k,slot in enumerate(order['slots']):
        require(slot['native_slot']==k and slot['raw_attribute_index_zero_based']==selected[k]
            and slot['raw_attribute_id_one_based']==selected[k]+1 and slot['name']==names[selected[k]],'original semantic mapping')
    csv_write(out/'concept_proxy_columns.csv',order['slots'])
    stagea=read(ROOT/'SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json')
    old=read(ROOT/'clean_baseline/evidence/input_provenance.json')
    chosen=list(map(int,stagea['L_membership']))
    require(chosen==old['dataset']['chosen_global_indices'] and len(chosen)==600 and len(set(chosen))==600,'frozen permission membership')
    train=[r for r in index if r['split']=='TRAIN']
    count=Counter();first=[]
    for i,r in enumerate(train):
        if count[r['class_id']]<3:first.append(i);count[r['class_id']]+=1
    require(chosen==first,'historical first3 per class, not reselected')
    require({int(r['global_index']) for r in rows(ORIGIN/'TRAIN_L_attribute_members.csv')}==set(chosen),'legal member manifest')
    require({i for i,r in enumerate(train) if r['concept_L']}==set(chosen),'TRAIN manifest permissions')
    require(stagea['status']=='COMPLETE' and stagea['test_accessed'] is False
        and stagea['historical_checkpoint_loaded'] is False and stagea['final_checkpoint']['sha256']==STAGEA_SHA,'clean StageA provenance')
    require(sha(ORIGIN/'TRAIN_L_attributes.npz')==preflight['attributes_sha256'],'class attribute reference SHA')
    with np.load(ORIGIN/'TRAIN_L_attributes.npz',allow_pickle=False) as saved:
        states,reliable=saved['states'],saved['reliable']
    require(states.shape==reliable.shape==(200,112) and reliable.all() and np.isin(states,[0,1]).all(),'saved legal class states')
    expected_weights=600/(3*states.sum(0))-1
    require(np.allclose(expected_weights,stagea['BCE_element_weights'],atol=1e-12,rtol=0),'StageA BCE weights from L only')
    runtime=[]
    for key,v in sorted(info.items()):
        audit_path=(ROOT/v['path']).parent/'training_audit.json'
        require(sha(audit_path)==v['training_audit_sha256'],'training audit seal '+key)
        a=read(audit_path)
        require(a['epoch']==v['epoch']==20 and a['optimizer_updates']==v['optimizer_updates']==1500
            and a['initial_checkpoint_sha256']==STAGEA_SHA and a['checkpoint_sha256']==v['checkpoint_sha256'], 'endpoint identity '+key)
        require(a['TRAIN_U_concept_GT_used']==0 and a['VAL_opened'] is False and a['TEST_opened'] is False,'recorded concept access '+key)
        runtime.append(dict(endpoint=key,stagea_seed=0,finetune_seed=v['finetune_seed'],epoch=20,updates=1500,
            TRAIN_U_concept_GT_used=a['TRAIN_U_concept_GT_used'],VAL_opened=a['VAL_opened'],TEST_opened=a['TEST_opened'],
            physical_image_exposures=a['physical_image_exposures'],legal_L_BCE_exposures=a['legal_L_BCE_exposures'],
            initial_state_sha256=a['initial_state_sha256'],adapter_initial_sha256=a['adapter_initial_sha256'],
            schedule_sha256=a['schedule_sha256'],checkpoint_path=v['path'],checkpoint_sha256=v['checkpoint_sha256'],
            training_audit_sha256=sha(audit_path),checkpoint_bytes_rehashed_here=False))
    for seed in range(4):
        rr=[r for r in runtime if r['finetune_seed']==seed]
        for key in ('physical_image_exposures','legal_L_BCE_exposures','initial_state_sha256','adapter_initial_sha256','schedule_sha256'):
            require(len({str(r[key]) for r in rr})==1,'within-seed comparable training '+key)
    csv_write(out/'endpoint_permission_and_budget_audit.csv',runtime)
    details=read(ROOT/'clean_baseline/evidence/data_audit_details.json')
    # No raw TRAIN/VAL/TEST pickle, image attribute file or new class-proxy generation is run here.
    evidence=[
        dict(scope='current_StageA_L_permission',status='SUPPORTED_BY_SOURCE_AND_RECEIPTS',
            detail='CleanCUBDataset zeros U, maps KNN local->global, labeled-only BCE weights; CleanSSCBM intervention masked to L; StageA audit'),
        dict(scope='current_B_C_D_M_finetune',status='SUPPORTED_BY_SOURCE_AND_16_HASH_PINNED_RECEIPTS',
            detail='load_train indexes attribute_label only for authenticated L; U sentinels remain NaN; training receipts report no VAL/TEST reads'),
        dict(scope='C3T_class_states',status='SUPPORTED_BY_SAVED_TRAIN_L_PLAN',
            detail='3/class, finite binary unanimous reference; class reference and all 112 native columns hash-bound'),
        dict(scope='historical_legacy_training',status='KNOWN_PERMISSION_FAILURES_NOT_INHERITED_AS_CURRENT_WEIGHTS',
            detail='legacy unmasked GT intervention, local/global KNN bug and all-TRAIN GT imbalance; clean StageA initialized independently, not repaired old weights'),
        dict(scope='proxy_upstream_generation',status='UNRESOLVED',
            detail='Inherited 112-column class_attr_data_10 pickle; exact aggregation source split(s), binarization threshold and generation receipt unavailable'),
        dict(scope='fixed_112_selection',status='FIXED_INHERITED_MAPPING_ORIGIN_NOT_REESTABLISHED',
            detail='Loader credits original CBM selection; this audit verifies exact indices/names but not original feature-selection data scope'),
        dict(scope='TRAIN_VAL_class_proxy_identity',status='DOCUMENTED_IN_OLD_AUDIT_NOT_NEW_TEST_LABEL_ACCESS',
            detail=f"Old audit reports {details['train_val_class_vector_match_count']}/200 class vectors equal; equality cannot prove source direction or TRAIN-only generation"),
        dict(scope='external_pretraining_overlap',status='NOT_EXCLUDED',
            detail='No claim that ImageNet/DINO pretraining images or label-derived resources are disjoint from CUB')]
    csv_write(out/'concept_permission_findings.csv',evidence)
    result=dict(status='CURRENT_RUNTIME_PERMISSION_SUPPORTED_UPSTREAM_UNRESOLVED',legal_L_images=600,
        legal_U_images=4196,L_actual_fraction=600/4796,L_selection='first 3/class in frozen original TRAIN order; ceil(0.1*4796/200)=3',
        FT_seed_does_not_change_L=True,concepts=112,raw_concepts=312,concept_order_sha256=sha(ORIGIN/'concept_order.json'),
        reliable_class_concept_slots=int(reliable.sum()),legal_L_targets_sha256=preflight['legal_L_targets_sha256'],
        old_audit_TRAIN_VAL_class_vector_matches=details['train_val_class_vector_match_count'],
        source_only_generic_extractor='cem/cem/data/CUB200/data_processing.py extracts 312 image annotations before split; does not show class_attr_data_10 proxy transformation',
        upstream_binarization_threshold='UNKNOWN_NOT_INFERRED',upstream_aggregation_member_splits='UNKNOWN_NOT_EXCLUDED',
        TRAIN_only_proxy_generation_proven=False,raw_label_files_opened=False,
        no_new_TEST_attribute_read=True,no_new_supervision=True,
        stagea_access_audit=stagea['access_audit'],source_sha256={n:sha(ROOT/n) for n in SOURCES},findings=evidence)
    result.update(StageA_checkpoint_selection=stagea['checkpoint_selection'],StageA_scheduler_monitor=stagea['scheduler_monitor'],
                  StageA_VAL_metrics_were_observed_each_epoch=True,
                  StageA_VAL_was_not_an_unseen_development_resource=True)
    write(out/'CONCEPT_PERMISSION_AUDIT.json',result)
    return result

"""Lightweight saved-record audit, no image scan or checkpoint loading."""
import argparse
from pathlib import Path
from .common import ROOT,PACKAGE,DEFAULT,MAIN,TOP3,Boundary,setup,identities,protect_polarity,read,write,sha,require
from . import manifest,val_metrics,permissions,history
from .scan import PROTOCOL


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    args=parser.parse_args();out=setup(args.run_dir)
    info=identities()
    protected=protect_polarity()
    inputs=list(dict.fromkeys(manifest.paths()+val_metrics.paths()+permissions.paths(info)+history.paths()))
    protection_inputs=[ROOT/p for p in protected['small_seal_sha256']]
    with Boundary(out,'LIGHTWEIGHT_SAVED_RECORD_AUDIT',inputs+protection_inputs):
        before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
        write(out/'PROTOCOL.json',dict(version='cub-data-integrity-v1',
            methods=['B','C','D','M'],FT_seeds=[0,1,2,3],StageA_seeds=[0],fixed_epoch=20,
            val_partitions=['VAL1198','VAL1197_exclude_id3310_only'],metrics=['Overall','Macro_F1','Balanced'],
            normalization='all 200 classes; sample SD ddof=1; paired within same FT seed',
            image_screen=PROTOCOL,no_new_TEST_evaluation=True,no_new_supervision=True,
            no_raw_label_pickle_reads=True,no_GPU=True,old_polarity_analysis_frozen=True,
            no_threshold_or_model_choice_from_VAL=True),immutable=True)
        for base,sealname in [(MAIN,'FINAL_VAL_COMPLETE.json'),(TOP3,'VAL_COMPLETE.json')]:
            expected=read(base/sealname)['artifact_sha256']['checkpoint_identities.json']
            require(sha(base/'evaluation/checkpoint_identities.json')==expected,'checkpoint identity seal')
        index,identity_audit=manifest.build(out)
        tables=val_metrics.compute(out,[r for r in index if r['split']=='VAL'])
        permission=permissions.analyze(out,index,info)
        test=history.analyze(out)
        after={str(p.relative_to(ROOT)):sha(p) for p in inputs}
        require(before==after,'existing source/record bytes changed during audit')
        require(protect_polarity()==protected,'sealed held-out polarity files changed')
        write(out/'INPUT_SHA256.json',before)
        write(out/'FROZEN_POLARITY_PROTECTION.json',protected)
        fixed_names={'PROTOCOL.json','INPUT_SHA256.json','FROZEN_POLARITY_PROTECTION.json',
            'image_index.csv','recorded_byte_duplicates.csv','split_pair_coverage.csv','MANIFEST_AUDIT.json',
            'concept_proxy_columns.csv','endpoint_permission_and_budget_audit.csv','concept_permission_findings.csv',
            'CONCEPT_PERMISSION_AUDIT.json','VAL_METRICS_AUDIT.json','HISTORICAL_TEST_AUDIT.json',
            'historical_TEST_step4_experiments.csv','historical_TEST_metric_inventory.csv',
            'historical_TEST_fixed_reviews.csv','historical_TEST_influence_assessment.csv'}
        fixed_names.update(name+'.csv' for name in tables)
        outputs={name:sha(out/name) for name in sorted(fixed_names)}
        write(out/'PREPARED.json',dict(status='COMPLETE_LIGHTWEIGHT_RECORD_AUDIT_FULL_SCAN_PENDING',
            output_sha256=outputs,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in PACKAGE.glob('*.py')},
            old_inputs_unchanged=True,old_polarity_files_unchanged=True,no_new_inference=True,GPU_used=False,
            raw_TEST_dataset_or_prediction_opened=False,image_scan_run=False,
            checkpoints_rehashed=False,proxy_upstream_generation_proven=False,
            historic_step4_result_directories=test['step4_experiment_directories']))
        print('LIGHTWEIGHT_AUDIT_COMPLETE',out,flush=True)
        for r in tables['val_mean_sample_SD']:
            print(r['partition'],r['method'],*[f"{m}={100*r[m+'_mean']:.4f}±{100*r[m+'_sample_SD']:.4f}" for m in ('Overall','Macro_F1','Balanced')],flush=True)
        print('FULL_IMAGE_SCAN_NOT_RUN; historical TEST records only; upstream proxy provenance unresolved',flush=True)


if __name__=='__main__':main()

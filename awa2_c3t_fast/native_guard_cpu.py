"""CPU synthetic regression of the complete StageA native entry and its final audit.

Run each case in a fresh process because Python audit hooks persist until exit.
Only the device/input/model/approval fixtures are mocked; actual StageA main,
guard, numerical comparison, final protected-file read and publication execute.
No real image or pretrained model tensor is opened. These are never GPU PASSes.
"""
import argparse
import contextlib
import io
import os
import time
from pathlib import Path
from unittest.mock import patch
from .common import *


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('pass','final-audit-fail'), required=True)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU fixture requires hidden CUDA')
    out = PACKAGE/'checks'/('native_guard_'+args.case+'_'+str(time.time_ns()))
    out.mkdir(parents=True)
    configure_paths(out)
    from .guard import guard_for
    # Install the real permission boundary BEFORE numerical/library imports.
    with guard_for(out,'cpu_native_entry_fixture') as guard:
        run_case(args,out,guard)


def run_case(args,out,guard):
    import numpy as np
    import torch
    from .preflight import fixture,tiny_factory
    from . import stagea,lineage
    from awa2_c3t_generalization import stagea as original_stagea
    from awa2_c3t_generalization import stagea_model
    torch.set_num_threads(1)
    require(not torch.cuda.is_initialized(), 'CPU fixture initialized CUDA')
    rows,c,knn = fixture(out)
    c['stagea_concept_weights'] = np.ones(85,np.float32)
    before = protected_identity()
    actual_read = read_json
    audit_reads = []

    def read_for_entry(path):
        path = Path(path)
        if path==out/'SWITCH_APPROVAL.json':
            return dict(benchmark=str(out/'BENCHMARK_FIXTURE.json'))
        if path==out/'BENCHMARK_FIXTURE.json':
            return dict(settings=dict(num_workers=0,persistent_workers=True,pin_memory=True,
                prefetch_factor=2,diagnostic_every=100,checkpoint_every=500))
        if path==LIVE/'STAGEA_NATIVE_PASS.json':
            return dict(initial_state_sha256='CPU_SYNTHETIC_INIT_NOT_PRETRAINED')
        value = actual_read(path)  # Actual protected JSON read through real guard.
        if path==PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json':
            audit_reads.append(str(path))
            if args.case=='final-audit-fail':
                value=dict(value,protocol_sha256='deliberate_CPU_fixture_mismatch')
        return value

    def fake_model(*unused):
        model=stagea_model.construct_core(tiny_factory,np.ones(85,np.float32))
        return model,'CPU_SYNTHETIC_INIT_NOT_PRETRAINED'

    argv=['native_guard_cpu','--stage','native','--fresh-stagea','--device','cpu',
          '--num-workers','0','--run-dir',str(out)]
    capture=io.StringIO()
    entry_exited=[]
    @contextlib.contextmanager
    def entry_guard(*unused,**kwargs):
        # The real audit hook is already installed for this same synthetic run.
        yield guard
        guard.clean()
        entry_exited.append(True)
    with contextlib.ExitStack() as mocks:
        mocks.enter_context(patch('sys.argv',argv))
        mocks.enter_context(patch.object(stagea,'output_dir',return_value=out))
        mocks.enter_context(patch.object(stagea,'configure_paths',return_value=None))
        mocks.enter_context(patch.object(stagea,'cpu_gate',return_value=None))  # This fixture tests the entry's final audit, not itself.
        mocks.enter_context(patch('awa2_c3t_fast.guard.guard_for',side_effect=entry_guard))
        mocks.enter_context(patch.object(stagea,'read_json',side_effect=read_for_entry))
        mocks.enter_context(patch.object(stagea,'identity',return_value=dict(CPU_SYNTHETIC_FIXTURE=True)))
        mocks.enter_context(patch.object(stagea,'load_inputs',return_value=({},rows,c)))
        mocks.enter_context(patch.object(lineage,'switch_authorization',return_value='CPU_FIXTURE_NOT_APPROVAL'))
        mocks.enter_context(patch.object(lineage,'fresh_device',return_value=torch.device('cpu')))
        mocks.enter_context(patch.object(original_stagea,'load_knn',return_value=(knn,{})))
        mocks.enter_context(patch.object(stagea_model,'fresh_model',side_effect=fake_model))
        # Any accidentally introduced update is an immediate fixture failure.
        mocks.enter_context(patch.object(torch.optim.SGD,'step',side_effect=AssertionError('native optimizer.step')))
        with contextlib.redirect_stdout(capture):
            try:
                stagea.main()
            except RuntimeError as error:
                require(args.case=='final-audit-fail' and 'original files changed' in str(error),str(error))
            else:
                require(args.case=='pass','deliberate final audit mismatch did not stop native')
    require(len(audit_reads)==1, 'actual final protected snapshot was not read')
    passed=(out/'STAGEA_NATIVE_PASS.json').exists()
    require(bool(entry_exited)==passed,'PASS must wait for the entry guard exit')
    require(passed==(args.case=='pass'), 'PASS published before final audit completed')
    require(('AWA2_FAST_STAGEA_NATIVE_PASS' in capture.getvalue())==passed, 'premature success message')
    require((out/'BLOCKED.json').exists()==(args.case=='final-audit-fail'), 'failure must stay blocked')
    # Exercise the precise grant for all users of guard_for, including FT.
    from .guard import guard_for
    check=guard_for(out,'simulated_snapshot_boundary')
    check.log.mkdir(parents=True)
    snapshot=PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json'
    check.audit('open',(str(snapshot),'r',os.O_RDONLY))
    denied=0
    for path,mode,flags in ((snapshot,'w',os.O_WRONLY|os.O_TRUNC),
                           (snapshot.with_name('UNAPPROVED_METADATA.json'),'r',os.O_RDONLY),
                           (PREPARED/'VAL.csv','r',os.O_RDONLY),
                           (PREPARED/'TEST.csv','r',os.O_RDONLY),
                           (ROOT/'data/AwA2/predicate-matrix-binary.txt','r',os.O_RDONLY)):
        try:
            check.audit('open',(str(path),mode,flags))
        except PermissionError:
            denied+=1
        else:
            raise AssertionError('snapshot grant widened access: '+str(path))
    require(denied==5 and before==protected_identity() and not torch.cuda.is_initialized(),'fixture permission/provenance violation')
    atomic_json(out/'NATIVE_GUARD_CPU_REPORT.json',dict(status='PASS_CPU_SYNTHETIC_NATIVE_ENTRY',
        source=source_identity(),case=args.case,actual_final_snapshot_read=True,
        PASS_only_after_final_audit=True,exact_read_only_grant=True,simulated_forbidden_requests_denied=denied,
        real_images_read=0,pretrained_tensors_read=0,optimizer_updates=0,CUDA_initialized=False,
        formal_GPU_native_PASS=False,original_unchanged=True))
    print('AWA2_CPU_NATIVE_ENTRY_REGRESSION_PASS',args.case,out/'NATIVE_GUARD_CPU_REPORT.json')


if __name__=='__main__':
    main()

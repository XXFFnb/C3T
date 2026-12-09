"""Loader-only transition identities and full-state checkpoint rebinding."""
import copy
from ..common import *

HERE = Path(__file__).resolve().parent
SOURCE = PACKAGE/'runs/stagea_restart_throughput_v5_guardfix'
TARGET = PACKAGE/'runs/stagea_workers4_v6'
CPU_REPORT = HERE/'checks/CPU_REPORT.json'


def code_identity():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(HERE.glob('*.py'))}


def cpu_gate():
    from ..runtime import cpu_gate as core_gate
    core_gate()
    report=read_json(CPU_REPORT)
    require(report['status']=='PASS_CPU_LOADER_TRANSITION' and report['source']==code_identity()
            and report['core_source']==source_identity(), 'current loader-transition CPU PASS required')


def source_identity_checked(source):
    require(source.is_relative_to(PACKAGE/'runs'), 'source outside isolated runs')
    require(not (source/'BLOCKED.json').exists(), 'source has unresolved failure; do not migrate')
    require(not (source/'stagea/TRAINING_COMPLETE.json').exists(), 'source StageA100 already complete; reuse it')
    ident=read_json(source/'stagea/IDENTITY.json')
    require(ident['source']==source_identity() and ident['protected']==protected_identity(), 'live source/protocol changed')
    require(ident['stage']=='stagea' and ident['epochs']==100 and ident['updates']==46500
            and ident['batch_size']==64 and ident['drop_last'] and ident['settings']['num_workers']==2,
            'migration requires the approved2-worker StageA100')
    from ..runtime import native_gate,prepared_identity
    native_gate(source/'STAGEA_NATIVE_PASS.json',ident)
    require(ident['input_sha256']==prepared_identity(source), 'source TRAIN audit changed')
    return ident


def source_stopped(source,confirmed):
    require(confirmed, 'owner must explicitly confirm source stopped; program never stops it')
    pid=int(read_json(source/'runtime/IPC_PATH.json')['owner_pid'])
    proc=Path('/proc')/str(pid)
    require(not proc.exists(),f'source PID {pid} still exists; leave it untouched and migrate only after owner stops it')
    return pid


def transitioned_identity(old,workers,lineage):
    require(workers==4, 'this reviewed transition validates exactly4 target workers')
    value=copy.deepcopy(old)
    value['implementation']='awa2_c3t_fast_loader_transition_v1'
    value['settings']['num_workers']=workers
    value['loader_transition']=lineage
    # All scientific, data, initialization, environment and other loader settings
    # are copied exactly; actual changed workers are visible in the identity.
    return value


def write_rebound_checkpoint(path,payload,identity):
    """Only identity changes. Never reconstruct/reset optimizer, RNG or progress."""
    import torch
    state=dict(payload,identity=identity)
    temp=path.with_suffix('.pt.tmp')
    with temp.open('wb') as stream:
        torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
    atomic_json(path.with_suffix('.json'),dict(format=state['format'],sha256=sha(path),
        sampler=state['sampler'],optimizer_updates=state['progress']['updates'],identity=identity))
    atomic_json(path.parent/'latest.pt',dict(file=path.name,sha256=sha(path),format='ATOMIC_CHECKPOINT_POINTER_V1'))
    fd=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
    return path


def target_identity(out):
    cpu_gate()
    ident=read_json(out/'stagea/IDENTITY.json')
    lineage=ident['loader_transition']
    require(ident['source']==source_identity() and ident['protected']==protected_identity()
            and lineage['execution_source']==code_identity(), 'transition execution code or original inputs changed')
    require(lineage['CPU_report_sha256']==sha(CPU_REPORT), 'transition CPU proof changed')
    from ..runtime import prepared_identity
    require(ident['input_sha256']==prepared_identity(out), 'target TRAIN audit changed')
    require(ident['settings']['num_workers']==4 and ident['epochs']==100 and ident['updates']==46500,
            'target budget changed')
    return ident

"""TRAIN-only audit, with narrowly scoped local DataLoader IPC."""
import os
from pathlib import Path
import socket
import sys
from c3t_strong_teacher_kd.guard import Guard
from .common import ROOT, PACKAGE, ORIGINAL, PREPARED, LIVE, read_json


class TrainGuard(Guard):
    def audit(self, event, args):
        if event in ('socket.connect', 'socket.bind'):
            sock, address = args[:2]
            if (sock.family == socket.AF_UNIX and isinstance(address, (str, bytes))
                    and Path(os.fsdecode(address)).resolve().is_relative_to(self.out / 'runtime/tmp')):
                return  # Only PyTorch/multiprocessing local resource-sharing sockets.
            self.deny(event, args)
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() in ('val.csv', 'test.csv', 'predicate-matrix-binary.txt', 'predicate-matrix-continuous.txt'):
                self.deny(event, args)
            mode, flags = args[1:3]
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if not writing and path.suffix.lower() in ('.pt','.pth','.ckpt','.pkl','.csv','.npz','.npy'):
                if not (path in self.allowed or path.is_relative_to(self.out) or path.is_relative_to(ROOT/'.venv')):
                    self.deny(event, args)
        return super().audit(event, args)


def guard_for(out, stage, extra=(), stagea_run=None):
    from awa2_c3t_generalization.stagea_runtime import guard_for as old_guard
    previous = old_guard(out, stage)
    allowed = previous.allowed | {Path(x).resolve() for x in extra}
    allowed.update([LIVE/'RUN.json', LIVE/'environment.json', LIVE/'KNN_AUDIT.json', LIVE/'STAGEA_KNN.npz',
                    LIVE/'STAGEA_NATIVE_PASS.json', LIVE/'stagea/TRAINING_COMPLETE.json',
                    LIVE/'stagea/AwA2_stagea0_epoch100.pt', PACKAGE/'checks/CPU_REPORT.json',
                    PACKAGE/'ORIGINAL_PROTECTION_BEFORE.json'])  # Exact read-only audit snapshot; writes remain denied.
    allowed.add(ROOT/'rced/runs/seed0/teacher/assets/official_identity.json')
    allowed.update([LIVE/'stagea/batch_receipts.csv',LIVE/'stagea/TRAIN_schedule.npz'])
    if stagea_run is not None:
        from .lineage import safe_run
        selected = safe_run(stagea_run)
        allowed.update(selected/name for name in ('INPUTS_READY.json','TRAIN_file_stats.json','environment.json',
            'STAGEA_NATIVE_PASS.json','SWITCH_APPROVAL.json','stagea/TRAINING_COMPLETE.json','stagea/final_epoch100.pt'))
        plan = selected/'SWITCH_APPROVAL.json'
        if plan.exists():
            value = read_json(plan)
            for key in ('benchmark','baseline_source'):
                report = Path(value[key]).resolve()
                if report.is_relative_to(PACKAGE/'runs'):
                    allowed.add(report)
    own_plan = out/'SWITCH_APPROVAL.json'
    if own_plan.exists():
        value = read_json(own_plan)
        for key in ('benchmark','baseline_source'):
            report = Path(value[key]).resolve()
            if report.is_relative_to(PACKAGE/'runs'):
                allowed.add(report)
    return TrainGuard(out, stage, allowed, previous.final, previous.image_root)


def worker_spec(guard):
    return dict(out=str(guard.out), image_root=str(guard.image_root),
                images=[str(x) for x in sorted(guard.images)], allowed=[str(x) for x in sorted(guard.allowed)])


def install_worker_guard(spec, worker_id):
    g = TrainGuard(Path(spec['out']), 'worker'+str(worker_id), spec['allowed'], [], Path(spec['image_root']))
    g.images = {Path(x) for x in spec['images']}
    g.log.mkdir(parents=True, exist_ok=False)
    # Worker imports already happened during spawn unpickling; all actual dataset
    # access starts only after this initializer. No optional SDK subprocess here.
    sys.addaudithook(g.audit)
    g.log_line('ENTRY.jsonl', dict(worker_id=worker_id, TRAIN_only=True, AF_UNIX_private_tmp_only=True))


def permission_tests(out):
    g = guard_for(out, 'simulated_denials')
    g.log.mkdir(parents=True, exist_ok=False)
    forbidden = [PREPARED/'VAL.csv', PREPARED/'TEST.csv',
                 ROOT/'data/AwA2/Animals_with_Attributes2/predicate-matrix-binary.txt',
                 ROOT/'checkpoints/unapproved.pt']
    for path in forbidden:
        try:
            g.audit('open', (str(path), 'r', 0))
        except PermissionError:
            continue
        raise AssertionError('permission check accepted '+str(path))
    return len(forbidden)

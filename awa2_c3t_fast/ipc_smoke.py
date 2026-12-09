"""CPU-only deep-run-path AF_UNIX and real Tensor FD transport regression."""
import argparse
import os
from pathlib import Path
import time
from .common import PACKAGE,atomic_json,configure_paths,protected_identity,require,source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=PACKAGE/'checks'/'ipc_regression_deep'/
        ('run_name_long_enough_to_exceed_unix_socket_limit_'*2)/str(time.time_ns()))
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','IPC smoke requires CUDA_VISIBLE_DEVICES empty')
    out = args.out.resolve()
    require(out.is_relative_to(PACKAGE/'checks'),'IPC fixtures must remain in isolated checks')
    out.mkdir(parents=True,exist_ok=False)
    # Explicitly exercise a path much longer than benchmark's failed run path.
    long_endpoint = out/'runtime/tmp/pymp-xxxxxxxx/listener-xxxxxxxx'
    require(len(os.fsencode(str(long_endpoint)))>=108,'regression needs an actually overlong run path')
    before = protected_identity()
    alias = configure_paths(out)
    from .guard import guard_for,worker_spec
    with guard_for(out,'cpu_deep_path_tensor_ipc') as guard:
        from multiprocessing.connection import Listener
        import torch
        from torch.utils.data import DataLoader
        from .data import IPCTensorFixture,worker_init
        require(not torch.cuda.is_initialized(),'CPU IPC regression initialized CUDA')
        torch.set_num_threads(1)
        with Listener(family='AF_UNIX') as listener:
            address = listener.address
            require(len(os.fsencode(address))<100,'actual Listener address is still too long')
            require(Path(address).resolve().is_relative_to(out/'runtime/tmp'),'socket escaped guarded run')
        data = IPCTensorFixture()
        data.guard_spec = worker_spec(guard)
        loader = DataLoader(data,batch_size=2,shuffle=False,num_workers=2,
            persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=2,
            pin_memory=False,worker_init_fn=worker_init,timeout=30,
            generator=torch.Generator().manual_seed(17))
        addresses,seen = [],[]
        for epoch in range(2):
            for indices,tensors,worker_dirs in loader:
                for index,tensor,directory in zip(indices.tolist(),tensors,worker_dirs):
                    torch.testing.assert_close(tensor,torch.arange(128,dtype=torch.float32)+index,atol=0,rtol=0)
                    require(Path(directory).resolve().is_relative_to(out/'runtime/tmp'),'worker IPC outside guarded run')
                    require(len(os.fsencode(str(Path(directory)/'listener-xxxxxxxx')))<100,'worker cached a long temp path')
                    addresses.append(directory)
                    seen.append(index)
        del loader
        require(seen==list(range(8))*2,'persistent-worker transport lost/changed samples')
        import socket
        from types import SimpleNamespace
        simulated = guard_for(out,'simulated_IPC_boundary')
        simulated.log.mkdir(parents=True,exist_ok=False)
        for family,bad_address in ((socket.AF_UNIX,'/tmp/not-this-run/listener'),
                                   (socket.AF_INET,('127.0.0.1',9))):
            try:
                simulated.audit('socket.connect',(SimpleNamespace(family=family),bad_address))
            except PermissionError:
                pass
            else:
                raise AssertionError('short IPC alias widened socket access')
        require(not guard.events and not torch.cuda.is_initialized(),'permission violation or GPU initialization')
        require(before==protected_identity(),'original pinned files changed')
        report = dict(status='PASS_CPU_DEEP_PATH_TENSOR_IPC',source=source_identity(),
            original_endpoint_bytes=len(os.fsencode(str(long_endpoint))),actual_listener_bytes=len(os.fsencode(address)),
            logical_alias=str(alias),resolved_target=str(alias.resolve()),worker_dirs=sorted(set(addresses)),
            persistent_spawn_workers=2,epochs=2,tensor_samples_received=len(seen),
            unrelated_AF_UNIX_and_INET_requests_denied=True,
            original_guard_unchanged=True,denied_actual_accesses=0,CUDA_initialized=False,
            optimizer_updates=0,real_images_read=0,model_tensors_read=0)
        atomic_json(out/'IPC_REPORT.json',report)
        print('AWA2_DEEP_PATH_TENSOR_IPC_PASS',out/'IPC_REPORT.json',flush=True)


if __name__=='__main__':
    main()

"""Owner-only four-worker TRAIN tensor transport check: no models, optimizers, or CUDA work."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
import random
import tempfile

from .common import (settings, Guard, initialize, train_inputs, require, sha, json_new, fail)


def execute(p, c, out, guard):
    import numpy as np
    import torch
    from multiprocessing.util import get_temp_dir
    from torch.utils.data import DataLoader
    from clean_baseline.stagea_seed0 import IndexedDataset
    from concept_consistent_reweight.audit import array_sha
    from .stagea import dataset_and_config

    report = out / "IPC_TRANSPORT_PASS.json"
    require(not report.exists(), "IPC pass already exists; do not overwrite")
    rows, labels, legal, targets, _ = train_inputs(p, c, out, guard)
    ds, _, _, _ = dataset_and_config(p, c, rows, legal, targets)
    # A separate process, separate from formal training. Do not seed/query CUDA.
    random.seed(1)
    np.random.seed(1)
    torch.random.default_generator.manual_seed(1)
    torch.set_num_threads(4)
    require(torch.multiprocessing.get_sharing_strategy() == "file_descriptor",
            "unexpected sharing strategy; do not silently change tensor transport")

    connected = []
    def record_connect(event, args):
        if event == "socket.connect" and len(args) > 1 and isinstance(args[1], str):
            connected.append(args[1])
    sys.addaudithook(record_connect)
    loader = DataLoader(IndexedDataset(ds), batch_size=64, shuffle=True, drop_last=True,
                        num_workers=4, timeout=30)
    iterator = None
    receipts, worker_pids = [], []
    try:
        iterator = iter(loader)
        # Inspected against the project's installed PyTorch DataLoader source.
        worker_pids = [worker.pid for worker in iterator._workers]
        require(len(worker_pids) == len(set(worker_pids)) == 4, "not four separate worker processes")
        for step in range(1, 5):
            raw = next(iterator)
            require(len(raw) == 7 and raw[0].shape == (64, 3, 299, 299), "invalid transported TRAIN batch")
            require(all(not value.is_cuda and not value.requires_grad and torch.isfinite(value).all()
                        for value in raw), "non-CPU/nonfinite/autograd transport payload")
            indices = raw[6].numpy()
            require(len(np.unique(indices)) == 64 and ((indices >= 0) & (indices < 4796)).all(),
                    "TRAIN global-index transport changed")
            np.testing.assert_array_equal(raw[1].numpy(), labels[indices])
            np.testing.assert_array_equal(raw[3].numpy(), legal[indices])
            require(not torch.count_nonzero(raw[2][~raw[3]]), "U concept GT escaped sanitization")
            receipts.append(dict(step=step, images=64, indices_sha256=array_sha(indices),
                                 legal_L_images=int(raw[3].sum())))
    finally:
        if iterator is not None:
            iterator._shutdown_workers()
        del iterator, loader

    addresses = sorted(set(connected))
    require(len(addresses) >= 4, "four worker FD-sharing socket endpoints were not observed")
    for address in addresses:
        require(address.startswith("/") and Path(address).resolve().is_relative_to(out / ".cache/tmp")
                and len(os.fsencode(address)) <= 96, "socket endpoint escaped the short run-cache alias")
    require(Path(tempfile.gettempdir()).resolve() == (out / ".cache/tmp").resolve(),
            "tempfile path is not the isolated run cache")
    guard.clean()
    json_new(report, dict(status="PASS_4_WORKER_TRAIN_TRANSPORT_NO_MODEL",
        RUN_sha256=sha(out / "RUN.json"), check_script_sha256=sha(Path(__file__).resolve()),
        num_workers=4, successful_batches=4, images=256, worker_pids=worker_pids,
        sharing_strategy="file_descriptor", transport_timeout_seconds=30,
        TMPDIR=os.environ["TMPDIR"], tempfile_tempdir=tempfile.gettempdir(),
        multiprocessing_tempdir=get_temp_dir(), resolved_physical_tmp=str((out / ".cache/tmp").resolve()),
        connected_socket_addresses=addresses, receipts=receipts, optimizer_updates=0,
        model_loaded=False, explicit_CUDA_operations=False, VAL_opened=False, TEST_opened=False,
        actual_formal_training_loader_unchanged=True,
        interpretation="TRAIN transport only; not a model, loss, gradient, or performance validation"))
    print("IPC_TRANSPORT_PASS workers=4 batches=4 optimizer_updates=0 no model/VAL/TEST", report, flush=True)


def main():
    p, c, out = settings()
    guard = Guard(p, c, out)
    try:
        initialize(p, c, out, guard)
        execute(p, c, out, guard)
    except BaseException as error:
        fail(out, "ipc_transport", error)
        raise


if __name__ == "__main__":
    main()

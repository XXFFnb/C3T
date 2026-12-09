# AF_UNIX path length fix

The v2.1 benchmark run exposed a missed regression: `TMPDIR` was the full
`.../awa2_c3t_fast/runs/bench_restart_v2/runtime/tmp` path. CPython appends
`pymp-*` and `listener-*`, exceeding Linux's pathname socket address budget.
Its background Tensor queue feeder reports errors while DataLoader waits.
This is a failed benchmark, not normal progress; it provides no timing result.

The correction changes only runtime IPC plumbing in this independent package:

- Create a unique, atomically created `/tmp/a2f-<uid>-<random>` symlink to the
  new run's actual `runtime/tmp` directory, before the import/data guard starts.
- Keep that lexical short pathname in both `TMPDIR` and `tempfile.tempdir`.
  Spawn workers inherit it. Verify the expected endpoint fits within100 bytes.
- Preserve the existing guard: it resolves the socket path and still requires
  the real target inside this run's `runtime/tmp`. No general `/tmp`, network,
  VAL/TEST or checkpoint access exception is introduced.
- Remove only the alias at process finalization, after CPython's IPC cleanup.
  Do not delete the run's temporary directory or unrelated `/tmp` objects.
- Fail if a CLI has already cached an unrelated multiprocessing temporary path;
  require a fresh CLI rather than mutating a live resource-sharing server.
- Multiprocess loaders have a60-second wait timeout so a transport failure
  cannot wait indefinitely. Single-worker-free operation has no such timeout.

`ipc_smoke` runs in a deliberately overlong output directory, opens a real
AF_UNIX listener under the audit guard, and transfers CPU Tensor file descriptors
through two persistent spawn workers for two epochs. It checks content/order,
actual short addresses, guarded resolved targets, no CUDA and no real images or
pretrained tensors. This complements the full CPU numerical/resume suite.
The previous shallow CPU fixture did not cover the production path depth.

Source/file identities and numerical preflight must be refreshed after the code
fix. Preserve the failed benchmark directory and rerun in a new directory; do
not reuse its partial artifacts. No GPU test is executed by Codex.

Linux's address constraint is described in [unix(7)](https://man7.org/linux/man-pages/man7/unix.7.html).
The short alias changes transport path spelling only; training data, random
augmentation keys, FP32 computation, losses, optimizer and budget are unchanged.

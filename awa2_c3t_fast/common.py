"""Small immutable identities; no numerical imports or process inspection."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'awa2_c3t_generalization'
LIVE = ORIGINAL / 'runs/v2_stagea0'
PREPARED = ORIGINAL / 'prepared/closedset_v2'


def require(ok, message):
    if not ok:
        raise RuntimeError('AWA2_FAST_STOP: ' + message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def protected_identity():
    """Small files only: never scan live logs/caches or read its checkpoint."""
    run = read_json(LIVE / 'RUN.json')
    for name, expected in run['source_sha256'].items():
        require(sha(ROOT / name) == expected, 'original pinned file changed: ' + name)
    return dict(source=run['source_sha256'], run_sha256=sha(LIVE / 'RUN.json'),
                data_PASS_sha256=sha(PREPARED / 'MANIFEST_COMPLETE.json'),
                protocol_sha256=sha(ORIGINAL / 'protocol_v2.json'))


def source_identity():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(PACKAGE.glob('*.py'))}


def owner_gate():
    require((LIVE / 'stagea/TRAINING_COMPLETE.json').is_file(),
            'original StageA is not complete; leave it untouched and wait. No new GPU/real-data work.')
    done = read_json(LIVE / 'stagea/TRAINING_COMPLETE.json')
    require(done['completed_epoch'] == 100 and done['optimizer_updates'] == 46500,
            'original StageA100 completion receipt invalid')
    protected_identity()
    return done


def output_dir(value):
    out = Path(value).resolve()
    require(out.is_relative_to(PACKAGE / 'runs'), 'outputs must be under awa2_c3t_fast/runs')
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/'BLOCKED.json').exists(), 'core-check failure blocked this run; review BLOCKED.json, never force resume')
    return out


def _cleanup_ipc_alias(alias, target):
    # Only unlink our own alias, after multiprocessing's socket cleanup. Never
    # delete its target or widen the guard to arbitrary /tmp filesystem writes.
    alias, target = Path(alias), Path(target)
    if alias.is_symlink() and alias.resolve()==target:
        alias.unlink()


def configure_paths(out):
    # Socket addresses must remain short even when the run directory is deep.
    # The short /tmp symlink resolves into this run, so the existing audit guard
    # still admits only actual files/sockets inside out/runtime/tmp.
    import tempfile
    import secrets
    from multiprocessing import process, util
    out = Path(out).resolve()
    temp = out / 'runtime/tmp'
    temp.mkdir(mode=0o700, parents=True, exist_ok=True)
    cached = process.current_process()._config.get('tempdir')
    if cached:
        require(Path(cached).resolve().is_relative_to(temp)
                and len(os.fsencode(str(Path(cached)/'listener-xxxxxxxx'))) < 100,
                'multiprocessing temp directory already initialized elsewhere; use a fresh CLI process')
    alias = None
    for _ in range(8):
        candidate = Path('/tmp')/f'a2f-{os.getuid()}-{secrets.token_hex(8)}'
        try:
            candidate.symlink_to(temp, target_is_directory=True)
            alias = candidate
            break
        except FileExistsError:
            continue
    require(alias is not None, 'cannot allocate an exclusive short IPC alias')
    expected_endpoint = alias/'pymp-xxxxxxxx'/'listener-xxxxxxxx'
    require(len(os.fsencode(str(expected_endpoint))) < 100, 'short IPC address budget exceeded')
    os.environ['TMPDIR'] = str(alias)
    tempfile.tempdir = str(alias)  # Do NOT resolve: bind() uses the lexical pathname.
    # CPython removes pymp-* directories at priority -100. Unlink alias afterwards.
    util.Finalize(None, _cleanup_ipc_alias, args=(str(alias), str(temp)), exitpriority=-101)
    atomic_json(out/'runtime/IPC_PATH.json',dict(alias=str(alias),resolved_target=str(temp),
        expected_endpoint_bytes=len(os.fsencode(str(expected_endpoint))),
        alias_is_not_a_general_tmp_write_exception=True,owner_pid=os.getpid()))
    os.environ['MPLCONFIGDIR'] = str(out / 'runtime/matplotlib')
    return alias


def owner_device(name, out, stagea_run=None):
    if stagea_run is None:
        owner_gate()  # Default remains protected, no general bypass switch.
    else:
        from .lineage import completed_stagea
        completed_stagea(stagea_run)
    from awa2_c3t_generalization.stagea_runtime import owner_device as original_device
    return original_device(name, out)

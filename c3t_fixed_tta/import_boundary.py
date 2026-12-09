"""Standard-library-only audited entry; isolate two optional import-time probes.

No model/library source is edited. Popen, system calls and network requests remain
forbidden. The two exact library probes receive their own documented OSError
fallback BEFORE any Popen is attempted. Actual NumPy assertions are not replaced.
"""
import ast
import errno
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "c3t_fixed_tta/runs/fixed_5_members_val_import_repair1"
LEGACY_OUTPUT = ROOT / "c3t_fixed_tta/runs/fixed_5_members_val"
REVISION = "audited-optional-import-probes-v1"
_ACTIVE = None


def require(value, message):
    if not value:
        raise RuntimeError("TTA_IMPORT_BOUNDARY_STOP: " + message)


def file_identity(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return dict(path=str(path), sha256=h.hexdigest(), bytes=path.stat().st_size)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def current():
    require(_ACTIVE is not None, "use python -B -m c3t_fixed_tta.run; imports must stay audited")
    return _ACTIVE


def _request(event, args):
    if event == "subprocess.Popen":
        return dict(executable=str(args[0]), argv=args[1] if isinstance(args[1], (str, list, tuple)) else str(args[1]),
                    cwd=None if len(args) < 3 or args[2] is None else str(args[2]), environment="OMITTED")
    if event == "open":
        return dict(path=str(args[0]), mode=str(args[1]) if len(args) > 1 else None)
    return dict(operation=event, target=str(args[1] if event == "socket.connect" and len(args) > 1 else args[0])[:1200])


def _package_file(package, relative):
    # PathFinder locates the root without importing NumPy, SciPy or Matplotlib.
    spec = importlib.machinery.PathFinder.find_spec(package, sys.path)
    require(spec is not None and spec.submodule_search_locations, "missing real SDK dependency: " + package)
    path = (Path(next(iter(spec.submodule_search_locations))) / relative).resolve()
    require(path.is_file(), "missing SDK source: " + str(path))
    return path


def _function(path, name):
    functions = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(n, ast.FunctionDef) and n.name == name]
    require(len(functions) == 1, "unexpected SDK function: " + name)
    node = functions[0]
    if (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)):
        node.body = node.body[1:]
    node.decorator_list = []
    return node


def _verify_probe_fallbacks(numpy_path, font_path):
    actual = _function(numpy_path, "check_support_sve")
    expected = ast.parse("""def check_support_sve():
    import subprocess
    cmd = 'lscpu'
    try:
        output = subprocess.run(cmd, capture_output=True, text=True)
        return 'sve' in output.stdout
    except OSError:
        return False
""").body[0]
    require(ast.dump(actual, include_attributes=False) == ast.dump(expected, include_attributes=False),
            "NumPy optional SVE probe/fallback changed; no generic interception allowed")
    font = _function(font_path, "_get_fontconfig_fonts")
    tries = [n for n in font.body if isinstance(n, ast.Try)]
    require(len(tries) == 1 and len(tries[0].handlers) == 1, "Matplotlib probe structure changed")
    handler = tries[0].handlers[0]
    expected_type = ast.parse("(OSError, subprocess.CalledProcessError)", mode="eval").body
    require(ast.dump(handler.type, include_attributes=False) == ast.dump(expected_type, include_attributes=False)
            and len(handler.body) == 1 and isinstance(handler.body[0], ast.Return)
            and isinstance(handler.body[0].value, ast.List) and not handler.body[0].value.elts,
            "Matplotlib no longer has the original empty-list OSError fallback")
    calls = [n for n in ast.walk(tries[0]) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
             and n.func.value.id == "subprocess" and n.func.attr == "check_output"]
    commands = [ast.literal_eval(n.args[0]) for n in calls]
    require(len(commands) == 2 and ["fc-list", "--help"] in commands
            and all(isinstance(c, list) and len(c) == 2 and c[0] == "fc-list" for c in commands)
            and any(c[1].startswith("--format=%{file}") for c in commands), "unknown Matplotlib external probe")


class AuditedImports:
    def __init__(self, stage):
        self.stage = stage
        self.output = OUTPUT
        self.directory = OUTPUT / "import_audits" / (stage + "_" + str(time.time_ns()))
        self.allowed, self.images = set(), set()
        self.denials, self.isolated_probes = [], []
        self.identity = None

    def _append(self, name, value):
        with (self.directory / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
            stream.flush()

    def deny(self, event, args):
        record = dict(event=event, request=_request(event, args), stage=self.stage,
                      stack=[dict(path=f.filename, line=f.lineno, function=f.name)
                             for f in traceback.extract_stack(limit=128)], request_blocked=True)
        self.denials.append(record)
        self._append("access_denials.jsonl", record)
        raise PermissionError("TTA audited entry blocked: " + event + " " + str(record["request"]))

    def audit(self, event, args):
        if event in ("subprocess.Popen", "os.system", "socket.connect", "urllib.Request"):
            self.deny(event, args)
        if event != "open" or not args or isinstance(args[0], int):
            return
        try:
            path = Path(os.fsdecode(args[0])).resolve()
        except (TypeError, ValueError):
            return
        mode, flags = args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if writing:
            if not path.is_relative_to(OUTPUT):
                self.deny(event, args)
            return
        if path.name.lower() in {"test.pkl", "test.npy", "test.npz", "test.csv"}:
            self.deny(event, args)
        if path.is_relative_to(ROOT):
            code = path.suffix in {".py", ".pyc", ".pyi"}
            sdk = path.is_relative_to(ROOT / ".venv")
            if not (code or sdk or path in self.allowed or path in self.images or path.is_relative_to(OUTPUT)):
                self.deny(event, args)

    def register_input(self, path):
        # Called only after Inputs.path has checked its existing explicit allowlist.
        self.allowed.add(Path(path).resolve())

    def register_images(self, images):
        require(self.stage in ("check", "evaluate"), "metadata preflight cannot open raw images")
        self.images.update(Path(p).resolve() for p in images)

    def _isolate(self, name, caller, source):
        record = dict(probe=name, action="prevented_before_Popen; raise original-library OSError fallback",
            subprocess_started=False, fallback=False if name == "numpy.testing/SVE" else [],
            caller=dict(module=caller.f_globals.get("__name__"), function=caller.f_code.co_name,
                        path=caller.f_code.co_filename, line=caller.f_lineno), SDK_source=source,
            stack=[dict(path=f.filename, line=f.lineno, function=f.name) for f in traceback.extract_stack(limit=128)])
        self.isolated_probes.append(record)
        self._append("isolated_optional_probes.jsonl", record)
        raise OSError(errno.ENOSYS, "optional non-inference dependency probe disabled by audited TTA import scope")

    def __enter__(self):
        global _ACTIVE
        require(_ACTIVE is None, "nested/reused import boundary is forbidden")
        require(not any(n in sys.modules for n in ("numpy.testing", "matplotlib.font_manager")),
                "optional dependencies were loaded before audit; use a fresh owner CLI process")
        self.directory.mkdir(parents=True, exist_ok=False)
        for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                               ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
            path = OUTPUT / ".cache" / name
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)
        os.environ["XFORMERS_DISABLED"] = "1"
        sys.path.insert(0, str(ROOT / "cem"))
        sys.addaudithook(self.audit)  # Installed before common/NumPy/old model definitions are imported.
        _ACTIVE = self
        import subprocess
        self.subprocess = subprocess
        self.original_popen, self.original_run, self.original_output = subprocess.Popen, subprocess.run, subprocess.check_output
        self.numpy_path = _package_file("numpy", "testing/_private/utils.py")
        self.font_path = _package_file("matplotlib", "font_manager.py")
        _verify_probe_fallbacks(self.numpy_path, self.font_path)
        self.identity = dict(revision=REVISION, numpy_testing_source=file_identity(self.numpy_path),
            matplotlib_font_manager_source=file_identity(self.font_path),
            policy="exact argv + SDK path + module/function + fallback AST; no process permissions added",
            Popen_patched=False, Guard_disabled=False)

        def run(*args, **kwargs):
            caller = sys._getframe(1)
            if (len(args) == 1 and isinstance(args[0], str) and args[0] == "lscpu" and kwargs == dict(capture_output=True, text=True)
                and caller.f_globals.get("__name__") == "numpy.testing._private.utils"
                and caller.f_code.co_name == "check_support_sve"
                and Path(caller.f_code.co_filename).resolve() == self.numpy_path):
                self._isolate("numpy.testing/SVE", caller, self.identity["numpy_testing_source"])
            return self.original_run(*args, **kwargs)  # Every actual child still reaches the unconditional Guard.

        def check_output(*args, **kwargs):
            caller = sys._getframe(1)
            if (len(args) == 1 and args[0] == ["fc-list", "--help"] and not kwargs
                and caller.f_globals.get("__name__") == "matplotlib.font_manager"
                and caller.f_code.co_name == "_get_fontconfig_fonts"
                and Path(caller.f_code.co_filename).resolve() == self.font_path):
                self._isolate("matplotlib/fontconfig", caller, self.identity["matplotlib_font_manager_source"])
            return self.original_output(*args, **kwargs)

        self.run_wrapper, self.output_wrapper = run, check_output
        subprocess.run, subprocess.check_output = run, check_output
        write_json(self.directory / "IMPORT_BOUNDARY_START.json", self.identity)
        return self

    def assert_clean(self):
        require(not self.denials, "access denial recorded; see " + str(self.directory / "access_denials.jsonl"))
        require(self.subprocess.Popen is self.original_popen and self.subprocess.run is self.run_wrapper
                and self.subprocess.check_output is self.output_wrapper, "import boundary APIs changed unexpectedly")
        require(file_identity(self.numpy_path) == self.identity["numpy_testing_source"]
                and file_identity(self.font_path) == self.identity["matplotlib_font_manager_source"],
                "SDK probe implementation changed during the audited run")

    def receipt(self, label):
        self.assert_clean()
        path = self.directory / (label + ".json")
        write_json(path, dict(status="PASS_AUDITED_SCOPE", identity=self.identity, stage=self.stage,
            output=str(OUTPUT), isolated_optional_probes=self.isolated_probes, denied_requests=self.denials,
            Popen_original_and_always_blocked=True, models_or_metrics_not_certified_by_this_receipt=True))
        return dict(path=path.relative_to(OUTPUT).as_posix(), sha256=file_identity(path)["sha256"])

    def failure(self, error):
        path = self.directory / ("STOP_" + str(time.time_ns()) + ".json")
        write_json(path, dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
            identity=self.identity, denied_requests=self.denials, isolated_optional_probes=self.isolated_probes,
            no_automatic_PERMISSION_or_protocol_change=True))

    def __exit__(self, exc_type, error, tb):
        try:
            if error is None:
                self.assert_clean()
            else:
                self.failure(error)
        finally:
            self.subprocess.run = self.original_run
            self.subprocess.check_output = self.original_output
        # The audit hook is NEVER removed/deactivated. No further model work occurs after this scope.
        return False

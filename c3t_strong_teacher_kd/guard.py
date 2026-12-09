"""Standard-library entry guard, installed before importing numerical/model libraries."""
import errno
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


class Guard:
    def __init__(self, output, stage, allowed, final, image_root):
        self.out, self.stage, self.phase = output, stage, "TRAIN_ONLY"
        self.allowed = {Path(p).resolve() for p in allowed}
        self.final = {Path(p).resolve() for p in final}
        self.image_root, self.images = image_root.resolve(), set()
        self.events, self.probes = [], []
        self.log = output / "access_audits" / (stage + "_" + str(time.time_ns()))

    def log_line(self, name, value):
        with (self.log / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")

    def deny(self, event, args):
        request = dict(executable=str(args[0]), argv=args[1], environment="OMITTED") if event == "subprocess.Popen" else repr(args)[:1600]
        value = dict(event=event, request=request, stage=self.stage,
                     stack=[dict(path=f.filename, line=f.lineno, function=f.name)
                            for f in traceback.extract_stack(limit=48)])
        self.events.append(value)
        self.log_line("DENIALS.jsonl", value)
        raise PermissionError("STRONG_KD_ACCESS_STOP: " + event + " " + str(value["request"]))

    def audit(self, event, args):
        if event in {"subprocess.Popen", "os.system", "socket.connect", "socket.getaddrinfo", "urllib.Request"}:
            self.deny(event, args)
        if event in {"os.remove", "os.rmdir", "os.mkdir", "os.rename"}:
            candidates = args[:2] if event == "os.rename" else args[:1]
            for item in candidates:
                if isinstance(item, (str, bytes, os.PathLike)) and not Path(os.fsdecode(item)).resolve().is_relative_to(self.out):
                    self.deny(event, args)
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if writing:
            if path != Path(os.devnull) and not path.is_relative_to(self.out):
                self.deny(event, args)
            return
        if path.name.lower() in {"test.pkl", "test.npz", "test.npy", "test.csv"}:
            self.deny(event, args)
        if path.is_relative_to(self.out):
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images:
                self.deny(event, args)
            return
        if path in self.final:
            if self.phase != "EVALUATION_ONLY":
                self.deny(event, args)
            return
        if path in self.allowed:
            return
        if path.is_relative_to(ROOT):
            if path.is_relative_to(ROOT / ".venv") or path.suffix.lower() in {".py", ".pyc", ".pyi", ".so"}:
                return
            self.deny(event, args)

    def __enter__(self):
        if any(name in sys.modules for name in ("numpy.testing", "matplotlib.font_manager")):
            raise RuntimeError("Use a fresh owner CLI process; dependencies must not be preloaded outside audit")
        self.log.mkdir(parents=True, exist_ok=False)
        sys.addaudithook(self.audit)
        # Reuse the independently reviewed, standard-library-only SDK fallback verifier.
        from c3t_fixed_tta.import_boundary import _package_file, _verify_probe_fallbacks, file_identity
        import subprocess
        self.subprocess = subprocess
        self.popen, self.original_run, self.original_output = subprocess.Popen, subprocess.run, subprocess.check_output
        numpy_path = _package_file("numpy", "testing/_private/utils.py")
        font_path = _package_file("matplotlib", "font_manager.py")
        _verify_probe_fallbacks(numpy_path, font_path)
        self.sdk = dict(numpy=file_identity(numpy_path), matplotlib=file_identity(font_path))

        def isolate(name, caller):
            self.probes.append(dict(probe=name, subprocess_started=False, action="original_library_OSError_fallback",
                path=caller.f_code.co_filename, function=caller.f_code.co_name))
            self.log_line("OPTIONAL_IMPORT_PROBES.jsonl", self.probes[-1])
            raise OSError(errno.ENOSYS, "optional SDK probe isolated before Popen by audited KD entry")

        def run(*args, **kwargs):
            caller = sys._getframe(1)
            if (args == ("lscpu",) and kwargs == dict(capture_output=True, text=True)
                    and caller.f_globals.get("__name__") == "numpy.testing._private.utils"
                    and caller.f_code.co_name == "check_support_sve"
                    and Path(caller.f_code.co_filename).resolve() == numpy_path):
                isolate("numpy.testing/SVE", caller)
            return self.original_run(*args, **kwargs)

        def output(*args, **kwargs):
            caller = sys._getframe(1)
            if (len(args) == 1 and args[0] == ["fc-list", "--help"] and not kwargs
                    and caller.f_globals.get("__name__") == "matplotlib.font_manager"
                    and caller.f_code.co_name == "_get_fontconfig_fonts"
                    and Path(caller.f_code.co_filename).resolve() == font_path):
                isolate("matplotlib/fontconfig", caller)
            return self.original_output(*args, **kwargs)

        self.run_wrapper, self.output_wrapper = run, output
        subprocess.run, subprocess.check_output = run, output
        self.log_line("ENTRY.jsonl", dict(sdk=self.sdk, Popen_patched=False, Guard_disabled=False))
        return self

    def clean(self):
        if self.events:
            raise RuntimeError("STRONG_KD_STOP: access denial recorded; preserve audit and stop")
        if not (self.subprocess.Popen is self.popen and self.subprocess.run is self.run_wrapper
                and self.subprocess.check_output is self.output_wrapper):
            raise RuntimeError("STRONG_KD_STOP: audit/import APIs changed")

    def __exit__(self, kind, error, tb):
        try:
            if error is None:
                self.clean()
            self.log_line("EXIT.jsonl", dict(success=error is None, SDK=self.sdk,
                optional_probes=self.probes, denied_requests=len(self.events), TEST_opened=False))
        finally:
            self.subprocess.run, self.subprocess.check_output = self.original_run, self.original_output
        # The audit hook stays installed until process exit.
        return False

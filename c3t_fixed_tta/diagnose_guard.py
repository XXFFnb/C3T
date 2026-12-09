"""Owner-only CPU import probe. It never grants technical PASS or launches inference.

Additive diagnostic: do not edit/re-register the existing preflight or failed run.
The original Guard policy is retained and every denial is logged before raising.
"""
import sys
sys.dont_write_bytecode = True
import importlib
import json
import os
from pathlib import Path
import time
import traceback

from .common import (ROOT, OUT, ASSETS, OWN_SOURCES, DEPENDENCIES, Guard, Inputs,
                     read_preflight, digest_file, require, write_json)


def request_details(event, args):
    """Record the requested operation, excluding subprocess environment variables."""
    if event == "subprocess.Popen":
        return dict(executable=str(args[0]), argv=args[1] if isinstance(args[1], (list, tuple, str)) else str(args[1]),
                    cwd=None if len(args) < 3 or args[2] is None else str(args[2]), environment="OMITTED")
    if event == "open":
        return dict(path=str(args[0]), mode=str(args[1]) if len(args) > 1 else None,
                    flags=args[2] if len(args) > 2 and isinstance(args[2], int) else None)
    if event == "socket.connect":
        return dict(address=str(args[1]) if len(args) > 1 else "NOT AVAILABLE")
    if event == "os.system":
        return dict(command=str(args[0])[:1000])
    return dict(arguments="NOT EXPORTED")


class CapturedGuard(Guard):
    def __init__(self, reader, registered, directory):
        self.directory = directory
        self.phase = "INSTALL_GUARD"
        self.active_request = ("unknown", ())
        self.details = []
        super().__init__(reader, [])  # No image paths admitted to this probe.
        self.allowed.update((ROOT / name).resolve() for name in registered["input_fingerprints"]
                            if (ROOT / name).suffix.lower() in {".py", ".pyi", ".pyc", ".json", ".md", ".txt"})

    def audit(self, event, args):
        previous = self.active_request
        self.active_request = (event, args)
        try:
            # A diagnostic is never allowed to load a checkpoint, prediction array or dataset.
            if event == "open" and args and not isinstance(args[0], int):
                try:
                    path = Path(os.fsdecode(args[0])).resolve()
                except (TypeError, ValueError):
                    path = None
                if path is not None and (path.suffix.lower() in {".pt", ".pth", ".pkl", ".pickle", ".npz", ".npy"}
                    or path.is_relative_to(ROOT / "data") and path.suffix.lower() not in {".py", ".pyc", ".pyi"}):
                    self.deny("diagnostic forbids model/data access: " + str(path))
            super().audit(event, args)
        finally:
            self.active_request = previous

    def deny(self, value):
        event, args = self.active_request
        record = dict(sequence=len(self.details) + 1, phase=self.phase, event=event,
                      denied_target=str(value), request=request_details(event, args),
                      policy_scope="DIAGNOSTIC_MODEL_DATA_BAN" if str(value).startswith("diagnostic forbids ") else "ORIGINAL_GUARD",
                      stack=[dict(path=frame.filename, line=frame.lineno, function=frame.name)
                             for frame in traceback.extract_stack(limit=32)],
                      request_blocked=True, not_a_technical_PASS=True)
        self.details.append(record)
        # The log lives under the existing isolated OUT and is permitted by the original Guard.
        # Persist first: optional libraries can catch PermissionError/OSError themselves.
        with (self.directory / "denied_requests.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            stream.flush()
        print("GUARD_DIAGNOSTIC_DENIED", self.phase, event,
              json.dumps(record["request"], ensure_ascii=False, default=str), flush=True)
        super().deny(value)


def main():
    registered = read_preflight()
    # Check the registered implementation only; do not hash/load model weights or VAL predictions.
    checked = {}
    for name in dict.fromkeys(list(OWN_SOURCES) + list(DEPENDENCIES)):
        actual = digest_file(ROOT / name)
        require(actual == registered["input_fingerprints"][name], "registered source changed: " + name)
        checked[name] = actual
    directory = OUT / "guard_diagnostics" / ("cpu_import_%d" % time.time_ns())
    directory.mkdir(parents=True, exist_ok=False)
    # Use fresh, isolated runtime caches to reproduce a first import without altering the old cache.
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        target = directory / ".cache" / name
        target.mkdir(parents=True)
        os.environ[variable] = str(target)
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, str(ROOT / "cem"))
    sys.path.insert(0, str(ROOT / ASSETS / "repo"))
    write_json(directory / "DIAGNOSTIC_START.json", dict(
        purpose="CAPTURE_FIRST_DENIED_IMPORT_REQUEST_WITHOUT_MODEL_OR_GPU_EXECUTION",
        preflight_sha256=digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"],
        diagnostic_source_sha256=digest_file(Path(__file__))["sha256"], registered_sources=checked,
        original_Guard_policy_unchanged=True, original_preflight_unchanged=True,
        no_runtime_or_cuda_initialization_calls=True, no_model_constructor_or_checkpoint_loading_calls=True))
    guard = CapturedGuard(Inputs(), registered, directory)
    phases = (
        ("TORCH_TORCHVISION_IMPORTS", ("torch", "torchvision")),
        ("EXISTING_FORWARD_FUNCTION_IMPORTS", ("rced.method", "dino_sscbe.evaluate", "c3t_fixed_tta.views")),
        ("OFFICIAL_DINO_DEFINITIONS_ONLY", ("dinov2.hub.backbones",)),
        ("CLEAN_SSCBM_DEFINITIONS_ONLY", ("clean_baseline.sscbm",)),
        ("STAGEA1_FACTORY_DEFINITION_ONLY", ("c3t_stagea1.common",)),
    )
    progress = []
    for phase, modules in phases:
        guard.phase = phase
        error = None
        try:
            for module in modules:
                importlib.import_module(module)  # Do not call factories, loaders, runtime(), or forward().
        except Exception as caught:
            error = dict(error=repr(caught), traceback=traceback.format_exc())
        progress.append(dict(phase=phase, modules=list(modules), error=error,
                             accumulated_denied_requests=len(guard.details)))
        if error is not None or guard.details:
            break  # Do not repeat the 15-model GPU check to identify an import-time denial.
    status = "DENIED_REQUEST_CAPTURED" if guard.details else (
        "IMPORT_ERROR_WITHOUT_CAPTURED_DENIAL" if progress[-1]["error"] else "NO_DENIAL_CAPTURED_IMPORT_SCOPE_ONLY")
    write_json(directory / "GUARD_DIAGNOSTIC.json", dict(status=status, phases=progress,
        denied_requests=guard.details, original_Guard_events=guard.events,
        registered_preflight_and_old_failure_records_unchanged=True,
        technical_PASS_created=False, formal_evaluation_permitted=False,
        checkpoint_or_array_loading_calls=0, model_constructor_calls=0, model_forward_calls=0,
        runtime_or_cuda_initialization_calls=0, optimizer_updates=0, TEST_opened=False,
        limitation="This captures the new import probe, not the discarded event list of the old failed process."))
    print("GUARD_DIAGNOSTIC_SAVED", status, directory / "GUARD_DIAGNOSTIC.json", flush=True)
    print("NO_TECHNICAL_PASS no models loaded, no GPU forward, no TTA evaluation", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

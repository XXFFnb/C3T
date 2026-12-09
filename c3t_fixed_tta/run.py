"""Owner-run fixed TTA stages. No model/weight/temperature/view search options."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import traceback

from .import_boundary import AuditedImports, OUTPUT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "check", "evaluate"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    session = None
    try:
        with AuditedImports(args.stage) as session:
            # NumPy, SciPy, Matplotlib and real model definitions are imported only under audit.
            from .common import setup_runtime_files
            setup_runtime_files()
            if args.stage == "preflight":
                from .check import preflight
                preflight()
            elif args.stage == "check":
                from .check import check
                check(args.device)
            else:
                from .evaluate import execute
                execute(args.device)
            session.assert_clean()
    except Exception as error:
        traceback.print_exc()
        directory = OUTPUT / "failures"
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / ("STOP_%s_%d.json" % (args.stage, time.time_ns())), dict(
            status="STOPPED", stage=args.stage, error=repr(error), traceback=traceback.format_exc(),
            TEST_opened=False, optimizer_updates=0, no_automatic_tolerance_or_protocol_change=True,
            historical_model_and_result_files_unchanged=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

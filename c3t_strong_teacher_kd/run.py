"""The only owner CLI: preflight -> check -> train -> evaluate; no work on import."""
import sys
sys.dont_write_bytecode = True
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train", "evaluate"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=("all", "B_KD", "C3T_KD"), default="all")
    args = parser.parse_args()
    if args.stage != "train" and args.arm != "all":
        parser.error("--arm is available only for the train stage")
    from .common import ROOT, ARMS, setup, access_paths, prepare, register, require, fail
    from .guard import Guard
    p, old, c, ref, top, out = setup()
    allowed, final = access_paths(p, old, c, ref, top)
    try:
        with Guard(out, args.stage, allowed, final, ROOT / c["images"]) as guard:
            data = prepare(p, old, c, ref, top, out, guard)
            if args.stage == "preflight":
                print("STRONG_KD_PREFLIGHT_PASS TRAIN identities only; no model loaded", out, flush=True)
            elif args.stage == "check":
                from .check import execute
                execute(p, c, out, data, guard, args.device)
            elif args.stage == "train":
                from .train import execute, completed, finish
                for arm in ARMS if args.arm == "all" else (args.arm,):
                    execute(arm, p, c, out, data, guard, args.device)
                if all(completed(out, arm, data) is not None for arm in ARMS):
                    finish(out, data, guard)
            else:
                from .evaluate import execute
                execute(p, old, c, ref, top, out, data, guard, args.device)
            register(p, old, c, ref, top, out)
            guard.clean()
    except BaseException as error:
        fail(out, args.stage, error)
        raise


if __name__ == "__main__":
    main()

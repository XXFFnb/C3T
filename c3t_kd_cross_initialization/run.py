"""Owner CLI: preflight -> check -> train -> evaluate; no hyperparameter arguments."""
import sys
sys.dont_write_bytecode = True
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train", "evaluate"), required=True)
    parser.add_argument("--arm", choices=("all", "A", "B"), default="all")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage != "train" and args.arm != "all":
        parser.error("--arm only applies to train")
    from .common import ROOT, ARMS, Guard, setup, access_paths, prepare, register, fail
    p, c, source, ref, out = setup()
    allowed, final = access_paths(p, c, source, ref)
    try:
        with Guard(out, args.stage, allowed, final, ROOT / c["images"]) as guard:
            data = prepare(p, c, source, ref, out, guard)
            if args.stage == "preflight":
                print("CROSS_KD_STAGEA0_PREFLIGHT_PASS TRAIN-only identities; no model loaded", out, flush=True)
            elif args.stage == "check":
                from .check import execute
                execute(p, c, source, ref, out, data, guard, args.device)
            elif args.stage == "train":
                from .train import execute, completed, finish
                for arm in ARMS if args.arm == "all" else (args.arm,):
                    execute(arm, p, c, source, out, data, guard, args.device)
                if all(completed(out, arm, data, p) is not None for arm in ARMS):
                    finish(out, data, p, guard)
            else:
                from .evaluate import execute
                execute(p, c, source, ref, out, data, guard, args.device)
            register(p, c, source, ref, out); guard.clean()
    except BaseException as error:
        fail(out, args.stage, error)
        raise


if __name__ == "__main__":
    main()

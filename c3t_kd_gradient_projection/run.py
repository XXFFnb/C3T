"""Owner CLI only. Each invocation certifies/runs one initialization in a fresh process."""
import sys
sys.dont_write_bytecode = True
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "check", "train", "evaluate"))
    parser.add_argument("--stagea-seed", required=True, type=int, choices=(0, 1))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from .common import ROOT, setup, prepare, register, fail, guarded_entry
    p, c, out, context, allowed, final = setup(args.stagea_seed)
    try:
        with guarded_entry(out, args.stage, allowed, final, ROOT / c["images"]) as guard:
            data = prepare(args.stagea_seed, p, c, out, context, guard)
            if args.stage == "preflight":
                print("JOINT_PROJECTION_PREFLIGHT_PASS", args.stagea_seed, "TRAIN metadata only; no model loaded", out, flush=True)
            elif args.stage == "check":
                from .check import execute
                execute(args.stagea_seed, p, c, out, data, guard, args.device)
            elif args.stage == "train":
                from .train import execute
                execute(args.stagea_seed, p, c, out, data, guard, args.device)
            else:
                from .evaluate import execute
                execute(args.stagea_seed, p, c, out, data, guard, args.device)
            register(args.stagea_seed, p, c, out)
            guard.clean()
    except BaseException as error:
        fail(out, args.stage, error)
        raise


if __name__ == "__main__":
    main()

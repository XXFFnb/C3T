"""CPU algebra first; real native technical checks are OWNER ONLY and use zero optimizer updates."""
import os
import sys
sys.dont_write_bytecode = True
import argparse
from .common import ROOT, PROTOCOL, CPU_FILES, PACKAGE, setup, require, json_new, verify_algebra, cpu_sources, fail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("algebra", "native"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "algebra":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    p, out = setup()
    try:
        require(not (out / "FAIL_LOCK.json").exists(), "preserve prior failure and request review")
        if args.stage == "algebra":
            from c3t_strong_teacher_kd.guard import Guard
            allowed = {PACKAGE / n for n in CPU_FILES}
            with Guard(out, "CPU_ALGEBRA", allowed, set(), ROOT / "data/CUB_200_2011/images") as guard:
                if (out / "ALGEBRA_PASS.json").exists():
                    verify_algebra(out); guard.clean()
                    print("REUSE_UNCHANGED_POLARITY_CPU_ALGEBRA_PASS", out, flush=True)
                    return
                from .algebra import run
                result = run(p)
                guard.clean()
                json_new(out / "ALGEBRA_PASS.json", dict(status="PASS", protocol=PROTOCOL, result=result,
                    CPU_source_sha256=cpu_sources(), optimizer_updates=0, real_models_loaded=0,
                    CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"], TRAIN_opened=False, VAL_opened=False, TEST_opened=False))
                print("POLARITY_CPU_ALGEBRA_PASS synthetic CPU tensors only; no model checkpoint/dataset/GPU", out, flush=True)
        else:
            verify_algebra(out)
            from .native import execute
            execute(p, out, args.device)
    except BaseException as error:
        fail(out, args.stage, error)
        raise


if __name__ == "__main__":
    main()

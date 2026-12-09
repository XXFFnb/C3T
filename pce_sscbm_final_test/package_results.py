"""Owner-only complete result packaging. No Torch import, dataset read, model loading or inference."""
import sys
sys.dont_write_bytecode = True
import argparse
import time
import zipfile

from .common import OUTPUT,require,sha,read_json,json_new


def package():
    output = OUTPUT
    complete = read_json(output/"COMPLETE.json")
    require(complete["status"] == "COMPLETE","finish the one-shot TEST export first")
    report = output/complete["report_directory"]
    require(sha(report/"report_audit.json") == complete["report_audit_sha256"]
        and sha(report/"decision.json") == complete["decision_sha256"]
        and sha(output/"TEST_predictions.npz") == complete["predictions_sha256"],"completed result changed")
    target = output/"PCE_P1_FINAL_TEST_RESULTS.zip"
    receipt_path = output/"DELIVERY_ARCHIVE.json"
    if target.exists():
        require(receipt_path.is_file() and sha(target) == read_json(receipt_path)["sha256"],"existing archive has no matching receipt")
        print("RETURN_FILE",target,flush=True)
        return target
    # All result/source snapshots, identities, predictions and reports. Never original images, weights, DINO caches.
    paths = sorted((p for p in output.rglob("*") if p.is_file()
        and ".cache" not in p.relative_to(output).parts
        and p.name not in {"DELIVERY_ARCHIVE.json","DELIVERY_INPUT_SHA256.json"}
        and not p.name.endswith(".zip") and ".zip.part_" not in p.name),key=lambda p:p.relative_to(output).as_posix())
    require(all(p.suffix not in {".pt",".pth",".pkl",".jpg",".png",".npy"} for p in paths),"unexpected weights/images/feature cache in result output")
    identities = {p.relative_to(output).as_posix():sha(p) for p in paths}
    manifest = output/"DELIVERY_INPUT_SHA256.json"
    if manifest.exists():
        require(read_json(manifest) == identities,"complete package inputs changed")
    else:
        json_new(manifest,identities)
    paths.append(manifest)
    temporary = output/("PCE_P1_FINAL_TEST_RESULTS.zip.part_"+str(time.time_ns()))
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(paths,key=lambda p:p.relative_to(output).as_posix()):
            info = zipfile.ZipInfo(path.relative_to(output).as_posix(),date_time=(1980,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    temporary.rename(target)
    receipt = dict(path=target.name,sha256=sha(target),size_bytes=target.stat().st_size,
        includes_complete_predictions_reports_source_protocol_and_audits=True,
        includes_model_weights_images_or_feature_cache=False,additional_TEST_reads=0,additional_model_forwards=0)
    if receipt_path.exists():
        require(read_json(receipt_path) == receipt,"rebuilt package differs from prior receipt")
    else:
        json_new(receipt_path,receipt)
    print("RETURN_FILE",target,flush=True)
    print("ARCHIVE_SHA256",receipt["sha256"],flush=True)
    return target


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    package()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

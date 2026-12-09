"""Real, view-matched VAL horizontal flips; no labels or concepts reach a forward call."""
import io
import time
from pathlib import Path

import numpy as np

from .common import (ASSETS, ORIGINAL_CACHE, OUT, PROTOCOL, ROOT, array_sha,
                     digest_file, npz_new, require, write_csv, write_json)


def build_flipped_cache(data, device, destination):
    import hashlib
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.data import make_views, eval_transform
    from rced.method import load_encoder, teacher_features

    config, rows = data["config"], data["rows"]
    encoder, identity = load_encoder(ROOT / "rced/runs/seed0", config, device)
    before = state_sha(encoder.state_dict())
    require(before == config["dino"]["encoder_state_sha256"], "official encoder state mismatch")
    encoder.eval().requires_grad_(False)
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    replay_n = PROTOCOL["original_DINO_replay_images"]
    # Reuse the original DINO preprocessing function, not a reimplementation of the primary path.
    original_replay = teacher_features(encoder, rows[:replay_n], config, device)
    np.testing.assert_allclose(original_replay, data["primary"][:replay_n],
        atol=PROTOCOL["original_DINO_atol"], rtol=PROTOCOL["original_DINO_rtol"])

    class FlippedImages(Dataset):
        def __init__(self):
            self.crop, self.student_post, _unused_random_training_view = make_views(config)
            self.original_student = eval_transform(config)
            self.post = transforms.Compose([
                transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC, antialias=True),
                transforms.ToTensor(), transforms.Normalize(config["teacher"]["mean"], config["teacher"]["std"])])
            self.receipts = []

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            raw = Path(row["path"]).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == row["image_sha256"], "VAL image bytes changed: " + row["image_id"])
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
            crop = self.crop(image)
            flipped = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            primary_student, flipped_student = self.student_post(crop), self.student_post(flipped)
            require(torch.equal(primary_student, self.original_student(image)), "primary CenterCrop299 protocol changed")
            require(torch.equal(flipped_student, primary_student.flip(-1)), "PIL and student tensor flips differ")
            require(crop.size == (299, 299) and flipped.size == (299, 299), "invalid common crop")
            primary_dino, flipped_dino = self.post(crop), self.post(flipped)
            require(primary_dino.shape == flipped_dino.shape == (3, 224, 224), "invalid DINO view input")
            self.receipts.append(dict(index=index, image_id=row["image_id"], class_id=row["label"],
                physical_key=row["physical_key"], image_sha256=row["image_sha256"],
                original_crop_RGB_sha256=array_sha(np.asarray(crop)), flipped_crop_RGB_sha256=array_sha(np.asarray(flipped)),
                original_student_input_sha256=array_sha(primary_student.numpy()),
                flipped_student_input_sha256=array_sha(flipped_student.numpy()),
                original_DINO_input_sha256=array_sha(primary_dino.numpy()),
                flipped_DINO_input_sha256=array_sha(flipped_dino.numpy()),
                DINO_content="same_RGB_CenterCrop299_then_PIL_horizontal_flip_then_Resize224",
                student_tensor_flip_equals_PIL_flip=True))
            return index, flipped_dino

    dataset = FlippedImages()
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(830031))
    values = []
    with torch.no_grad():
        for step, (indices, images) in enumerate(loader):
            require(indices.tolist() == list(range(step * 64, step * 64 + len(indices))), "flipped DINO row order changed")
            feature = encoder.forward_features(images.to(device))["x_norm_clstoken"]
            require(feature.shape == (len(indices), 768) and feature.dtype == torch.float32
                    and torch.isfinite(feature).all(), "invalid real flipped DINO CLS")
            values.append(feature.cpu().numpy())
            if (step + 1) % 10 == 0 or step + 1 == len(loader):
                print("FIXED_VAL_FLIPPED_DINO", min((step + 1) * 64, len(rows)), "/1198; no TTA metrics", flush=True)
    torch.cuda.synchronize(device)
    flipped = np.concatenate(values)
    require(flipped.shape == (1198, 768) and flipped.dtype == np.float32
            and np.isfinite(flipped).all() and len(dataset.receipts) == 1198, "incomplete flipped cache")
    require([r["image_id"] for r in dataset.receipts] == data["ids"], "view identity receipt order changed")
    # Row-wise invariance can be real. Only an entirely byte-identical cache triggers an alias investigation.
    require(not np.array_equal(flipped, data["primary"]), "flipped features exactly duplicate the complete original CLS cache")
    delta = flipped.astype(np.float64) - data["primary"].astype(np.float64)
    require(state_sha(encoder.state_dict()) == before and not encoder.training
            and all(not p.requires_grad and p.grad is None for p in encoder.parameters()), "frozen encoder changed")
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(device))
    npz_new(destination / "VAL_flipped_DINO_CLS.npz", image_ids=np.asarray(data["ids"]), labels=data["labels"],
            image_sha256=np.asarray([r["image_sha256"] for r in rows]), features=flipped)
    write_csv(destination / "VAL_view_identity.csv", dataset.receipts)
    write_json(destination / "DINO_VIEW_AUDIT.json", dict(status="PASS", split="VAL", images=1198,
        weights_sha256=identity["weights_sha256"], encoder_state_sha256=before, encoder_frozen_unchanged=True,
        feature_key="x_norm_clstoken", feature_dim=768, flipped_features_are_new_encoder_outputs=True,
        original_CLS_cache=ORIGINAL_CACHE, original_CLS_cache_sha256=digest_file(ROOT / ORIGINAL_CACHE)["sha256"],
        flipped_cache_sha256=digest_file(destination / "VAL_flipped_DINO_CLS.npz")["sha256"],
        view_identity_sha256=digest_file(destination / "VAL_view_identity.csv")["sha256"],
        original_DINO_replay_images=replay_n, new_flipped_DINO_image_forwards=1198,
        original_DINO_replay_max_abs_error=float(np.abs(original_replay.astype(float) - data["primary"][:replay_n]).max()),
        original_DINO_replay_atol=PROTOCOL["original_DINO_atol"], original_DINO_replay_rtol=PROTOCOL["original_DINO_rtol"],
        flip_minus_original_feature_L2_mean=float(np.linalg.norm(delta, axis=1).mean()),
        flip_minus_original_feature_L2_max=float(np.linalg.norm(delta, axis=1).max()),
        identical_feature_rows=int(np.all(flipped == data["primary"], axis=1).sum()),
        same_view_source_for_student_and_DINO=True, full_feature_cache_alias=False,
        seconds_including_original_replay_and_pixel_audit=elapsed, peak_allocated_bytes=peak,
        no_TTA_metrics_computed=True, concept_GT_read=False, TEST_opened=False))
    del encoder
    torch.cuda.empty_cache()
    return flipped, dataset.receipts


def load_flipped_cache(data, directory):
    import csv
    from .common import obj
    audit = obj(directory / "DINO_VIEW_AUDIT.json")
    path = directory / "VAL_flipped_DINO_CLS.npz"
    require(audit["status"] == "PASS" and audit["flipped_features_are_new_encoder_outputs"] is True
            and audit["flipped_cache_sha256"] == digest_file(path)["sha256"]
            and audit["view_identity_sha256"] == digest_file(directory / "VAL_view_identity.csv")["sha256"],
            "invalid or changed view cache provenance")
    with np.load(path, allow_pickle=False) as saved:
        require(saved["image_ids"].tolist() == data["ids"] and np.array_equal(saved["labels"], data["labels"])
                and saved["image_sha256"].tolist() == [row["image_sha256"] for row in data["rows"]], "flipped CLS IDs differ")
        feature = saved["features"]
    with (directory / "VAL_view_identity.csv").open(newline="", encoding="utf-8") as stream:
        receipts = list(csv.DictReader(stream))
    require(feature.shape == (1198, 768) and feature.dtype == np.float32 and np.isfinite(feature).all()
            and len(receipts) == 1198 and [row["image_id"] for row in receipts] == data["ids"], "invalid flipped view cache")
    return feature, receipts


def infer_flipped(model, data, features, receipts, device, images=1198):
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    require(images in (64, 1198), "only fixed technical64 or full1198 inference is allowed")
    rows, config = data["rows"][:images], data["config"]
    require(features.shape == (1198, 768), "cannot use a different feature population")

    class FlippedStudent(EvalImages):
        def __getitem__(self, index):
            require(digest_file(Path(rows[index]["path"]))["sha256"] == rows[index]["image_sha256"], "VAL image changed")
            actual_index, original = super().__getitem__(index)
            flipped = original.flip(-1)
            require(actual_index == index and receipts[index]["image_id"] == rows[index]["image_id"]
                    and array_sha(flipped.numpy()) == receipts[index]["flipped_student_input_sha256"],
                    "actual flipped student pixels do not match the DINO view identity")
            return actual_index, flipped

    loader = DataLoader(FlippedStudent(rows, config), batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    logits = []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.no_grad():
        for step, (indices, tensors) in enumerate(loader):
            ix = indices.numpy()
            require(np.array_equal(ix, np.arange(step * 64, step * 64 + len(ix))), "student flip ordering changed")
            output = model(tensors.to(device), torch.from_numpy(features[ix]).to(device))
            require(output["p"].shape == (len(ix), 112) and output["z"].shape == (len(ix), 112, 32)
                    and output["logits"].shape == (len(ix), 200) and output["logits"].dtype == torch.float32
                    and torch.isfinite(output["p"]).all() and torch.isfinite(output["z"]).all()
                    and torch.isfinite(output["logits"]).all(), "invalid native flipped prediction")
            require(torch.equal(model.core.c2y_model(output["z"].flatten(1)), output["logits"]),
                    "flipped logits bypassed native3584 concept embedding")
            logits.append(output["logits"].cpu().numpy())
    torch.cuda.synchronize(device)
    return np.concatenate(logits), dict(images=images, view="fixed_horizontal_flip", seconds=time.perf_counter() - started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)), native_z_shape=[112, 32],
        native_head_input=3584, task_classes=200, all_batches_reconstructed_head_bitwise_equal=True,
        inputs="actual_flipped_student_tensor_and_corresponding_new_flipped_DINO_CLS", GT_model_inputs=False)

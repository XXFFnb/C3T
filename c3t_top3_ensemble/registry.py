"""Fixed historical endpoints; no model, dataset or training imports."""

BD0 = "c3t_finetune_seeds/runs/stagea0_ft123"
MC0 = "multi_competitor_c3t/runs/stagea0_ft0123"
S1 = "c3t_stagea1/runs/stagea1_ft0"
M1 = "c3t_stagea1_top3/runs/stagea1_ft0"
ROOTS = (BD0, MC0, S1, M1)
COORDINATES = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0))
GROUPS = ("B", "D", "M")

PROTOCOL = {
    "protocol": "c3t-top3-fixed-five-member-val-v1",
    "groups": ["B", "D", "M"],
    "coordinates": [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0]],
    "aggregation": "mean_of_per_member_softmax_probabilities",
    "temperature": 1,
    "weights": [0.2, 0.2, 0.2, 0.2, 0.2],
    "classes": 200,
    "primary_images": 1198,
    "sensitivity_exclude_image_ids": ["3310"],
    "sensitivity_images": 1197,
    "epoch": 20,
    "optimizer_updates_per_member": 1500,
    "calibration": False,
    "member_selection": False,
    "new_model_forwards": 0,
    "TEST_access": False,
    "output": "c3t_top3_ensemble/runs/fixed_5_members_val",
}

INITIAL = {
    0: ("clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt",
        "84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c",
        "219612b598b33f877279b1b53a646250fbe47403498b37b2ede42f293ead2556"),
    1: (S1 + "/stagea/clean_sscbm_seed1_final_epoch100.pt",
        "c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626",
        "0f377bbd11744ab6354fe91ee69fa847917712dfe0e2f358d2e5d86f7e87ac5d"),
}
SCOPE_SHA = "57daf8c0ab7f8a611bd866c613eec765c84dff9c7de98ca80c253f01ae27b4ed"
TRAIN_SHA = "aa54d65d439f709efdc719b591fbd2eec4ba0205e54596871156c5cc1f5e06bd"
TRAIN_CLS_SHA = "93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd"
VAL_CLS_SHA = "5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1"
MODEL_SOURCE = {
    "models/sscbm.py": "b392ce469babdc23f73e6d5a4d9d29badb8ce7a20966dc5d1e57ef5ef8a06bac",
    "clean_baseline/sscbm.py": "8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924",
    "data/cub_loader.py": "53d5d9245f580d10f1e89651c7f9727db14b1192fc8a8480af2fcae4895385f0",
    "concept_consistent_reweight/native.py": "90ae8cc97e1a220dc01d54f4413190a0b256c7801d508afc2556e51b2d834740",
    "dino_sscbe/method.py": "79cacffde0a402b31b45a0e76dd599fbbb07ca40c2998cad76524ddf827beba6",
    "dino_sscbe/protocol.json": "90fdc9ef63f9271032022926b95186224a112d575c2451dcbd824d958470ce44",
}

CHECKPOINTS = {
    "B": [
        ("dino_sscbe/runs/seed0/B/model_epoch20.pt", "39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7"),
        ("bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed1/B/model_epoch20.pt", "aaacdbfba44ebf277ae0345306e1129672d86c4efbd6bfab33a2e085fe05b515"),
        ("bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed2/B/model_epoch20.pt", "d42315b16ddce5c40b82c96e19fb532c2dd0c9fcbc62cc8cddb08d6378ab91ba"),
        ("bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed3/B/model_epoch20.pt", "ea88c0b3013c842d0021a41e8d8759f942e5f247f48877131eaa3090666a1cf8"),
        (S1 + "/B/model_epoch20.pt", "2442bba0c50dc5fb64b761757670eab18524e616e9bb66fd10babbc45dfd3348"),
    ],
    "D": [
        ("c3t/runs/seed0/D/model_epoch20.pt", "c5bb2f07f7671db8d0e3be875a19f7ff9b2efa05b6ff22b4cec52ad335e535b7"),
        (BD0 + "/finetune_seed1/D/model_epoch20.pt", "0a3c89f24d48d109468a84980ff9f1eb7375e07aabaa8eb394563e45476bcaeb"),
        (BD0 + "/finetune_seed2/D/model_epoch20.pt", "06f8bf61fd8568df65ae1aa99b3ea7dd9b4971243cf1b3ad2131ebf414cb571d"),
        (BD0 + "/finetune_seed3/D/model_epoch20.pt", "a7f885f5641145e42b9e9da1c89d35f8652c113c746e762f43434f2d2f132fb4"),
        (S1 + "/D/model_epoch20.pt", "3b657dec0018203bd6b09fe674f80946931d84c789047c81daff8ad35930bae3"),
    ],
    "M": [
        (MC0 + "/finetune_seed0/M/model_epoch20.pt", "94ebf0fb2aefd52068b599f18b724a7d35454336d5ac8cb026fe76e5d03c87d4"),
        (MC0 + "/finetune_seed1/M/model_epoch20.pt", "d954bafcb7cb4ff73053fa3c2a0d646a44a2ca2439aeb7b4a8fc13e6130b7fd5"),
        (MC0 + "/finetune_seed2/M/model_epoch20.pt", "44d41ef102fe54c63fbeea65a46f581571f967e9bb2b533ce4cf8020db8b756e"),
        (MC0 + "/finetune_seed3/M/model_epoch20.pt", "43f3694d87b24f829de11a45b77391c34d175fcf9cb41d6d5fbf4f0737837207"),
        (M1 + "/M/model_epoch20.pt", "fda90896a69c8052b7d0db8644aec2ec4e607fe94a1b9271004ea72d0e3714d1"),
    ],
}

ARCHIVES = {
    "bd0": BD0 + "/evaluation/VAL_predictions.npz",
    "m0": MC0 + "/evaluation/predictions_and_geometry.npz",
    "bd1": S1 + "/evaluation/VAL_predictions.npz",
    "m1": M1 + "/evaluation/VAL_predictions.npz",
}
PINNED = {
    ARCHIVES["bd0"]: "cfb850a315cd8c8486088f527cad886055a32b402377b36efa1966bfe2e66607",
    ARCHIVES["m0"]: "7fd0880248b89fefeab5aad92aa673f84a1dd19195f3f421c0d392883bc28a8a",
    ARCHIVES["bd1"]: "b09939b9471632586bf6ba7c5badcd55c32e00eea9872f8a7c42cd15d858d364",
    BD0 + "/evaluation/checkpoint_identities.json": "b568ea5594a17a7519b46211dd9283a6292bc2fc1f96c153fe366aba6a11bca6",
    BD0 + "/evaluation/audit.json": "5feb45a7f96f3eb722070f5da0f433ee04497ad915f83a8f28bbe96d56dcc6bc",
    BD0 + "/evaluation/metrics.csv": "343783a95c9eacb45ca7898395e0d4392db0f98221dfd5034e3d960a7cad0c0d",
    MC0 + "/evaluation/checkpoint_identities.json": "02eb252e20f5f220bfa939ed9fc93626a92b216dd3da00334bd68508dd533aa6",
    MC0 + "/evaluation/audit.json": "c835cf1295864b35d77c38a1d5752308a5754b5be5fbc37b44466afb37a330fd",
    MC0 + "/evaluation/image_manifest.csv": "ab411ba7b902dca3e339cad6a7e751ba7905dde48ffea04226091dae38152f45",
    MC0 + "/evaluation/inference_and_geometry_audit.json": "2f579749a149bd02b74a367b3da7b7e67603deb87e9609268cfb66bc99b565d7",
    S1 + "/evaluation/EVALUATION_AUDIT.json": "713cca91b9af7a50a1256eb6a881b8818b1dca841d1ce018a917d90e8ac685d9",
    S1 + "/evaluation/VAL_metrics.csv": "9b8635d9972fa173fe894c9272fc73fe6566d862efad0b1fd64416342e88ae33",
    S1 + "/evaluation/VAL_image_predictions.csv": "dcbf4657590f6cd181f7b561f06913eca862cb652c48bbc26a75ba49be40c008",
    S1 + "/evaluation/VAL_manifest.csv": "10889efd6587a4bbf8f7a97d45d16f1dd446f1c0d837f4a26be11f08d0e0877e",
    M1 + "/evaluation/EVALUATION_AUDIT.json": "e2b14c1d39767b2326243a51f4849c3a9e2c60bbb2ea8c2ff782c27effb39375",
    M1 + "/M/training_audit.json": "833a4617c9a6d5576dcd554121f72593139ae15e45d4bdd7207aea3fbbb9e30c",
}


def members():
    records = []
    for group in GROUPS:
        for position, (stagea, seed) in enumerate(COORDINATES):
            checkpoint, digest = CHECKPOINTS[group][position]
            archive = ("m0" if group == "M" else "bd0") if stagea == 0 else ("m1" if group == "M" else "bd1")
            key = "seed%d_%s" % (seed, group) if stagea == 0 else group
            records.append(dict(member="%s_a%d_ft%d" % (group, stagea, seed), group=group,
                                stagea_seed=stagea, finetune_seed=seed, checkpoint=checkpoint,
                                checkpoint_sha256=digest, training_audit=checkpoint.rsplit("/", 1)[0] + "/training_audit.json",
                                archive=archive, logits_key=key + "_logits", identity_key=key, weight=0.2))
    return records

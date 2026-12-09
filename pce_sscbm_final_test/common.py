"""Fixed-checkpoint TEST I/O and provenance. Every executable operation is owner-run only."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
OUTPUT = PACKAGE/"runs/seed0_test_once"
FILES = ("common.py","evaluate.py","report.py","package_results.py","protocol.json","PRE_TEST_AUDIT.md","README_RUN_BY_OWNER.md")
PROTOCOL = "pce-p1-final-test-seed0-fixed-v1"


def require(condition,message):
    if not bool(condition):
        raise RuntimeError("FINAL TEST STOP: "+message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def json_new(path,value):
    with Path(path).open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


def pretest_json(path,value):
    """Idempotent fixed preflight metadata only; never reuse an opened TEST attempt."""
    require(not (OUTPUT/"TEST_ACCESS_STARTED.json").exists(),"preflight cannot run after TEST access started")
    if Path(path).exists():
        require(read_json(path) == value,"existing preflight metadata changed: "+str(path))
    else:
        json_new(path,value)


def csv_new(path,rows,fields=None):
    rows = iter(rows)
    first = next(rows,None)
    with Path(path).open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or (list(first) if first else ["status"]))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
            writer.writerows(rows)


def setup():
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"cem"))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for variable,name in (("MPLCONFIGDIR","matplotlib"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),
                          ("TORCHINDUCTOR_CACHE_DIR","inductor"),("TMPDIR","tmp")):
        path = OUTPUT/".cache"/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable] = str(path)
    return OUTPUT


def protocol():
    c = read_json(PACKAGE/"protocol.json")
    require(c["protocol"] == PROTOCOL and c["candidate"] == "P1" and c["models"] == ["F0","B","P1"]
        and c["seed"] == 0 and c["epoch"] == 20 and c["optimizer_updates"] == 1500
        and c["P2_excluded"] and c["selection_frozen_before_this_TEST_run"] and c["no_training_or_search"],
        "frozen candidate/models/epoch changed")
    fixed = dict(F0="95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5",
        B="39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7",
        P1="2ac7b4de8196dfe43c06cf5ba54f390f77917971b21f08c85fb3dd9f8882bf55")
    require({k:v["sha256"] for k,v in c["checkpoints"].items()} == fixed
        and c["TEST_pickle"] == "data/CUB_200_2011/class_attr_data_10/test.pkl"
        and c["output"] == OUTPUT.relative_to(ROOT).as_posix()
        and c["inference"]["batch_size"] == 64 and c["inference"]["P1_local_scale"] == .1
        and not c["historical_TEST_exposure"]["pristine_independent_TEST_claim_allowed"],
        "fixed identities/TEST protocol/historical disclosure changed")
    require(c["inference"] == dict(batch_size=64,num_workers=0,shuffle=False,AMP=False,
        student="original_F0_CenterCrop299_ToTensor_Normalize_mean0.5_std2",
        dino="same_RGB_CenterCrop299_then_Resize224_BICUBIC_ImageNetNormalize",P1_local_scale=.1,
        P1_pool="mean_actual_final_x_norm_patchtokens256x768",head="native112x32_flat3584_original200_class_c2y",
        concept_threshold=.5,GT_in_model_inputs=False,no_TEST_feature_cache=True),"fixed inference configuration changed")
    return c


class TestGuard:
    """TEST and its global registries become readable ONLY after the one-shot access marker."""
    def __init__(self,c,output):
        self.output,self.events,self.images,self.phase = output.resolve(),[],set(),"PRE_TEST"
        self.image_root = (ROOT/"data/CUB_200_2011/images").resolve()
        self.allowed = {(ROOT/p).resolve() for p in list(c["source_pins"])+list(c["metadata_pins"])}
        for p in (c["C0"]["path"],c["train_manifest"],c["VAL_identity_csv"],c["VAL_identity_npz"],
            c["PCE_run"]+"/P1/fixed_TRAIN_attention_audit.json",
            c["PCE_run"]+"/evaluation/evaluation_audit.json",c["PCE_run"]+"/FINAL_EVALUATION_COMPLETE.json",
            c["B_run"]+"/RUN.json",c["B_run"]+"/ALL_TRAINING_COMPLETE.json",c["B_run"]+"/student_environment.json",
            c["B_run"]+"/TRAIN_DINO_views.npz",c["B_run"]+"/TRAIN_DINO_cache_audit.json",
            "rced/runs/seed0/TRAIN_manifest.csv","rced/runs/seed0/teacher/TRAIN_features.npz",
            "rced/runs/seed0/teacher/train_features_audit.json",
            "rced/runs/seed0/teacher/assets/official_identity.json",
            "rced/runs/seed0/teacher/assets/dinov2_vitb14_pretrain.pth"):
            self.allowed.add((ROOT/p).resolve())
        self.allowed.update((ROOT/v["path"]).resolve() for v in c["checkpoints"].values())
        self.allowed.add((ROOT/"final_evaluation_results/phase3a1_cub_seed0_generic_mix/evaluation_metadata.json").resolve())
        self.test_paths = {(ROOT/c["TEST_pickle"]).resolve()}
        self.test_paths.update((ROOT/p).resolve() for p in c["official_registry_paths"])
        identity = read_json(ROOT/"rced/runs/seed0/teacher/assets/official_identity.json")
        for name in identity["source_sha256"]:
            path = (ROOT/"rced/runs/seed0/teacher/assets/repo"/name).resolve()
            require(path.is_relative_to((ROOT/"rced/runs/seed0/teacher/assets/repo").resolve()),"official source escapes root")
            self.allowed.add(path)
        sys.addaudithook(self.audit)
    def deny(self,path):
        self.events.append(str(path))
        raise PermissionError("FINAL TEST unregistered access: "+str(path))
    def audit(self,event,args):
        if event in {"socket.connect","socket.getaddrinfo"}:
            raise PermissionError("FINAL TEST has no network or teacher fallback")
        if event != "open" or not args or isinstance(args[0],int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode,flags = args[1:3]
        writing = isinstance(mode,str) and any(k in mode for k in "wax+")
        writing = writing or isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            if path != Path(os.devnull) and not path.is_relative_to(self.output):
                self.deny(path)
            return
        if path.is_relative_to(self.output) or path in self.allowed:
            return
        if path in self.test_paths:
            if self.phase != "TEST_FINAL":
                self.deny(path)
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images:
                self.deny(path)
            return
        if path.is_relative_to(ROOT):
            if path.suffix.lower() in {".py",".pyc",".so",".yaml",".yml"}:
                return
            relative = path.relative_to(ROOT)
            if path.is_relative_to(ROOT/"data") or "runs" in relative.parts or path.suffix.lower() in {".pkl",".pt",".pth",".npz",".npy"}:
                self.deny(path)
    def clean(self):
        require(not self.events,"a prohibited file access occurred")


def verify_inputs(c):
    for path,digest in {**c["source_pins"],**c["metadata_pins"]}.items():
        require(sha(ROOT/path) == digest,"frozen source/receipt changed: "+path)
    for record in list(c["checkpoints"].values())+[c["C0"]]:
        require(sha(ROOT/record["path"]) == record["sha256"],"checkpoint missing/changed: "+record["path"])
    audit = read_json(ROOT/c["PCE_run"]/"P1/training_audit.json")
    final = read_json(ROOT/c["PCE_run"]/"evaluation/evaluation_audit.json")
    require(sha(ROOT/c["PCE_run"]/"evaluation/evaluation_audit.json") == c["PCE_eval_audit_sha256"]
        and sha(ROOT/c["PCE_run"]/"FINAL_EVALUATION_COMPLETE.json") == c["PCE_FINAL_EVALUATION_COMPLETE_sha256"]
        and final["TEST_opened"] is False and not final["access_violations"]
        and audit["TEST_opened"] is False and audit["VAL_opened"] is False
        and audit["epoch"] == 20 and audit["optimizer_updates"] == 1500
        and audit["checkpoint_sha256"] == c["checkpoints"]["P1"]["sha256"],"current P1 exposure/identity receipt changed")
    return audit


def known_split_identities(c,guard):
    """Only existing TRAIN manifest and VAL identity fields; no TRAIN/VAL concept targets extracted."""
    import numpy as np
    require(sha(ROOT/c["train_manifest"]) == c["train_manifest_sha256"],"TRAIN identity changed")
    with (ROOT/c["train_manifest"]).open(newline="",encoding="utf-8") as stream:
        train = [dict(image_id=r["image_id"],label=int(r["class_id"]),physical_key=r["physical_key"],
                      image_sha256=r["image_sha256"]) for r in csv.DictReader(stream)]
    require(len(train) == 4796 and len({r["image_id"] for r in train}) == 4796,"wrong certified TRAIN identity")
    require(sha(ROOT/c["VAL_identity_csv"]) == c["VAL_identity_csv_sha256"]
        and sha(ROOT/c["VAL_identity_npz"]) == c["VAL_identity_npz_sha256"],"certified VAL identity artifacts changed")
    with (ROOT/c["VAL_identity_csv"]).open(newline="",encoding="utf-8") as stream:
        val = [dict(image_id=r["image_id"],label=int(r["class_id"]),physical_key=r["physical_key"])
               for r in csv.DictReader(stream) if r["model"] == "B"]
    require(len(val) == 1198 and len({r["image_id"] for r in val}) == 1198,"wrong fixed VAL identity")
    with np.load(ROOT/c["VAL_identity_npz"],allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image_ids"],np.asarray([r["image_id"] for r in val]))
        np.testing.assert_array_equal(data["labels"],np.asarray([r["label"] for r in val]))
        for row,digest in zip(val,data["image_sha256"]):
            row["image_sha256"] = str(digest)
        # No 'features' array is indexed. Existing array-container bytes are SHA-bound only.
    for rows in (train,val):
        for row in rows:
            path = (guard.image_root/row["physical_key"]).resolve()
            require(path.is_relative_to(guard.image_root),"identity path escape")
            require(int(row["physical_key"].split(".",1)[0])-1 == row["label"],"class/path mismatch")
            row["path"] = str(path)
    guard.images = {Path(r["path"]).resolve() for r in train}  # TRAIN-only preflight images.
    names = {r["label"]:r["physical_key"].split("/",1)[0].split(".",1)[1] for r in train}
    require(set(names) == set(range(200)),"TRAIN class names incomplete")
    return train,val,names


def snapshot_before_TEST(c,output,preflight):
    values = {**c["source_pins"],**c["metadata_pins"]}
    values.update({"pce_sscbm_final_test/"+name:sha(PACKAGE/name) for name in FILES})
    values[c["PCE_run"]+"/evaluation/evaluation_audit.json"] = c["PCE_eval_audit_sha256"]
    values[c["PCE_run"]+"/FINAL_EVALUATION_COMPLETE.json"] = c["PCE_FINAL_EVALUATION_COMPLETE_sha256"]
    for name in ("step4_final_evaluation.py","final_evaluation_results/phase3a1_cub_seed0_generic_mix/evaluation_metadata.json"):
        values[name] = sha(ROOT/name)
    frozen = dict(protocol=PROTOCOL,candidate="P1",controls=["B","F0"],P2_loaded=False,
        epoch=20,optimizer_updates=1500,checkpoints=c["checkpoints"],source_sha256=values,
        plan=c,preflight=preflight,TEST_opened=False,
        historical_TEST_exposure_disclosed=True,pristine_independent_TEST_claim_allowed=False)
    for name,digest in values.items():
        require(sha(ROOT/name) == digest,"source changed before freeze")
        destination = output/"source_snapshot"/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            require(sha(destination) == digest,"existing source snapshot changed")
        else:
            with destination.open("xb") as stream:
                stream.write((ROOT/name).read_bytes())
    pretest_json(output/"FROZEN_BEFORE_TEST.json",frozen)
    return frozen


def load_test_once(c,b,train,val,names,guard,output):
    """First TEST byte read is inside this function, AFTER TEST_ACCESS_STARTED.json."""
    import numpy as np
    import pickle
    from concept_consistent_reweight.data import identity,check_unique
    require(guard.phase == "TEST_FINAL" and (output/"TEST_ACCESS_STARTED.json").is_file(),"missing one-shot TEST access marker")
    registries = {}
    for filename in c["official_registry_paths"]:
        values = {}
        with (ROOT/filename).open(encoding="utf-8") as stream:
            for line in stream:
                key,value = line.strip().split(maxsplit=1)
                require(key not in values,"duplicate official registry ID")
                values[key] = value
        registries[Path(filename).name] = values
    split,paths,classes = (registries[name] for name in ("train_test_split.txt","images.txt","image_class_labels.txt"))
    require(set(split) == set(paths) == set(classes) and all(v in ("0","1") for v in split.values()),"invalid official split registries")
    expected_test = {k for k,v in split.items() if v=="0"}
    expected_train = set(split)-expected_test
    require({r["image_id"] for r in train+val} == expected_train,"TRAIN+VAL is not the exact official training membership")
    path = ROOT/c["TEST_pickle"]
    digest = sha(path)  # Deliberately no pre-TEST checksum read; record first permitted access.
    if c["TEST_pickle_expected_sha256"] is not None:
        require(digest == c["TEST_pickle_expected_sha256"],"TEST pickle differs from registered checksum")
    json_new(output/"TEST_first_read_fingerprint.json",dict(path=c["TEST_pickle"],sha256=digest,
        checksum_is_first_owner_access_not_a_preexisting_independent_authentication=c["TEST_pickle_expected_sha256"] is None,
        official_registry_sha256={p:sha(ROOT/p) for p in c["official_registry_paths"]}))
    with path.open("rb") as stream:
        raw = pickle.load(stream)
    rows = [identity(record,i,b) for i,record in enumerate(raw)]
    truth = np.asarray([r["attribute_label"] for r in raw],np.float32)
    del raw
    check_unique(rows)
    require({r["image_id"] for r in rows} == expected_test and len(rows) == len(expected_test),
        "preprocessed TEST is not the complete official TEST membership")
    labels = np.asarray([r["label"] for r in rows],np.int64)
    require(set(labels) == set(range(200)) and truth.shape == (len(rows),112)
        and np.isfinite(truth).all() and np.isin(truth,[0,1]).all(),"TEST task/concept labels invalid")
    class_constant = all(np.all(truth[labels==k] == truth[labels==k][0]) for k in range(200))
    require(class_constant,"TEST concepts are not consistent class-level attributes; stop rather than mislabel metric provenance")
    for row in train+val+rows:
        key = row["image_id"]
        require(paths[key] == row["physical_key"] and int(classes[key])-1 == row["label"]
            and ("class_name" not in row or row["class_name"] == names[row["label"]]),
            "official ID/path/label/class mapping mismatch")
    require(not {r["image_id"] for r in rows}.intersection(r["image_id"] for r in train+val),"split identity overlap")
    guard.images.update(Path(r["path"]).resolve() for r in rows)
    known = {}
    for split_name,items in (("TRAIN",train),("VAL",val)):
        for row in items:
            known.setdefault(row["image_sha256"],[]).append((split_name,row))
    seen,duplicates,manifest = {},[],[]
    clean,unique = np.ones(len(rows),bool),np.ones(len(rows),bool)
    for i,row in enumerate(rows):
        actual = sha(row["path"])
        row["image_sha256"] = actual
        hits = known.get(actual,[])
        clean[i] = not hits
        for name,other in hits:
            duplicates.append(dict(TEST_image_id=row["image_id"],other_split=name,other_image_id=other["image_id"],
                sha256=actual,TEST_class=row["label"],other_class=other["label"],label_conflict=row["label"]!=other["label"]))
        if actual in seen:
            unique[i] = False
            other = seen[actual]
            duplicates.append(dict(TEST_image_id=row["image_id"],other_split="TEST_EARLIER_RECORD",
                other_image_id=other["image_id"],sha256=actual,TEST_class=row["label"],other_class=other["label"],
                label_conflict=row["label"]!=other["label"]))
        else:
            seen[actual] = row
        manifest.append(dict(index=i,image_id=row["image_id"],class_id=row["label"],physical_key=row["physical_key"],
            image_sha256=actual,byte_match_TRAIN_or_VAL=bool(hits),first_TEST_record_for_bytes=bool(unique[i])))
    csv_new(output/"TEST_manifest.csv",manifest)
    csv_new(output/"TEST_duplicate_pairs.csv",duplicates,fields=["TEST_image_id","other_split","other_image_id","sha256",
        "TEST_class","other_class","label_conflict"])
    audit = dict(status="COMPLETE_SPLIT_AND_BYTE_AUDIT",TRAIN=len(train),VAL=len(val),TEST=len(rows),classes=200,
        exact_official_TEST_ID_membership=True,task_labels_zero_based=True,identity_overlap=False,
        TEST_byte_matches_TRAIN_or_VAL=int((~clean).sum()),TEST_later_repeated_byte_records=int((~unique).sum()),
        nonoverlapping_byte_records=int(clean.sum()),nonoverlapping_unique_byte_records=int((clean&unique).sum()),
        near_duplicate_or_external_pretraining_overlap_checked=False,
        concept_scope="PREPROCESSED_CLASS_LEVEL_112_COLUMN_NATIVE_ORDER_NOT_IMAGE_LEVEL_ORACLE",
        class_level_invariance_verified=bool(class_constant),concept_order_sha256=sha(ROOT/c["PCE_run"]/"concept_order.json"),
        sensitivity_rule_frozen_before_predictions=True,primary_all_original_TEST=True,
        TEST_pickle_sha256=digest,TEST_manifest_sha256=sha(output/"TEST_manifest.csv"),
        TEST_duplicate_pairs_sha256=sha(output/"TEST_duplicate_pairs.csv"))
    json_new(output/"split_and_duplicate_audit.json",audit)
    guard.clean()
    return rows,labels,truth,dict(exclude_TRAIN_VAL_byte_matches=clean,exclude_TRAIN_VAL_and_later_TEST_duplicates=clean&unique),audit

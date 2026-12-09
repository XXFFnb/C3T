"""Three-way identities and exact-byte comparison of existing SHA-pinned manifests."""
from collections import Counter,defaultdict
from itertools import combinations
from .common import ROOT,MAIN,TOP3,ORIGIN,HIST,PCE,IMAGES,read,rows,sha,require,csv_write,write


def paths():
    return [ORIGIN/'TRAIN_manifest.csv',ORIGIN/'TRAIN_ONLY_PREFLIGHT.json',
        TOP3/'evaluation/image_manifest.csv',TOP3/'VAL_COMPLETE.json',
        HIST/'TEST_manifest.csv',HIST/'split_and_duplicate_audit.json',HIST/'PREDICTIONS_COMPLETE.json',
        HIST/'TEST_first_read_fingerprint.json',PCE/'split_and_duplicate_audit.json',
        ROOT/'data/CUB_200_2011/images.txt',ROOT/'data/CUB_200_2011/train_test_split.txt',
        ROOT/'data/CUB_200_2011/image_class_labels.txt']


def duplicate_pairs(image_rows,field='image_sha256'):
    groups=defaultdict(list)
    for r in image_rows:groups[r[field]].append(r)
    result=[]
    for digest,group in groups.items():
        for a,b in combinations(sorted(group,key=lambda r:(r['split'],int(r['image_id']))),2):
            result.append(dict(split_a=a['split'],image_id_a=a['image_id'],split_b=b['split'],image_id_b=b['image_id'],
                cross_split=a['split']!=b['split'],class_a=a['class_id'],class_b=b['class_id'],
                label_conflict=a['class_id']!=b['class_id'],hash_kind=field,hash=digest))
    return result


def build(out):
    require(sha(ORIGIN/'TRAIN_manifest.csv')==read(ORIGIN/'TRAIN_ONLY_PREFLIGHT.json')['TRAIN_manifest_sha256'],'TRAIN manifest SHA')
    require(sha(TOP3/'evaluation/image_manifest.csv')==read(TOP3/'VAL_COMPLETE.json')['artifact_sha256']['image_manifest.csv'],'VAL manifest SHA')
    audit=read(HIST/'split_and_duplicate_audit.json')
    require(sha(HIST/'TEST_manifest.csv')==audit['TEST_manifest_sha256'],'historical TEST manifest SHA')
    seal=read(HIST/'PREDICTIONS_COMPLETE.json')['artifact_sha256']
    require(sha(HIST/'split_and_duplicate_audit.json')==seal['split_and_duplicate_audit.json'],'historical split audit seal')
    image_rows=[]
    for split,path in [('TRAIN',ORIGIN/'TRAIN_manifest.csv'),('VAL',TOP3/'evaluation/image_manifest.csv'),('TEST',HIST/'TEST_manifest.csv')]:
        for r in rows(path):
            image_rows.append(dict(split=split,image_id=str(r['image_id']),class_id=int(r['class_id']),
                physical_key=r['physical_key'],image_sha256=r['image_sha256'],
                concept_L=(r.get('concept_L')=='True') if split=='TRAIN' else False))
    fingerprint=read(HIST/'TEST_first_read_fingerprint.json')
    for name,digest in fingerprint['official_registry_sha256'].items():require(sha(ROOT/name)==digest,'official registry '+name)
    def registry(name):
        with (ROOT/'data/CUB_200_2011'/name).open() as f:
            return dict(line.strip().split(maxsplit=1) for line in f if line.strip())
    official_images,official_split,official_class=registry('images.txt'),registry('train_test_split.txt'),registry('image_class_labels.txt')
    require(len(image_rows)==11788,'three splits total 11788')
    require(len({r['image_id'] for r in image_rows})==len({r['physical_key'] for r in image_rows})==11788,'ID/path intersections')
    require({r['image_id'] for r in image_rows}==set(official_images)==set(official_split)==set(official_class),'official ID union')
    for r in image_rows:
        p=(IMAGES/r['physical_key']).resolve()
        require(p.is_relative_to(IMAGES),'path escape')
        require(official_images[r['image_id']]==r['physical_key'],'official image path')
        require(int(official_class[r['image_id']])-1==r['class_id'],'class registry')
        require(int(official_split[r['image_id']])==(0 if r['split']=='TEST' else 1),'official train/test membership')
    counts=Counter(r['split'] for r in image_rows)
    require(counts==dict(TRAIN=4796,VAL=1198,TEST=5794),'split sizes')
    duplicates=duplicate_pairs(image_rows)
    known=[r for r in duplicates if {r['image_id_a'],r['image_id_b']}=={'3340','3310'}]
    require(len(known)==1 and known[0]['hash']=='96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4','known duplicate retained')
    csv_write(out/'image_index.csv',image_rows)
    csv_write(out/'recorded_byte_duplicates.csv',duplicates,fields=['split_a','image_id_a','split_b','image_id_b',
        'cross_split','class_a','class_b','label_conflict','hash_kind','hash'])
    pairs=[]
    for a,b in [('TRAIN','TRAIN'),('VAL','VAL'),('TEST','TEST'),('TRAIN','VAL'),('TRAIN','TEST'),('VAL','TEST')]:
        exact=[r for r in duplicates if sorted([r['split_a'],r['split_b']])==sorted([a,b])]
        pairs.append(dict(split_a=a,split_b=b,recorded_SHA_duplicate_pairs=len(exact),
            evidence='existing_SHA_pinned_manifests_not_new_image_scan',pixel_duplicates='PENDING_OWNER_SCAN',
            near_duplicate_candidates='PENDING_OWNER_SCAN'))
    csv_write(out/'split_pair_coverage.csv',pairs)
    result=dict(status='COMPLETE_MANIFEST_IDENTITIES_ONLY',counts=dict(counts),unique_official_ids=11788,
        unique_paths=11788,ID_overlap=False,official_TEST_membership=True,recorded_byte_duplicate_pairs=len(duplicates),
        known_VAL_duplicate_id=3310,known_TRAIN_duplicate_id=3340,known_duplicate_class_zero_based=57,
        historical_TEST_audit=audit,new_TEST_performance_evaluation=False,new_raw_image_scan=False,
        exact_sha_is_recorded_not_newly_measured=True,pixel_and_near_duplicate_scan='PENDING_OWNER',
        manifest_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths()})
    write(out/'MANIFEST_AUDIT.json',result)
    return image_rows,result

"""OWNER-RUN image-only full scan. No model, dataset pickle, predictions or performance metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import itertools
from pathlib import Path
import time
from .common import ROOT,DEFAULT,IMAGES,Boundary,setup,read,rows,write,csv_write,sha,require
from .image_hashes import fingerprint_bytes,candidates

PROTOCOL=dict(version='cub-integrity-image-only-v1',
    file_hash='SHA256 exact bytes',pixel_hash='SHA256 of RGB+NUL+big-endian width,height+canonical decoded RGB bytes; EXIF transpose; first frame',
    phash='32x32 LANCZOS grayscale; orthonormal DCT-II low8x8; DC excluded from median and bit0 forced zero; 63 active bits',
    dhash='9x8 LANCZOS grayscale; horizontal strict right>left comparisons; 64 bits',
    horizontal_mirror=True,distances='minimum of all four original/mirrored endpoint combinations',
    phash_hamming_max=6,dhash_hamming_max=4,
    candidate_union='exact file OR exact canonical pixels OR pHash distance<=6 OR dHash distance<=4',
    comparisons='all unordered pairs, within and across all three splits; no class-conditioned filtering',
    false_positive_policy='perceptual threshold yields candidates only, never automatic confirmed near-duplicates',
    review='side-by-side full-image links plus fixed thumbnails; same original/capture with crop/edit/re-encode vs similar distinct; uncertain retained',
    thresholds_chosen_before_scan=True,thresholds_not_chosen_from_VAL_performance=True,
    new_metrics_or_supervision=False,pretrained_visual_features_used=False,
    residual_risk='crop, large viewpoint, lighting and semantic similarity may evade these hashes; pretrained/external overlap untested')


def review_gallery(out,pairs):
    from PIL import Image,ImageOps
    folder=out/'duplicate_scan';thumbs=folder/'thumbnails';thumbs.mkdir(exist_ok=True)
    involved={r['physical_key_'+side]:(r['split_'+side],r['image_id_'+side]) for r in pairs for side in ('a','b')}
    mapping={}
    for key,(split,image_id) in involved.items():
        p=thumbs/(split+'_'+str(image_id)+'.jpg')
        with Image.open(IMAGES/key) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB');image.thumbnail((320,240))
            image.save(p,quality=90)
        mapping[key]=p.relative_to(folder).as_posix()
    lines=['<!doctype html><meta charset="utf-8"><title>CUB duplicate candidate review</title>',
        '<style>body{font:14px sans-serif;max-width:1000px;margin:20px auto}article{border-top:1px solid #aaa;padding:12px}'
        '.pair{display:flex;gap:20px}figure{margin:0;width:45%}img{max-width:100%}code{overflow-wrap:anywhere}</style>',
        '<h1>CUB image-only candidate review</h1><p>All candidates are shown; no task predictions or performance labels. '
        'pHash/dHash matches are screening signals. Record decisions in a copied reviews_template.csv; do not delete uncertain rows. '
        'Click thumbnails to open the original image. TEST is inspected only for duplicate detection.</p>']
    for r in pairs:
        lines.append('<article><code>'+r['pair_id']+'</code><p>pHash distance '+str(r['phash_hamming_min'])+
            ', dHash distance '+str(r['dhash_hamming_min'])+', file exact '+str(r['exact_file'])+
            ', pixels exact '+str(r['exact_pixels'])+'</p><div class="pair">')
        for side in ('a','b'):
            key=r['physical_key_'+side]
            # Relative browser links only, no file:// URIs or external resources.
            import os
            original=Path(os.path.relpath(IMAGES/key,folder)).as_posix()
            lines.append('<figure><a href="'+html.escape(original,quote=True)+'"><img src="'+mapping[key]+'"></a><figcaption>'+
                html.escape(r['split_'+side]+':'+str(r['image_id_'+side])+' '+key)+'</figcaption></figure>')
        lines.append('</div></article>')
    (folder/'review_candidates.html').write_text('\n'.join(lines))
    csv_write(folder/'reviews_template.csv',[dict(pair_id=r['pair_id'],decision='unreviewed',reviewer='',review_date_UTC='',notes='')
        for r in pairs],fields=['pair_id','decision','reviewer','review_date_UTC','notes'])


def run(args):
    out=setup(args.run_dir);folder=out/'duplicate_scan';folder.mkdir(exist_ok=True)
    index_path=out/'image_index.csv';index=rows(index_path)
    require(len(index)==11788,'full registered manifest required')
    allowed=[index_path,out/'MANIFEST_AUDIT.json']
    image_paths=[IMAGES/r['physical_key'] for r in index]
    with Boundary(out,'OWNER_IMAGE_ONLY_SCAN',allowed,image_paths):
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}
        protocol=dict(**PROTOCOL,image_index_sha256=sha(index_path))
        write(folder/'PROTOCOL.json',protocol,immutable=True)
        if (folder/'COMPLETE.json').exists():
            seal=read(folder/'COMPLETE.json')
            for name,digest in seal['artifact_sha256'].items():require(sha(folder/name)==digest,'existing image-only scan seal '+name)
            print('REUSE_COMPLETE_IMAGE_ONLY_SCAN',folder,flush=True)
            return
        started=time.monotonic();hashes=[]
        def one(row):
            content=(IMAGES/row['physical_key']).read_bytes()
            value=fingerprint_bytes(content)
            require(value['file_SHA256']==row['image_sha256'],'image changed from old manifest '+row['split']+':'+row['image_id'])
            require(value['frames']==1,'unexpected multiframe image requires explicit audit')
            return dict(split=row['split'],image_id=row['image_id'],physical_key=row['physical_key'],**value)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for i,value in enumerate(executor.map(one,index),1):
                hashes.append(value)
                if i%512==0 or i==len(index):print(f'IMAGE_HASHES {i}/{len(index)} elapsed={time.monotonic()-started:.1f}s',flush=True)
        csv_write(folder/'image_hashes.csv',hashes)
        pairs=[]
        for stop,block in candidates(hashes,block_size=args.block_size):
            pairs.extend(block)
            if stop%512==0 or stop==len(index):print(f'PAIR_SCREEN {stop}/{len(index)} candidates={len(pairs)}',flush=True)
        fields=['pair_id','split_a','image_id_a','split_b','image_id_b','cross_split','physical_key_a','physical_key_b',
            'exact_file','exact_pixels','phash_hamming_min','dhash_hamming_min','phash_candidate','dhash_candidate','shape_a','shape_b']
        csv_write(folder/'duplicate_candidates.csv',pairs,fields)
        coverage=[]
        for a,b in [('TRAIN','TRAIN'),('VAL','VAL'),('TEST','TEST'),('TRAIN','VAL'),('TRAIN','TEST'),('VAL','TEST')]:
            selected=[r for r in pairs if sorted([r['split_a'],r['split_b']])==sorted([a,b])]
            coverage.append(dict(split_a=a,split_b=b,file_exact_pairs=sum(r['exact_file'] for r in selected),
                pixel_exact_pairs=sum(r['exact_pixels'] for r in selected),candidate_pairs=len(selected),
                nonexact_near_candidates=sum(not r['exact_file'] and not r['exact_pixels'] for r in selected)))
        csv_write(folder/'duplicate_summary.csv',coverage)
        review_gallery(out,pairs)
        require(sha(index_path)==protocol['image_index_sha256'],'manifest changed during scan')
        artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
        write(folder/'COMPLETE.json',dict(status='COMPLETE_IMAGE_ONLY_NOT_PERFORMANCE',images=len(index),
            all_unordered_pairs=len(index)*(len(index)-1)//2,candidate_pairs=len(pairs),
            exact_file_pairs=sum(r['exact_file'] for r in pairs),exact_pixel_pairs=sum(r['exact_pixels'] for r in pairs),
            manual_review_complete=False,seconds=time.monotonic()-started,artifact_sha256=artifacts,
            source_sha256=source_hashes,TEST_images_opened_only_for_duplicate_detection=True,
            raw_TEST_labels_or_predictions_read=False,class_ID_manifest_metadata_not_used_for_screening=True,
            new_TEST_performance_evaluation=False,GPU_used=False))
        print('IMAGE_ONLY_SCAN_COMPLETE',folder,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--block-size',type=int,default=64)
    args=parser.parse_args();require(args.workers>0 and args.block_size>0,'positive CPU settings');run(args)


if __name__=='__main__':main()

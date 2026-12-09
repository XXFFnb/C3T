"""Synthetic, lightweight CPU test: no real images, TEST dataset or models."""
import ast
import io
from .common import DEFAULT,PACKAGE,setup,Boundary,require,write


def main():
    out=setup(DEFAULT/'smoke')
    with Boundary(out,'SYNTHETIC_SMOKE'):
        import numpy as np
        from PIL import Image,ImageOps
        from .image_hashes import fingerprint_bytes,candidates,phash,dhash,distance,pair_id
        from .val_metrics import task_metrics
        for path in PACKAGE.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
        x=np.arange(64*80*3,dtype=np.uint16).reshape(64,80,3)
        raw=((x*17+x//31)%256).astype(np.uint8)
        image=Image.fromarray(raw)
        one,two=io.BytesIO(),io.BytesIO()
        image.save(one,format='PNG',compress_level=0);image.save(two,format='PNG',compress_level=9)
        a,b=fingerprint_bytes(one.getvalue()),fingerprint_bytes(two.getvalue())
        require(a['file_SHA256']!=b['file_SHA256'] and a['pixel_SHA256']==b['pixel_SHA256'],'same pixels different compression')
        require(a['phash']==b['phash'] and a['dhash']==b['dhash'],'hash determinism')
        mirror=ImageOps.mirror(image);stream=io.BytesIO();mirror.save(stream,format='PNG')
        c=fingerprint_bytes(stream.getvalue())
        require(a['phash']==c['phash_mirror'],'explicit mirror coverage')
        rng=np.random.default_rng(4901)
        randoms=[]
        for i in range(5):
            im=Image.fromarray(rng.integers(0,256,(30,31,3),dtype=np.uint8))
            s=io.BytesIO();im.save(s,format='PNG');randoms.append(fingerprint_bytes(s.getvalue()))
        hh=[dict(split=['TRAIN','VAL','TEST'][i%3],image_id=str(i),physical_key='synthetic_'+str(i),**v)
            for i,v in enumerate([a,b,c]+randoms)]
        actual={r['pair_id']:r for _,rr in candidates(hh,block_size=3) for r in rr}
        expected=set()
        for i,left in enumerate(hh):
            for right in hh[i+1:]:
                dp=min(distance(left[p],right[q]) for p in ('phash','phash_mirror') for q in ('phash','phash_mirror'))
                dd=min(distance(left[p],right[q]) for p in ('dhash','dhash_mirror') for q in ('dhash','dhash_mirror'))
                if dp<=6 or dd<=4 or left['file_SHA256']==right['file_SHA256'] or left['pixel_SHA256']==right['pixel_SHA256']:
                    expected.add(pair_id(left,right))
        require(set(actual)==expected,'blocked exhaustive pairs vs independent scalar bit_count')
        stats=task_metrics(np.array([0,0,1,1]),np.array([0,1,1,1]),classes=2)
        require(stats['Overall']==.75 and stats['Balanced']==.75 and abs(stats['Macro_F1']-((2/3+4/5)/2))<1e-12,'macro vs accuracy definitions')
        differences=np.array([.01,.02,-.01,.0])
        require(abs(differences.std(ddof=1)-np.sqrt(((differences-differences.mean())**2).sum()/3))<1e-12,'sample SD definition')
        write(out/'PASS.json',dict(status='PASS',synthetic_images_only=True,
            exact_pixel_reencoding=True,mirror_hash=True,all_pairs_blocked_vs_scalar=True,
            macro_F1_balanced_formulas=True,all_sources_AST_parse=True,GPU_used=False,
            original_image_or_raw_dataset_read=False))
        print('PASS: AST, synthetic byte/pixel/mirror hashes, blocked vs scalar candidate sets, task metrics, sample SD; no real data/model/GPU')


if __name__=='__main__':main()

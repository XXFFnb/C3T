"""Image-only duplicate primitives. No class labels, attributes or model features used."""
import hashlib
import struct


def phash(image):
    """63 active bits in a uint64: 32x32 gray orthonormal DCT-II, low8x8, DC excluded."""
    import numpy as np
    from PIL import Image
    gray=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float64)
    k=np.arange(8)[:,None];x=np.arange(32)[None,:]
    basis=np.cos(np.pi*(2*x+1)*k/64)*np.sqrt(2/32)
    basis[0]*=np.sqrt(.5)
    low=(basis@gray@basis.T).ravel()
    bits=low>np.median(low[1:]);bits[0]=False
    return sum(int(bit)<<i for i,bit in enumerate(bits))


def dhash(image):
    import numpy as np
    from PIL import Image
    gray=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    bits=(gray[:,1:]>gray[:,:-1]).ravel()
    return sum(int(bit)<<i for i,bit in enumerate(bits))


def fingerprint_bytes(content):
    import io
    from PIL import Image,ImageOps
    with Image.open(io.BytesIO(content)) as source:
        frames=getattr(source,'n_frames',1)
        image=ImageOps.exif_transpose(source).convert('RGB')
        width,height=image.size
        pixel=hashlib.sha256(b'RGB\0'+struct.pack('>II',width,height)+image.tobytes()).hexdigest()
        flipped=ImageOps.mirror(image)
        return dict(file_SHA256=hashlib.sha256(content).hexdigest(),pixel_SHA256=pixel,width=width,height=height,
            frames=frames,phash=f'{phash(image):016x}',phash_mirror=f'{phash(flipped):016x}',
            dhash=f'{dhash(image):016x}',dhash_mirror=f'{dhash(flipped):016x}')


def distance(a,b):
    return (int(a,16)^int(b,16)).bit_count()


def pair_id(a,b):
    endpoints=sorted([a['split']+':'+str(a['image_id']),b['split']+':'+str(b['image_id'])])
    return hashlib.sha256('|'.join(endpoints).encode()).hexdigest()[:20]


def candidates(hashes,phash_max=6,dhash_max=4,block_size=64):
    """Exhaustive all unordered image pairs; block size affects memory only, never recall at these thresholds."""
    import numpy as np
    p=np.array([int(r['phash'],16) for r in hashes],np.uint64)
    pm=np.array([int(r['phash_mirror'],16) for r in hashes],np.uint64)
    d=np.array([int(r['dhash'],16) for r in hashes],np.uint64)
    dm=np.array([int(r['dhash_mirror'],16) for r in hashes],np.uint64)
    lut=np.array([i.bit_count() for i in range(256)],np.uint8)
    def hamming(left,right):
        value=np.bitwise_xor(left[:,None],right[None,:])
        return lut[value.view(np.uint8).reshape(len(left),len(right),8)].sum(2,dtype=np.uint16)
    n=len(hashes)
    for start in range(0,n,block_size):
        stop=min(n,start+block_size)
        dp=np.minimum.reduce([hamming(a[start:stop],b) for a,b in [(p,p),(p,pm),(pm,p),(pm,pm)]])
        dd=np.minimum.reduce([hamming(a[start:stop],b) for a,b in [(d,d),(d,dm),(dm,d),(dm,dm)]])
        mask=((dp<=phash_max)|(dd<=dhash_max))&(np.arange(n)[None,:]>np.arange(start,stop)[:,None])
        positions=set(zip(*(np.nonzero(mask))))
        # Exact bytes or pixels are included regardless of perceptual thresholds.
        for local,a in enumerate(hashes[start:stop]):
            for j in range(start+local+1,n):
                b=hashes[j]
                if a['file_SHA256']==b['file_SHA256'] or a['pixel_SHA256']==b['pixel_SHA256']:positions.add((local,j))
        found=[]
        for local,j in sorted(positions):
            i=start+local;a,b=hashes[i],hashes[j]
            found.append(dict(pair_id=pair_id(a,b),split_a=a['split'],image_id_a=a['image_id'],
                split_b=b['split'],image_id_b=b['image_id'],cross_split=a['split']!=b['split'],
                physical_key_a=a['physical_key'],physical_key_b=b['physical_key'],
                exact_file=a['file_SHA256']==b['file_SHA256'],exact_pixels=a['pixel_SHA256']==b['pixel_SHA256'],
                phash_hamming_min=int(dp[local,j]),dhash_hamming_min=int(dd[local,j]),
                phash_candidate=bool(dp[local,j]<=phash_max),dhash_candidate=bool(dd[local,j]<=dhash_max),
                shape_a=f"{a['width']}x{a['height']}",shape_b=f"{b['width']}x{b['height']}"))
        yield stop,found

"""Generate local ImageNet-C-style corruptions once, with resumable files and disk guard.
Run in cccgen, not tta. imagecorruptions is not byte-equivalent to released ImageNet-C.
"""
import argparse, concurrent.futures, hashlib, importlib.metadata, inspect, json, os, random, shutil
from pathlib import Path
from imagenet_protocol import CORRUPTIONS, select, atomic_json, digest

# All randomness belongs to the generation job, not the adaptation process.
def init_worker():
    global np, Image, transform, corrupt, seed_numba
    import numpy as np
    from PIL import Image
    import torch
    torch.set_num_threads(1)
    from torchvision import transforms
    import cv2, skimage, numba
    import imagecorruptions
    import imagecorruptions.corruptions as cc
    cv2.setNumThreads(1)
    # PyPI 1.1.2 predates removal of skimage's multichannel keyword.
    gaussian=cc.gaussian
    if 'multichannel' not in inspect.signature(gaussian).parameters:
        def compatible_gaussian(*args,**kw):
            if 'multichannel' in kw:kw['channel_axis']=-1 if kw.pop('multichannel') else None
            return gaussian(*args,**kw)
        cc.gaussian=compatible_gaussian
    noise=skimage.util.random_noise
    noise_key='rng' if 'rng' in inspect.signature(noise).parameters else 'seed'
    def seeded_noise(*args,**kw):
        if noise_key not in kw:kw[noise_key]=int(np.random.randint(0,2**32-1))
        return noise(*args,**kw)
    skimage.util.random_noise=seeded_noise
    if hasattr(cc,'random_noise'):cc.random_noise=seeded_noise
    @numba.njit
    def seed_numba(s):np.random.seed(s)
    transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224)])
    corrupt=imagecorruptions.corrupt

def generate(task):
    src, dst, name, rel, min_free=task
    dst=Path(dst)
    if dst.is_file():
        # Each file is written atomically; a resumed job uses the existing bytes.
        with Image.open(dst) as im:
            if im.size!=(224,224):raise ValueError(f'Bad cached image {dst}')
            im.verify()
        return dst.stat().st_size
    if shutil.disk_usage(dst.parent).free<min_free:raise RuntimeError('Disk safety threshold reached; free more space or use a smaller NEW dataset root.')
    seed=int.from_bytes(hashlib.sha256(f'44:{name}:{rel}'.encode()).digest()[:4],'big')
    np.random.seed(seed);random.seed(seed);seed_numba(seed)
    with Image.open(src) as im:x=np.array(transform(im.convert('RGB')),dtype=np.uint8)
    y=corrupt(x,corruption_name=name,severity=5)
    if y.shape!=(224,224,3) or not np.isfinite(y).all():raise ValueError(f'Invalid corruption result: {name} {src}')
    tmp=dst.with_suffix('.part');Image.fromarray(np.clip(y,0,255).astype(np.uint8)).save(tmp,format='JPEG',quality=90)
    tmp.replace(dst)
    return dst.stat().st_size

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--val',type=Path,default=Path.home()/'data/imagenet/val');p.add_argument('--dest',type=Path,default=Path.home()/'data/imagenet_c_local10');p.add_argument('--per-class',type=int,default=10);p.add_argument('--workers',type=int,default=6);p.add_argument('--min-free-gib',type=float,default=5);a=p.parse_args()
    if not 1<=a.per_class<=50 or a.workers<1 or a.min_free_gib<2:raise ValueError('Invalid options')
    a.val=a.val.resolve();a.dest=a.dest.resolve();a.dest.mkdir(parents=True,exist_ok=True)
    items=select(a.val,a.per_class);meta={'format':'local-imagecorruptions-jpeg90-v1','severity':5,'per_class':a.per_class,'selection_seed':44,'versions':{m:importlib.metadata.version(m) for m in ('imagecorruptions','numpy','scipy','scikit-image','Pillow','torchvision','numba')},'generator_sha256':digest(__file__),'items':[list(x) for x in items]}
    plan=a.dest/'plan.json';done=a.dest/'complete.json'
    if plan.exists():
        if json.loads(plan.read_text())!=meta:raise RuntimeError('Generation plan differs; use a new destination')
    else:
        if any(a.dest.iterdir()):raise RuntimeError('Destination is nonempty without a plan; use a new directory')
        atomic_json(plan,meta)
    if done.exists():
        if json.loads(done.read_text())['plan_sha256']!=digest(plan):raise RuntimeError('Existing completed plan mismatch')
        print('Dataset already generated; reusing.',flush=True);return
    floor=int(a.min_free_gib*1024**3)
    # Validate all operators on a sample before running the full dataset.
    init_worker()
    scratch=a.dest/'operator_smoke';scratch.mkdir(exist_ok=True)
    rel=items[0][0]
    for name in CORRUPTIONS:
        f=scratch/(name+'.jpg');generate((str(a.val/rel),str(f),name,rel,floor));print('Operator OK:',name,flush=True)
    import multiprocessing as mp
    totals={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker,mp_context=mp.get_context('spawn')) as ex:
        for name in CORRUPTIONS:
            root=a.dest/name/'5'
            for rel,_ in items:(root/rel).parent.mkdir(parents=True,exist_ok=True)
            tasks=((str(a.val/rel),str(root/rel),name,rel,floor) for rel,_ in items)
            # Bound queue size to chunks of 512 rather than submit all 50k tasks at once.
            from itertools import islice
            n=0;size=0
            while True:
                block=list(islice(tasks,512))
                if not block:break
                for b in ex.map(generate,block,chunksize=8):n+=1;size+=b
                print(f'{name}: {n}/{len(items)}, {size/2**30:.2f} GiB',flush=True)
            h=hashlib.sha256()
            for rel,y in items:h.update(f'{rel}\t{y}\t{digest(root/rel)}\n'.encode())
            totals[name]={'count':n,'bytes':size,'sha256':h.hexdigest()}
    atomic_json(done,{'plan_sha256':digest(plan),'corruptions':totals});print('COMPLETE',a.dest,flush=True)
if __name__=='__main__':main()

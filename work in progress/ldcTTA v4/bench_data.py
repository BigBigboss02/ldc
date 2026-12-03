"""Dataset adapters for the unchanged V3 core. No target labels enter adaptation."""
from pathlib import Path
import hashlib, json, re, math
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, datasets, transforms
from ldc_v3 import sha, write_json

CORRUPTIONS=('gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression')
CIFAR_MEAN=(.5071,.4867,.4408); CIFAR_STD=(.2675,.2565,.2761)
IM_MEAN=(.485,.456,.406); IM_STD=(.229,.224,.225)
CIFAR_URL='https://huggingface.co/ivantv/cifar100-resnet18/resolve/main/best_model.pth'
IM_URL='https://download.pytorch.org/models/resnet50-0676ba61.pth'

def spec(dataset):
    return (100,CIFAR_MEAN,CIFAR_STD) if dataset=='cifar100_c' else (1000,IM_MEAN,IM_STD)

def download_checkpoint(a):
    if a.checkpoint.exists(): return
    if a.custom_checkpoint: raise FileNotFoundError(a.checkpoint)
    a.checkpoint.parent.mkdir(parents=True,exist_ok=True)
    url=CIFAR_URL if a.dataset=='cifar100_c' else IM_URL
    tmp=a.checkpoint.with_suffix('.partial')
    torch.hub.download_url_to_file(url,str(tmp),hash_prefix=None if a.dataset=='cifar100_c' else '0676ba61')
    tmp.replace(a.checkpoint)

def load_model(a,device='cpu',head=True):
    if a.dataset=='cifar100_c':
        net=models.resnet18(weights=None,num_classes=100)
        net.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
        net.maxpool=nn.Identity()
    else: net=models.resnet50(weights=None)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if 'state_dict' in state: state=state['state_dict']
    if 'model_state_dict' in state: state=state['model_state_dict']
    # Public CIFAR model uses shortcut/linear; torchvision uses downsample/fc.
    state={k.removeprefix('module.').replace('.shortcut.','.downsample.'):v for k,v in state.items()}
    state={('fc.'+k[7:] if k.startswith('linear.') else k):v for k,v in state.items()}
    net.load_state_dict(state,strict=True)
    if not head: net.fc=nn.Identity()
    return net.to(device).eval()

def normalize(a):
    _,mean,std=spec(a.dataset); return transforms.Normalize(mean,std)

def source_dataset(a,download=False):
    if a.dataset=='cifar100_c': return datasets.CIFAR100(a.data_dir,train=True,download=download,transform=transforms.ToTensor())
    if not a.imagenet_train or not a.imagenet_train.is_dir():
        raise FileNotFoundError('CCC needs ImageNet TRAIN (or a source-training-only subset with all 1000 class folders); --imagenet-train')
    ds=datasets.ImageFolder(a.imagenet_train,transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()]))
    if len(ds.classes)!=1000 or not all(re.fullmatch(r'n\d{8}',c) for c in ds.classes):
        raise ValueError('Expected 1000 ImageNet synset folders in source train')
    return ds

def source_indices(a,ds):
    if a.dataset=='cifar100_c': return list(range(len(ds)))
    rng=np.random.default_rng(44); y=np.asarray(ds.targets); out=[]
    for c in range(1000):
        ids=np.flatnonzero(y==c)
        if len(ids)<a.source_per_class: raise ValueError(f'Class {c} has only {len(ids)} source images; expected {a.source_per_class}')
        out.extend(sorted(rng.choice(ids,a.source_per_class,replace=False).tolist()))
    return out

def source_identity(a,ds,ids):
    if a.dataset=='cifar100_c':
        # CIFAR torchvision checks archive integrity. Record the data bytes used.
        digest=hashlib.sha256(ds.data.tobytes()+np.asarray(ds.targets,dtype=np.int64).tobytes()).hexdigest()
    else:
        h=hashlib.sha256()
        for i in ids:
            p,y=ds.samples[i]; p=Path(p); h.update(f'{p.relative_to(a.imagenet_train)}\t{y}\t{p.stat().st_size}\n'.encode())
        digest=h.hexdigest()
    return dict(dataset=a.dataset,checkpoint_sha256=sha(a.checkpoint),normalization=spec(a.dataset)[1:],
                source_count=len(ids),source_identity=digest,torch=str(torch.__version__))

@torch.no_grad()
def prepare(a,device):
    download_checkpoint(a); ds=source_dataset(a,download=True); ids=source_indices(a,ds)
    ident=json.loads(json.dumps(source_identity(a,ds,ids)))
    cache=a.root/'source_prototypes.pt'; cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists():
        result=torch.load(cache,map_location='cpu',weights_only=True)
        if result['identity']!=ident: raise ValueError('Source cache identity differs; use a new root')
        return cache
    model=load_model(a,device,head=True); enc=load_model(a,device,head=False); norm=normalize(a)
    c=spec(a.dataset)[0]; count=torch.zeros(c,device=device); sums=None; correct=0; n=0
    loader=DataLoader(Subset(ds,ids),batch_size=128,num_workers=a.workers,shuffle=False,pin_memory=True)
    # Use one feature forward and the original FC for a basic source sanity statistic.
    for x,y in loader:
        x=norm(x.to(device)); y=y.to(device); z=enc(x)
        if sums is None: sums=torch.zeros(c,z.shape[1],device=device)
        sums.index_add_(0,y,z); count.index_add_(0,y,torch.ones_like(y,dtype=count.dtype))
        correct+=int((model.fc(z).argmax(1)==y).sum()); n+=len(y)
    if (count==0).any(): raise ValueError('Missing source classes')
    proto=sums/count[:,None]; assert torch.isfinite(proto).all()
    tmp=cache.with_suffix('.tmp'); torch.save(dict(identity=ident,prototypes=proto.cpu(),source_accuracy=correct/n),tmp); tmp.replace(cache)
    print(f'Source train/subset accuracy {correct/n:.2%}; {n} images, {tuple(proto.shape)} prototypes',flush=True)
    write_json(a.root/'source_provenance.json',dict(**ident,source_accuracy=correct/n,counts=count.cpu().int().tolist()))
    return cache

class Corruption(Dataset):
    def __init__(self,path,labels,ids,severity):
        self.x=np.load(path,mmap_mode='r',allow_pickle=False); self.y=labels; self.ids=ids; self.start=(severity-1)*10000
        if self.x.shape!=(50000,32,32,3): raise ValueError(f'Unexpected shape: {path} {self.x.shape}')
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        k=int(self.ids[i]); return torch.from_numpy(self.x[self.start+k].copy()).permute(2,0,1).float()/255.,int(self.y[k])

def cifar_ids(a,seed):
    ids=np.random.default_rng(44).permutation(10000)
    ids=ids[:500] if a.smoke else (ids if a.full_cifar else ids[500:])
    rng=np.random.default_rng(seed)
    for name in (CORRUPTIONS[:2] if a.smoke else CORRUPTIONS):
        yield name,rng.permutation(ids)[:128] if a.smoke else rng.permutation(ids)

def ccc_name(a,seed): return f'baseline_0_transition+speed_{a.speed}_seed_{seed}'
def ccc_shards(a,seed):
    root=a.ccc_root/ccc_name(a,seed); shards=sorted(root.glob('serial_*.tar'))
    if not shards: raise FileNotFoundError(f'No official CCC shards: {root}')
    for i,p in enumerate(shards):
        if p.name!=f'serial_{i:05d}.tar': raise ValueError(f'CCC shards missing or not contiguous at {i}: {p}')
    return shards

def stream(a,seed):
    if a.dataset=='cifar100_c':
        y=np.load(a.data_dir/'CIFAR-100-C'/'labels.npy',allow_pickle=False)
        if y.shape==(50000,):
            if not all(np.array_equal(y[:10000],y[i:i+10000]) for i in range(0,50000,10000)): raise ValueError('CIFAR labels disagree across severity')
            y=y[:10000]
        if y.shape!=(10000,) or y.min()!=0 or y.max()!=99: raise ValueError('Unexpected CIFAR-100-C labels')
        for name,ids in cifar_ids(a,seed):
            ds=Corruption(a.data_dir/'CIFAR-100-C'/f'{name}.npy',y,ids,5)
            for x,l in DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=True): yield name,x,l
    else:
        import webdataset as wds
        # Exactly the official ordering: no shuffle, no worker shard splitting.
        ds=wds.WebDataset([str(p) for p in ccc_shards(a,seed)],shardshuffle=False).decode('pil').to_tuple('input.jpg','output.cls').map_tuple(transforms.ToTensor(),lambda x:int(x))
        loader=DataLoader(ds,batch_size=a.batch_size,num_workers=0,pin_memory=True)
        limit=128 if a.smoke else a.ccc_images; seen=0
        for x,y in loader:
            n=min(len(y),limit-seen)
            if n<=0: break
            if tuple(x.shape[1:])!=(3,224,224): raise ValueError('Official CCC crops must be 224x224')
            yield f'block_{seen//50000:04d}',x[:n],y[:n]; seen+=n
            if seen==limit: break
        if seen!=limit: raise ValueError(f'Only {seen} of requested {limit} CCC observations available')

def target_identity(a,seed):
    if a.dataset=='cifar100_c':
        paths=[a.data_dir/'CIFAR-100-C'/'labels.npy']+[a.data_dir/'CIFAR-100-C'/f'{n}.npy' for n in (CORRUPTIONS[:2] if a.smoke else CORRUPTIONS)]
        plan=[(n,hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),len(ids)) for n,ids in cifar_ids(a,seed)]
    else:
        paths=ccc_shards(a,seed); plan=[ccc_name(a,seed),128 if a.smoke else a.ccc_images]
    # File sizes and paths are recorded here. For publication, archive actual dataset hashes separately.
    return dict(plan=plan,files=[(p.name,p.stat().st_size) for p in paths])

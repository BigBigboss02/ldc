"""Dataset adapters, deterministic disjoint partitions and checkpoint loading."""
import hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import datasets,transforms,models
from PIL import Image
CORRUPTIONS=('gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def transform(ds,source=False):
    if ds=='10':mean,std=(.4914,.4822,.4465),(.2471,.2435,.2616)
    elif ds=='100':mean,std=(.5071,.4867,.4408),(.2675,.2565,.2761)
    else:mean,std=(.485,.456,.406),(.229,.224,.225)
    ops=[transforms.Resize(256),transforms.CenterCrop(224)] if ds=='imagenet' and source else []
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(mean,std)])

class Npy(Dataset):
    def __init__(self,root,c,ids,ds):
        self.x=np.load(root/(c+'.npy'),mmap_mode='r');self.y=np.load(root/'labels.npy',mmap_mode='r');self.ids=ids;self.tf=transform(ds)
        if self.x.shape!=(50000,32,32,3) or len(self.y) not in (10000,50000):raise ValueError('Bad CIFAR-C shape')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        j=int(self.ids[i]);return self.tf(np.array(self.x[40000+j],copy=True)),int(self.y[j if len(self.y)==10000 else 40000+j])

class Images(Dataset):
    def __init__(self,root,items,source=False):self.root=root;self.items=items;self.tf=transform('imagenet',source)
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        p,y=self.items[i]
        with Image.open(self.root/p) as im:return self.tf(im.convert('RGB')),y

class Data:
    def __init__(self,ds,root,imagenet_c=None):
        self.ds=ds;self.root=Path(root);self.c=1000 if ds=='imagenet' else int(ds)
        if ds=='imagenet':
            self.target=Path(imagenet_c or self.root/'imagenet_c_local10');plan=self.target/'plan.json';done=self.target/'complete.json'
            m=json.loads(plan.read_text());d=json.loads(done.read_text())
            if d['plan_sha256']!=sha(plan) or m['severity']!=5 or set(d['corruptions'])!=set(CORRUPTIONS):raise ValueError('Incomplete ImageNet pilot manifest')
            by=[[] for _ in range(1000)]
            for rel,y in m['items']:by[int(y)].append((rel,int(y)))
            self.parts={k:[] for k in ('val','support','query','test')}
            for y,items in enumerate(by):
                if len(items)<10 or len(set(items))!=len(items):raise ValueError('Need >=10 unique pilot identities per class')
                random.Random(44+y).shuffle(items);n=len(items);k=max(2,n//5)
                for key,part in zip(self.parts,(items[:k],items[k:2*k],items[2*k:3*k],items[3*k:])):self.parts[key].extend(part)
            train=self.root/'imagenet/train'; classes=sorted(p.name for p in (self.root/'imagenet/val').iterdir() if p.is_dir())
            if len(classes)!=1000:raise ValueError('Expected 1000 validation synsets')
            if any(rel.split('/')[0]!=classes[y] for rel,y in m['items']):raise ValueError('ImageNet class mapping mismatch')
            items=[]
            for y,c in enumerate(classes):
                paths=sorted(p for p in (train/c).iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
                if len(paths)<50:raise ValueError(f'Need 50 source images/class: {c}')
                items.extend((str(p.relative_to(train)),y) for p in random.Random(44+y).sample(paths,50))
            self.source=Images(train,items,True);self.checkpoint=None
            self.manifest={'pilot_plan_sha256':sha(plan),'pilot_complete_sha256':sha(done),'source_items':items}
        else:
            self.target=self.root/f'CIFAR-{ds}-C';self.checkpoint=self.root/('resnet18.pt' if ds=='10' else 'cifar100_resnet18.pth')
            cls=datasets.CIFAR10 if ds=='10' else datasets.CIFAR100; folder='cifar-10-batches-py' if ds=='10' else 'cifar-100-python'
            base=next((p for p in [self.root,self.root/f'cifar{ds}',self.root/f'CIFAR-{ds}',self.root/f'cifar-{ds}'] if (p/folder).is_dir()),self.root)
            self.source=cls(str(base),train=True,download=False,transform=transform(ds))
            all_labels=np.load(self.target/'labels.npy');
            if all_labels.shape not in ((10000,),(50000,)):raise ValueError('Bad CIFAR-C labels shape')
            if len(all_labels)==50000 and not np.all(all_labels.reshape(5,10000)==all_labels[:10000]):raise ValueError('Labels differ across corruption severities')
            labels=all_labels[:10000];rng=np.random.default_rng(44);self.parts={k:[] for k in ('val','support','query','test')}
            for c in range(self.c):
                ids=rng.permutation(np.flatnonzero(labels==c)).tolist();v=500//self.c;n=1000//self.c
                for k,part in zip(self.parts,(ids[:v],ids[v:v+n],ids[v+n:v+2*n],ids[v+2*n:])):self.parts[k].extend(part)
            self.manifest={'checkpoint_sha256':sha(self.checkpoint),'target_files':{p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in [self.target/'labels.npy']+[self.target/(c+'.npy') for c in CORRUPTIONS]},'source_files':{p.name:sha(p) for p in (base/folder).iterdir() if p.is_file()}}
        assert len(set(x for v in self.parts.values() for x in v))==sum(map(len,self.parts.values()))
        if ds!='imagenet' and [len(self.parts[k]) for k in ('val','support','query','test')]!=[500,1000,1000,7500]:raise ValueError('Unexpected CIFAR partition sizes')
        self.manifest['parts']=self.parts;self.manifest['dataset']=ds
    def model(self,device):
        if self.ds=='imagenet':m=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            m=models.resnet18(weights=None,num_classes=self.c);m.conv1=nn.Conv2d(3,64,3,1,1,bias=False)
            if self.ds=='100':m.maxpool=nn.Identity()
            w=torch.load(self.checkpoint,map_location='cpu',weights_only=True)
            for k in ('state_dict','model_state_dict'):
                if k in w:w=w[k]
            w={k.removeprefix('module.').replace('.shortcut.','.downsample.'):v for k,v in w.items()};w={('fc.'+k[7:] if k.startswith('linear.') else k):v for k,v in w.items()};m.load_state_dict(w,strict=True)
        m=m.to(device).eval();fc=m.fc;m.fc=nn.Identity();return m,fc
    def loader(self,part,c=None,seed=None,workers=2,batch=64,cap=None):
        if part=='source':ds=self.source
        else:
            ids=list(self.parts[part]);
            if seed is not None:random.Random(f'{seed}:{c}').shuffle(ids)
            if cap:ids=ids[:cap]
            ds=Images(self.target/c/'5',ids) if self.ds=='imagenet' else Npy(self.target,c,ids,self.ds)
        return DataLoader(ds,batch_size=batch,shuffle=False,num_workers=workers,pin_memory=torch.cuda.is_available())

@torch.no_grad()
def means(net,loader,classes,device):
    sums=None;counts=torch.zeros(classes,device=device)
    for x,y in loader:
        z=net(x.to(device));y=y.to(device)
        if sums is None:sums=torch.zeros(classes,z.shape[1],device=device)
        sums.index_add_(0,y,z);counts.index_add_(0,y,torch.ones_like(y,dtype=torch.float))
    if (counts==0).any():raise ValueError('Missing source/oracle class')
    return sums/counts[:,None],counts

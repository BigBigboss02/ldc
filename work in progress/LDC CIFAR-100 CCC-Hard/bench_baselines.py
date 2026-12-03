"""Use native upstream adaptation methods and the original V3 sidecar."""
import inspect, sys
from pathlib import Path
import subprocess
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from bench_data import spec, load_model, normalize, source_dataset

EXPECTED_COMMIT='8b2ed63255d906b6b0afaefc6ae630b9ec4bdaa1'
METHODS=('source','bn_adapt','tent','eata','sar','roid','cotta','rdumb')

class PixelInputModel(nn.Module):
    def __init__(self,net,a):
        super().__init__(); self.net=net; self.normalize=normalize(a)
        self.model_preprocess=transforms.Compose([transforms.ToTensor()])
    def forward(self,x): return self.net(self.normalize(x))

def revision(a):
    rev=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(a.repo),'status','--porcelain','--untracked-files=no'],text=True).strip(): raise RuntimeError('Tracked upstream files modified')
    if rev!=EXPECTED_COMMIT and not a.allow_new_upstream: raise RuntimeError(f'Expected prior baseline commit {EXPECTED_COMMIT}; found {rev}. Use matching checkout or explicitly allow new upstream.')
    return rev

def configure(a,method,seed,device):
    model=PixelInputModel(load_model(a,device),a).to(device)
    if method in ('source','bn_adapt'):
        model.eval().requires_grad_(False)
        if method=='bn_adapt':
            for mod in model.modules():
                if isinstance(mod,nn.BatchNorm2d): mod.train()
        return model,dict(method=method,batch_size=a.batch_size)
    # Official code uses top-level imports, keep its project path before site packages.
    path=a.repo/'classification'; sys.path.insert(1,str(path))
    from conf import cfg as defaults
    from methods.tent import Tent
    from methods.eata import EATA
    from methods.sar import SAR
    from methods.roid import ROID
    from methods.cotta import CoTTA
    import methods.eata as em
    from bench_data import CORRUPTIONS, ccc_name
    cfg=defaults.clone(); cfg.defrost()
    dataset='cifar100_c' if a.dataset=='cifar100_c' else 'ccc'
    filename='rdumb' if method=='rdumb' else method
    cfg.merge_from_file(str(path/'cfgs'/dataset/(filename+'.yaml')))
    original_batch=cfg.TEST.BATCH_SIZE
    cfg.MODEL.ARCH='resnet18' if dataset=='cifar100_c' else 'resnet50'
    cfg.MODEL.CKPT_PATH=str(a.checkpoint); cfg.MODEL.USE_CLIP=False; cfg.MODEL.EPISODIC=False
    if method!='rdumb': cfg.MODEL.RESET_AFTER_NUM_UPDATES=0
    cfg.SETTING='continual'; cfg.DATA_DIR=str(a.data_dir); cfg.RNG_SEED=seed
    cfg.DETERMINISM=True; cfg.MIXED_PRECISION=False; cfg.CUDNN.BENCHMARK=False
    cfg.TEST.BATCH_SIZE=a.batch_size; cfg.TEST.NUM_WORKERS=a.workers; cfg.SOURCE.NUM_WORKERS=a.workers
    cfg.CORRUPTION.DATASET=dataset; cfg.CORRUPTION.TYPE=list(CORRUPTIONS) if dataset=='cifar100_c' else [ccc_name(a,seed)]
    cfg.CORRUPTION.SEVERITY=[5]
    if cfg.OPTIM.STEPS!=1: raise ValueError('Expected one native optimizer step per batch')
    cfg.freeze()
    # Fisher data are explicitly source training examples; do not use target CCC
    # or test CIFAR IDs. Match configured count, use a deterministic random subset.
    # This is a loader compatibility adaptation (not a reimplementation of EATA).
    def source_loader(*args,**kw):
        ds=source_dataset(a,download=False); k=int(kw.get('num_samples',cfg.SOURCE.NUM_SAMPLES)); k=min(k,len(ds)) if k>0 else len(ds)
        rng=torch.Generator().manual_seed(seed); ids=torch.randperm(len(ds),generator=rng)[:k].tolist()
        subset=Subset(ds,ids)
        return subset,DataLoader(subset,batch_size=int(kw.get('batch_size',a.batch_size)),shuffle=False,num_workers=a.workers,pin_memory=True)
    em.get_source_loader=source_loader
    classes=dict(tent=Tent,eata=EATA,sar=SAR,roid=ROID,cotta=CoTTA,rdumb=EATA)
    adapter=classes[method](cfg,model,num_classes=spec(a.dataset)[0])
    return adapter,dict(config_yaml=cfg.dump(),upstream_batch_size=original_batch,actual_batch_size=a.batch_size,optimizer=type(adapter.optimizer).__name__)

def native_encoder(adapter,method):
    wrapped=adapter if method in ('source','bn_adapt') else (adapter.model_ema if method=='cotta' else adapter.model)
    if not hasattr(wrapped,'net'): raise TypeError(f'Unexpected native model wrapper for {method}')
    return wrapped.net

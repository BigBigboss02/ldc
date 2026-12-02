"""Shared encoder trajectory; all prototype transport and oracles are read-only heads."""
import copy
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from ldc_v3 import LDC, Settings, entropy
from ldctta import Config, fit_transport


def logits(z,p,scale=10.):
    return scale*(F.normalize(z,dim=1)@F.normalize(p,dim=1).T)

class SharedTrajectory:
    """Fixed original source prototypes drive adaptation, never any oracle/transport.
    Snapshot previous has the exact pre-gradient features used for the current batch.
    Both transports use the same trajectory, not their own adaptive classifiers.
    """
    def __init__(self, net, p0, lr, freeze_bn=False, objective='proto'):
        self.fc=copy.deepcopy(net.fc).eval().requires_grad_(False)
        net.fc=nn.Identity()
        self.src=copy.deepcopy(net).eval().requires_grad_(False)
        self.driver=LDC(net,p0,Settings(encoder_lr=max(lr,1e-12)))
        self.p0=p0.detach().clone();self.v3=p0.clone();self.v4=p0.clone()
        self.lr=lr; self.freeze_bn=freeze_bn; self.objective=objective; self.steps=0
        self.cfg=Config(encoder_lr=max(lr,1e-12)); self.last_metrics={}

    def step(self,x):
        d=self.driver; self.steps+=1
        with torch.no_grad(): old=d.previous(x); source=self.src(x)
        with torch.set_grad_enabled(self.lr>0):
            d._update_moments=not self.freeze_bn
            try:z=d.net(x)
            finally:d._update_moments=False
            self.v3,m3=d.projector.transport(old,z.detach(),self.v3)
            self.v4,m4=fit_transport(source,z.detach(),self.p0,self.cfg,'g',self.steps)
            fixed=logits(z,self.p0)
            native=self.fc(z)
            q=(fixed if self.objective=='proto' else native).softmax(1)
            loss=entropy(q).mean()-.5*entropy(q.mean(0))
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite adaptation objective')
            # The previous snapshot is exactly the space in which the above heads
            # are evaluated. The next batch accounts for the impending update.
            d.save_space()
            if self.lr>0:
                d.opt.zero_grad(set_to_none=True); loss.backward(); d.opt.step()
        self.last_metrics=dict(v3_fit_mse_before=m3['projector_mse_before'],v3_fit_mse_after=m3['projector_mse_after'],
                               v4_reliability=m4['reliability'],v4_eval_mse_before=m4['eval_mse_identity'],v4_eval_mse_after=m4['eval_mse_projected'])
        return {'frozen':fixed.detach(),'v3_transport':logits(z.detach(),self.v3),'v4g_transport':logits(z.detach(),self.v4),'fc':native.detach()}

    @property
    def snapshot(self): return self.driver.previous

    @torch.no_grad()
    def score(self,z,heads):
        return {**{k:logits(z,p) for k,p in heads.items()},'fc':self.fc(z)}

@torch.no_grad()
def means(net,loader,c,device,normalize=lambda x:x):
    sums=None; count=torch.zeros(c,device=device)
    for x,y in loader:
        z=net(normalize(x.to(device,non_blocking=True))); y=y.to(device)
        if sums is None:sums=torch.zeros(c,z.shape[1],device=device)
        sums.index_add_(0,y,z);count.index_add_(0,y,torch.ones_like(y,dtype=count.dtype))
    if sums is None or (count==0).any():raise ValueError('Oracle support missing a class')
    return sums/count[:,None],count

@torch.no_grad()
def prototype_metrics(p,p0,src,tgt):
    d0=(p0-src).square().mean(); d=(p-src).square().mean()
    return dict(relative_displacement=float(((p-p0).norm(dim=1)/p0.norm(dim=1).clamp_min(1e-8)).mean()),
                source_mse=float(d),target_mse=float((p-tgt).square().mean()),
                source_cos=float(F.cosine_similarity(p,src,dim=1).mean()),target_cos=float(F.cosine_similarity(p,tgt,dim=1).mean()),
                source_mse_reduction_vs_frozen=float(1-d/d0) if d0>1e-12 else None)

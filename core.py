"""Shared prototype adaptation engine. Target labels are never an argument to step()."""
from dataclasses import dataclass, asdict, replace
from copy import deepcopy
import math
import torch
from torch import nn
import torch.nn.functional as F

@dataclass(frozen=True)
class Settings:
    lr: float = 1e-4
    temperature: float = 50.
    scale: float = 10.
    diversity: float = 1.
    geometry: str = 'euclidean'
    bn_weight: float = 0.
    projector: str = 'dense'
    projector_lr: float = 1e-4
    projector_steps: int = 5
    ridge: float = .1
    slope_cap: float = .02
    bias_cap: float = .02
    move_cap: float = .5
    temporal: float = 0.
    blend: float = 0.
    confidence: float = .8

MOVES=(0.,.1,.25,.5,.75,1.)

def mix(p0,p,w): return torch.lerp(p0,p,w)

def logits(z,p,s):
    if s.geometry=='cosine': return s.scale*F.normalize(z,dim=1)@F.normalize(p,dim=1).T
    # Class-independent ||z||^2 cancels in softmax and argmax.
    return (2*z@p.T-p.square().sum(1))/s.temperature

def entropy(q): return -(q*q.clamp_min(1e-12).log()).sum(-1)

def objective(l,s,history=None):
    q=l.softmax(1); h=entropy(q).mean(); m=q.mean(0)
    if s.temporal and history is not None:
        m=s.temporal*history+(1-s.temporal)*m
    marginal=entropy(m)
    return h-s.diversity*marginal,h,marginal,m

@torch.no_grad()
def smooth_bn(net,x,w):
    if not w:return
    hooks=[]
    def hook(m,args):
        u=args[0].float(); dims=(0,)+tuple(range(2,u.ndim)); v,mean=torch.var_mean(u,dim=dims,unbiased=False)
        delta=mean-m.running_mean
        m.running_var.mul_(1-w).add_(v,alpha=w).add_(delta.square(),alpha=w*(1-w))
        m.running_mean.lerp_(mean,w)
    try:
        for m in net.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm) and m.track_running_stats:hooks.append(m.register_forward_pre_hook(hook))
        net(x)
    finally:
        for h in hooks:h.remove()

class Engine:
    def __init__(self,net,fc,p0,s,lam):
        self.net=net.eval(); self.source=deepcopy(net).eval().requires_grad_(False); self.fc=fc.eval().requires_grad_(False)
        self.p0=p0.detach().clone(); self.p=self.p0.clone(); self.s=s; self.lam=lam; self.history=None
        net.requires_grad_(False); params=[]
        for m in net.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm) and m.affine:
                for p in (m.weight,m.bias):p.requires_grad_(True);params.append(p)
        if not params:raise ValueError('No BN affine parameters')
        self.opt=torch.optim.Adam(params,lr=s.lr)
        self.map=None
        if s.projector=='dense':
            d=p0.shape[1]; self.map=nn.Linear(d,d,device=p0.device); nn.init.eye_(self.map.weight);nn.init.zeros_(self.map.bias)
            self.mapopt=torch.optim.Adam(self.map.parameters(),lr=s.projector_lr)
    def opt_p(self):return mix(self.p0,self.p,self.lam)
    @torch.no_grad()
    def predict(self,x,mus):
        z=self.net(x); return z, {str(mu):logits(z,mix(self.p0,self.p,mu),self.s) for mu in mus}
    def transport(self,u,z):
        s=self.s
        if self.map is not None:
            for _ in range(s.projector_steps):
                loss=(self.map(u)-z).square().sum(1).mean();self.mapopt.zero_grad(set_to_none=True);loss.backward();self.mapopt.step()
            with torch.no_grad():return self.map(self.p0),float((self.map(u)-z).square().mean()),1.
        with torch.no_grad():
            # Alternating held-out pairs, source anchored diagonal regression.
            a,b=u[::2],z[::2]; v,w=u[1::2],z[1::2]
            if len(v)==0:return self.p0.clone(),float((u-z).square().mean()),0.
            center=a.mean(0); dx=a-center; dy=b-a; bias=dy.mean(0)
            slope=(dx*(dy-bias)).mean(0)/(dx.square().mean(0)+s.ridge)
            slope=slope.clamp(-s.slope_cap,s.slope_cap); cap=s.bias_cap*a.square().mean(0).sqrt().clamp_min(1e-6)
            bias=torch.maximum(torch.minimum(bias,cap),-cap)
            def f(x):return x+(x-center)*slope+bias
            e0=(v-w).square().mean(); e1=(f(v)-w).square().mean(); r=(1-e1/e0.clamp_min(1e-12)).clamp(0,1) if e0>1e-12 else e0*0
            if F.cosine_similarity(f(v),w).mean()<F.cosine_similarity(v,w).mean():r=r*0
            delta=r*(f(self.p0)-self.p0); factor=(s.move_cap*self.p0.norm(dim=1)/delta.norm(dim=1).clamp_min(1e-12)).clamp(max=1)
            return self.p0+delta*factor[:,None],float(e1),float(r)
    def step(self,x,measure=False,rotation=False,transport=True,pre=None,source_features=None):
        s=self.s; pold=self.opt_p().detach(); hist=self.history
        with torch.no_grad():
            zpre=self.net(x) if pre is None else pre.detach()
            u=(self.source(x) if source_features is None else source_features.detach()) if transport else None
        smooth_bn(self.net,x,s.bn_weight)
        z=self.net(x); l=logits(z,pold,s); loss,h,m,mem=objective(l,s,hist)
        # Temporal history is held fixed for all within-step diagnostic evaluations.
        self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();self.history=mem.detach()
        with torch.no_grad():zpost=self.net(x)
        if transport:
            proj,err,rel=self.transport(u,zpost);self.p=proj.detach().clone()
        else:proj=self.p0;err=0.;rel=0.
        with torch.no_grad():
            if s.blend and transport:
                conf,pred=logits(zpost,proj,s).softmax(1).max(1)
                for c in pred[conf>=s.confidence].unique():
                    mask=(pred==c)&(conf>=s.confidence);self.p[c]=torch.lerp(proj[c],zpost[mask].mean(0),s.blend)
            if not torch.isfinite(self.p).all() or not torch.isfinite(zpost).all():raise FloatingPointError('Nonfinite adaptation state')
            basic=dict(projector_mse=err,reliability=rel,prototype_displacement=float((self.p-self.p0).norm(dim=1).mean()),feature_displacement=float((zpost-z.detach()).norm(dim=1).mean()))
            if not measure:return basic
            stages={'before':(zpre,pold),'after_bn':(z.detach(),pold),'after_encoder':(zpost,pold),'after_projection':(zpost,mix(self.p0,proj,self.lam)),'after_blend':(zpost,self.opt_p())}
            out=dict(basic);self.diagnostic_predictions={}
            for key,(f,p) in stages.items():
                ll=logits(f,p,s);self.diagnostic_predictions[key]=ll.argmax(1);o,hh,mm,_=objective(ll,s,hist); top=ll.topk(2,dim=1).values
                out.update({key+'_loss':float(o),key+'_entropy':float(hh),key+'_marginal':float(mm),key+'_margin':float((top[:,0]-top[:,1]).mean())})
            gain=out['after_bn_loss']-out['after_encoder_loss']; reverse=out['after_projection_loss']-out['after_encoder_loss']
            out.update(encoder_gain=gain,projection_reversal=reverse,cancellation_ratio=reverse/gain if gain>1e-6 else None,projector_mse=err,reliability=rel,prototype_displacement=float((self.p-self.p0).norm(dim=1).mean()),feature_displacement=float((zpost-z.detach()).norm(dim=1).mean()))
            if rotation:out.update(isometry(z.detach(),zpost))
            return out

@torch.no_grad()
def isometry(u,z):
    # Fit translation and orthogonal map on half the batch, evaluate on disjoint pairs.
    # Orthogonal map operates in joint span of centered fit pairs; identity outside.
    if len(u)<8:return {}
    a,b=u[::2],z[::2];v,w=u[1::2],z[1::2]; ma,mb=a.mean(0),b.mean(0); delta=mb-ma
    basis=torch.linalg.qr(torch.cat((a-ma,b-mb)).T,mode='reduced').Q
    x=(a-ma)@basis;y=(b-mb)@basis; U,_,Vh=torch.linalg.svd(x.T@y,full_matrices=False);R=U@Vh
    centered=v-ma; rot=centered+((centered@basis)@R-centered@basis)@basis.T+mb
    e=(v-w).square().mean();et=(v+delta-w).square().mean();er=(rot-w).square().mean()
    return dict(isometry_identity_mse=float(e),isometry_translation_mse=float(et),isometry_rotation_mse=float(er),translation_fraction=float(1-et/e) if e>1e-12 else None,isometry_fraction=float(1-er/e) if e>1e-12 else None)

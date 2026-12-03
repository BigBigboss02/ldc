"""Eight exploratory ldcTTA variants, all sharing the verified V3 BN/optimizer code.
No labels enter this module. Source-anchored fitting uses one frozen source encoder.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch.nn import functional as F
from ldc_v3 import LDC, Settings, entropy

METHODS=tuple('ldcTTAv4'+x for x in 'abcdefgh')

@dataclass(frozen=True)
class Config:
    encoder_lr: float=5e-6
    temperature: float=10.
    diversity_weight: float=.5
    ridge: float=.1
    buffer_size: int=512
    rank: int=8
    geometry_weight: float=.1
    temporal_momentum: float=.95
    pseudo_confidence: float=.8
    pseudo_weight: float=.1
    # These caps are absolute source-to-current corrections, not V3's per-step 1% cap.
    slope_cap: float=.5
    shift_cap: float=.5
    displacement_cap: float=.5

    def __post_init__(self):
        if not (self.encoder_lr>0 and self.temperature>0 and self.diversity_weight>=0 and self.ridge>0
                and self.buffer_size>=64 and self.rank>=1 and self.geometry_weight>=0
                and 0<=self.temporal_momentum<1 and .5<=self.pseudo_confidence<1
                and 0<=self.pseudo_weight<=1 and 0<self.slope_cap<1 and self.shift_cap>0 and self.displacement_cap>0):
            raise ValueError('Invalid configuration')


def cosine_error(x,y):
    return (1-F.cosine_similarity(x,y,dim=1,eps=1e-8)).mean()


def cap_move(p,delta,cap):
    lim=cap*p.norm(dim=1,keepdim=True).clamp_min(1e-8)
    factor=(lim/delta.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
    return delta*factor,(factor<1).float().mean()


@torch.no_grad()
def fit_transport(old,new,p0,cfg,variant,step):
    """Return source-anchored prototypes. Holdout is never used to fit coefficients.
    Geometry regularization refines the diagonal fit on fitting pairs only.
    Low rank uses a randomized cross-covariance subspace then exact ridge in that subspace.
    """
    gated=variant in 'bdefgh'; n=len(old)
    if n<4 or old.shape!=new.shape: raise ValueError('Expected at least four paired features')
    if not all(torch.isfinite(v).all() for v in (old,new,p0)): raise FloatingPointError('Invalid features')
    if gated:
        # Seeded per-step permutation; no dependence on target labels.
        gen=torch.Generator(device=old.device); gen.manual_seed(13007+step)
        order=torch.randperm(n,device=old.device,generator=gen)
        k=max(1,n//4); ev=order[:k]; tr=order[k:]
        x,y=old[tr],new[tr]; xe,ye=old[ev],new[ev]
    else:
        x,y=old,new; xe,ye=x,y
    center=x.mean(0); xc=x-center; delta=y-x; energy=x.square().mean(0)
    floor=energy.mean().clamp_min(1e-8)*.01
    rms=(energy+floor).sqrt(); bias=(delta.mean(0)/(1+cfg.ridge)).clamp(-cfg.shift_cap*rms,cfg.shift_cap*rms)
    if variant=='e':
        # Input subspace found using a random sketch of X^T Delta, not a dense fitted map.
        rank=min(cfg.rank, x.shape[1],len(x)-1)
        gen=torch.Generator(device=x.device); gen.manual_seed(4401)
        sketch=torch.randn(x.shape[1],rank,device=x.device,dtype=x.dtype,generator=gen)/math.sqrt(rank)
        basis=torch.linalg.qr(xc.T@((delta-delta.mean(0))@sketch),mode='reduced').Q
        h=xc@basis
        reg=cfg.ridge*(h.square().mean()+floor).clamp_min(1e-8)
        mat=h.T@h/len(h)+reg*torch.eye(rank,device=x.device,dtype=x.dtype)
        coeff=torch.linalg.solve(mat,h.T@(delta-delta.mean(0))/len(h))
        # Frobenius cap is an upper bound on the residual operator norm.
        coeff=coeff*(cfg.slope_cap/coeff.norm().clamp_min(1e-12)).clamp(max=1.)
        def displacement(u):return ((u-center)@basis)@coeff+bias
    else:
        a=(xc*delta).mean(0)/(xc.square().mean(0)+cfg.ridge*(energy+floor))
        a=a.clamp(-cfg.slope_cap,cfg.slope_cap)
        def displacement(u):return (u-center)*a+bias
    train0=F.mse_loss(x,y)
    scale=1.
    if variant=='f':
        # Optimize both diagonal residual vectors against alignment, geometry and ridge.
        # Normalize the geometry loss by source Gram variance, and the regression losses
        # by uncorrected drift energy. Retain the best feasible objective including identity.
        pn=F.normalize(p0,dim=1); gram=pn@pn.T
        mask=~torch.eye(len(p0),device=p0.device,dtype=torch.bool)
        geom_denom=gram[mask].var(unbiased=False).clamp_min(1e-5)
        drift_energy=train0.clamp_min(1e-10)
        def objective(aa,bb):
            pp=F.normalize(p0+(p0-center)*aa+bb*rms,dim=1)
            geom=(pp@pp.T-gram)[mask].square().mean()/geom_denom
            fit=F.mse_loss(x+(x-center)*aa+bb*rms,y)/drift_energy
            reg=((aa.square()*(energy+floor))+(bb*rms).square()).mean()/drift_energy
            return fit+cfg.geometry_weight*geom+cfg.ridge*reg
        best=(torch.zeros_like(a),torch.zeros_like(bias)); best_score=objective(*best).item()
        with torch.enable_grad():
            aa=a.detach().clone().requires_grad_(True)
            bb=(bias/rms).detach().clone().requires_grad_(True)
            opt=torch.optim.Adam([aa,bb],lr=.02)
            for k in range(6):
                obj=objective(aa,bb)
                value=obj.detach().item()
                if math.isfinite(value) and value<best_score:
                    best_score=value;best=(aa.detach().clone(),bb.detach().clone())
                if k==5 or not math.isfinite(value):break
                opt.zero_grad(set_to_none=True);obj.backward();opt.step()
                with torch.no_grad():aa.clamp_(-cfg.slope_cap,cfg.slope_cap);bb.clamp_(-cfg.shift_cap,cfg.shift_cap)
        a,bnorm=best; bias=bnorm*rms
    train_disp=displacement(x); proto_disp=displacement(p0)
    test_disp=scale*displacement(xe)
    e0=F.mse_loss(xe,ye); e1=F.mse_loss(xe+test_disp,ye)
    c0=cosine_error(xe,ye); c1=cosine_error(xe+test_disp,ye)
    reliability=1.
    if gated:
        reliability=float((1-e1/e0.clamp_min(1e-12)).clamp(0,1)) if e0>1e-12 else 0.
        # Directional safeguard for the cosine classifier.
        if c1>c0+1e-7 or cosine_error(xe+reliability*test_disp,ye)>c0+1e-7: reliability=0.
    elif e1>e0+1e-12:
        reliability=0.
    update,clipped=cap_move(p0,reliability*scale*proto_disp,cfg.displacement_cap)
    moved=p0+update
    return moved,dict(fit_images=len(x),reliability_images=len(xe) if gated else 0,
        reliability=reliability,geometry_scale=scale,fit_mse_identity=train0.item(),fit_mse_projected=F.mse_loss(x+scale*train_disp,y).item(),
        eval_mse_identity=e0.item(),eval_mse_projected=e1.item(),eval_cos_error_identity=c0.item(),eval_cos_error_projected=c1.item(),
        prototype_clipped_fraction=clipped.item(),prototype_relative_move=(update.norm(dim=1)/p0.norm(dim=1).clamp_min(1e-8)).mean().item())


class LDCTTA(LDC):
    def __init__(self,net,prototypes,cfg,method,control=False):
        if method not in METHODS: raise ValueError(method)
        # The original V3 LDC sets up the BN hooks and affine-only Adam optimizer.
        super().__init__(net,prototypes,Settings(encoder_lr=cfg.encoder_lr,temperature=cfg.temperature,
            diversity_weight=max(cfg.diversity_weight,1e-10)))
        self.cfg=cfg; self.variant=method[-1]; self.control=control
        self.register_buffer('p0',prototypes.detach().clone())
        # LDC.previous is the frozen source model; we deliberately never call save_space().
        self.old_images=None; self.old_source=None; self.marginal_ema=None; self.step_no=0
        self.projector=None

    def logits(self,z,p):return self.cfg.temperature*(F.normalize(z,dim=1)@F.normalize(p,dim=1).T)

    @torch.no_grad()
    def transport_current(self,images,z):
        cfg=self.cfg; variant=self.variant
        if self.control:
            return self.p0.clone(),dict(fit_images=0,reliability_images=0,reliability=0.,geometry_scale=0.,fit_mse_identity=0.,fit_mse_projected=0.,
                eval_mse_identity=0.,eval_mse_projected=0.,eval_cos_error_identity=0.,eval_cos_error_projected=0.,prototype_clipped_fraction=0.,prototype_relative_move=0.)
        old=self.previous(images)
        if variant in 'cde':
            # Only old examples must be re-encoded; the current features already use current BN moments.
            if self.old_images is not None:
                keep=max(0,cfg.buffer_size-len(images))
                if keep:
                    prev_images=self.old_images[-keep:]; prev_source=self.old_source[-keep:]
                    prev_z=torch.cat([self.net(chunk) for chunk in prev_images.split(128)])
                    old=torch.cat((prev_source,old)); z_fit=torch.cat((prev_z,z.detach()))
                    images=torch.cat((prev_images,images.detach()))
                else:z_fit=z.detach()
            else:z_fit=z.detach()
            self.old_images=images[-cfg.buffer_size:].detach().clone()
            self.old_source=old[-cfg.buffer_size:].detach().clone()
        else:z_fit=z.detach()
        return fit_transport(old,z_fit,self.p0,cfg,variant,self.step_no)

    @torch.no_grad()
    def pseudo_correct(self,z,p):
        # Top-two relative confidence is better scaled across class counts than a fixed 0.8
        # maximum softmax probability. Also require at least 2/C absolute posterior and >=2 samples.
        probs=self.logits(z,p).softmax(1); vals,idx=probs.topk(2,dim=1)
        conf=vals[:,0]/(vals[:,0]+vals[:,1]).clamp_min(1e-12)
        ok=(conf>=self.cfg.pseudo_confidence)&(vals[:,0]>=2./len(p))
        pred=idx[:,0]; out=p.clone(); n_classes=0
        for c in pred[ok].unique().tolist():
            mask=ok&(pred==c); n=int(mask.sum())
            if n<2:continue
            w=self.cfg.pseudo_weight*min(1.,n/4.)*float(conf[mask].mean())
            out[c]=(1-w)*p[c]+w*z[mask].mean(0); n_classes+=1
        return out,n_classes,int(ok.sum())

    def step(self,images):
        self.step_no+=1
        with torch.enable_grad():
            self._update_moments=True
            try:z=self.net(images)
            finally:self._update_moments=False
            p,metrics=self.transport_current(images,z.detach())
            pc=ps=0
            if self.variant=='h': p,pc,ps=self.pseudo_correct(z.detach(),p)
            self.prototypes.copy_(p)
            logits=self.logits(z,self.prototypes); q=logits.softmax(1)
            individual=entropy(q).mean(); avg=q.mean(0)
            if self.variant=='g':
                beta=self.cfg.temporal_momentum
                if self.marginal_ema is None: self.marginal_ema=torch.full_like(avg,1./len(avg))
                running=beta*self.marginal_ema+(1-beta)*avg
                marginal=entropy(running)
                # Preserve marginal gradient scale while using temporal distribution.
                # Forward value is true entropy, backward scaled by 1/(1-beta).
                marginal_loss=marginal.detach()+(marginal-marginal.detach())/(1-beta)
                self.marginal_ema=running.detach()
            else:marginal=entropy(avg); marginal_loss=marginal
            loss=individual-self.cfg.diversity_weight*marginal_loss
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step()
        with torch.no_grad():
            pn=F.normalize(p,dim=1); gram=pn@pn.T; mask=~torch.eye(len(p),dtype=torch.bool,device=p.device)
            metrics.update(encoder_loss=loss.item(),individual_entropy=individual.item(),marginal_entropy=marginal.item(),
                dominant_prediction_fraction=q.argmax(1).bincount(minlength=len(p)).max().item()/len(q),
                prototype_mean_offdiag_cosine=gram[mask].mean().item(),
                prototype_geometry_mse=(gram-F.normalize(self.p0,dim=1)@F.normalize(self.p0,dim=1).T)[mask].square().mean().item(),pseudo_classes=pc,pseudo_samples=ps)
        return logits.detach(),z.detach(),metrics

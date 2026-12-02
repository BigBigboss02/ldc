"""Matched CIFAR-10-C ablations. No target labels enter any adapter."""
import torch
from torch import nn
from torch.nn import functional as F
from ldc_v3 import LDC, Settings, entropy
from ldctta import LDCTTA, Config

FIXED = ('A_bn_batch_fc','B_bn_smooth_fc','C_bn_smooth_proto','D_proto_entropy','E_proto_entropy_diversity','F_ldc_v3','G_fc_entropy_diversity','V4g_transport','V4g_no_transport')
TENT = ('TENT_fixed_published_lr','TENT_fixed_v3_lr','TENT_div_fixed_v3_lr','TENT_tuned','TENT_div_tuned')

class Ablation(LDC):
    """Reuse V3's exact BN hook and Adam setup; only switch head/loss/gradient."""
    def __init__(self, net, p, name):
        super().__init__(net,p,Settings())
        self.name=name
    def step(self, images):
        grad = self.name in ('D_proto_entropy','E_proto_entropy_diversity','G_fc_entropy_diversity')
        with torch.set_grad_enabled(grad):
            self._update_moments=True
            try: z=self.net(images)
            finally: self._update_moments=False
            logits=(self.s.temperature*(F.normalize(z,dim=1) @ F.normalize(self.prototypes,dim=1).T)
                    if self.name in ('C_bn_smooth_proto','D_proto_entropy','E_proto_entropy_diversity') else z)
            q=logits.softmax(1); h=entropy(q).mean(); m=entropy(q.mean(0))
            loss=h-(0. if self.name=='D_proto_entropy' else self.s.diversity_weight)*m if grad else None
            if grad:
                self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()
        return logits.detach(),dict(individual_entropy=h.item(),marginal_entropy=m.item(),loss=loss.item() if loss is not None else None)

class CurrentBatch(nn.Module):
    """Controlled TENT-style FC head. Current batch BN, BN affine Adam only."""
    def __init__(self,net,lr=None,diversity=0.):
        super().__init__(); self.net=net.eval().requires_grad_(False); self.diversity=diversity
        params=[]
        for m in self.net.modules():
            if isinstance(m,nn.BatchNorm2d):
                m.train()
                if lr is not None:
                    m.track_running_stats=False; m.running_mean=None; m.running_var=None
                    if m.affine:
                        m.weight.requires_grad_(True); m.bias.requires_grad_(True); params.extend([m.weight,m.bias])
        self.opt=torch.optim.Adam(params,lr=lr,betas=(.9,.999),weight_decay=0.) if lr is not None else None
    def step(self,images):
        with torch.set_grad_enabled(self.opt is not None):
            logits=self.net(images); q=logits.softmax(1); h=entropy(q).mean(); m=entropy(q.mean(0)); loss=h-self.diversity*m
            if self.opt is not None:
                self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()
        return logits.detach(),dict(individual_entropy=h.item(),marginal_entropy=m.item(),loss=loss.item() if self.opt is not None else None)

class Exact(nn.Module):
    def __init__(self,method): super().__init__(); self.method=method
    def step(self,images):
        logits,_,metrics=self.method.step(images)
        return logits,metrics

def build(net,p,name,lr=None,diversity=None):
    if name=='A_bn_batch_fc':return CurrentBatch(net)
    if name.startswith('TENT_'):return CurrentBatch(net,lr,diversity)
    if name in ('C_bn_smooth_proto','D_proto_entropy','E_proto_entropy_diversity','F_ldc_v3','V4g_transport','V4g_no_transport'):
        net.fc=nn.Identity()
    if name=='F_ldc_v3':return Exact(LDC(net,p,Settings()))
    if name.startswith('V4g_'):
        # Use selected CIFAR-100-C V4g settings unchanged for cross-dataset comparison.
        return Exact(LDCTTA(net,p,Config(encoder_lr=1e-5), 'ldcTTAv4g',control=name=='V4g_no_transport'))
    if name in FIXED:return Ablation(net,p,name)
    raise ValueError(name)

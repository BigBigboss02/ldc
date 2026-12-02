import copy
import torch
from torch import nn
from ablation import FIXED, TENT, build, Ablation, CurrentBatch
from ldc_v3 import LDC, Settings

torch.manual_seed(42);torch.set_num_threads(1)
class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.body=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.BatchNorm2d(12),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten());self.fc=nn.Linear(12,10)
    def forward(self,x):return self.fc(self.body(x))
base=Tiny();p=torch.randn(10,12);xs=[torch.randn(16,3,8,8)+i/4 for i in range(6)]
for name in FIXED+TENT:
    obj=build(copy.deepcopy(base),p,name,5e-6,.5)
    for x in xs:
        pred,metrics=obj.step(x);assert pred.shape==(16,10) and torch.isfinite(pred).all()
    print('passed',name)
# E must match the original V3 path with identity transport, including optimizer states.
net=copy.deepcopy(base);net.fc=nn.Identity();ref=LDC(net,p,Settings())
class Identity(nn.Module):
    def transport(self,old,new,prototypes):return prototypes.clone(),{}
ref.projector=Identity();e=build(copy.deepcopy(base),p,'E_proto_entropy_diversity')
for x in xs:
    a,_,_=ref.step(x);b,_=e.step(x);assert torch.equal(a,b)
    for k,v in ref.net.state_dict().items():assert torch.equal(v,e.net.state_dict()[k]),k
    assert torch.equal(e.prototypes,p)
# Frozen and adapted settings do not update convolution weights; no-grad does not update affine.
for name in FIXED[:5]+('G_fc_entropy_diversity',):
    obj=build(copy.deepcopy(base),p,name);obj.step(xs[0]);assert torch.equal(obj.net.body[0].weight,base.body[0].weight)
    if name in FIXED[:3]:assert torch.equal(obj.net.body[1].weight,base.body[1].weight)
print('Exact V3 no-transport parity and frozen-weight checks passed.')

"""CPU checks of transport, BN behavior, label-free API and a synthetic stream."""
import copy
import torch
from torch import nn
from ldc_v2 import LDC, DriftCompensator, Settings, entropy

torch.manual_seed(3); torch.set_num_threads(1)
s=Settings(encoder_lr=1e-3,projector_lr=1e-2,projector_steps=10,projector_reg=0)
net=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.BatchNorm2d(12),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
p=torch.randn(10,12); model=LDC(net,p,s)
x=torch.randn(16,3,8,8)+2
before_conv=model.net[0].weight.detach().clone(); before_affine=model.net[1].weight.detach().clone()
logits,features,m=model.step(x)
assert logits.shape==(16,10) and torch.isfinite(logits).all()
assert torch.equal(before_conv,model.net[0].weight) and not torch.equal(before_affine,model.net[1].weight)
assert torch.allclose(model.previous(x),features,atol=1e-5), 'Snapshot must reproduce current pre-gradient features on same batch'
assert model.net[1].training and not model.net[1].track_running_stats and not model.previous[1].training
for i in range(4):
    logits,z,m=model.step(torch.randn_like(x)+i)
    assert torch.isfinite(logits).all()
assert entropy(torch.full((10,),.1))>entropy(torch.tensor([1.]+[0.]*9))
for kind in ('residual','linear'):
    from dataclasses import replace
    proj=DriftCompensator(12,replace(s,projector_type=kind),'cpu'); old=torch.randn(32,12); new=old+.1
    moved,b,a=proj.transport(old,new,p)
    assert a<b and moved.shape==p.shape
print('CPU selfcheck passed: affine-only updates, exact BN snapshot, projector fitting, finite predictions.')

# End-to-end runner logic against a tiny mock of the V1 interfaces; no data download.
import sys, types, tempfile
from dataclasses import dataclass
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from ldc_v2 import run_stream
@dataclass
class MockProtocol:
    corruptions: tuple=tuple(str(i) for i in range(15))
    severities: tuple=(5,)
    image_cap: int|None=None
    batch_size: int=64
class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__(); self.body=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.BatchNorm2d(12),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten()); self.fc=nn.Linear(12,10)
    def forward(self,x): return self.fc(self.body(x))
mod=types.ModuleType('model'); mod.load_source_model=lambda path,device:TinyResNet().to(device); sys.modules['model']=mod
data=types.ModuleType('data')
def stream(path,p,ids,seed,workers):
    for sev in p.severities:
        for cor in p.corruptions:
            count=min(len(ids),p.image_cap or len(ids))
            yield cor,sev,DataLoader(TensorDataset(torch.randn(count,3,8,8),torch.arange(count)%10),batch_size=p.batch_size)
data.stream_segments=stream; sys.modules['data']=data
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); cache=root/'proto.pt'; torch.save({'prototypes':torch.randn(10,12)},cache)
    result,bs,ss=run_stream(root,MockProtocol(),list(range(64)),s,cache,44,'cpu',0,'smoke',1)
    assert result['images']==128 and len(ss)==2 and len(bs)==2
    result,bs,ss=run_stream(root,MockProtocol(),list(range(64)),s,cache,101,'cpu',0,'test',1,True)
    assert result['images']==960 and len(ss)==15 and all(r['oracle_batch_mean_cosine'] is not None for r in ss)
print('Mock stream checks passed: smoke, test, observation count, oracle diagnostics.')

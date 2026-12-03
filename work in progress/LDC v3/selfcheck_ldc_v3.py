"""CPU-only checks; no original model/data downloads required."""
import sys, types, tempfile
from dataclasses import dataclass, replace
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from ldc_v3 import LDC, DriftCompensator, Settings, entropy, run_stream

torch.manual_seed(3); torch.set_num_threads(1)
s = Settings(encoder_lr=1e-3)
net = nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.BatchNorm2d(12),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
p = torch.randn(10,12)
model = LDC(net,p,s)
x = torch.randn(16,3,8,8)+2
before_conv = model.net[0].weight.detach().clone()
before_affine = model.net[1].weight.detach().clone()
with torch.no_grad():
    old_mean = model.net[1].running_mean.clone()
    old_var = model.net[1].running_var.clone()
    bv,bm = torch.var_mean(model.net[0](x),dim=(0,2,3),unbiased=False)
    w=s.bn_momentum
    expected_mean=(1-w)*old_mean+w*bm
    expected_var=(1-w)*old_var+w*bv+w*(1-w)*(bm-old_mean).square()
logits,features,m = model.step(x)
assert logits.shape==(16,10) and torch.isfinite(logits).all()
assert torch.equal(before_conv,model.net[0].weight) and not torch.equal(before_affine,model.net[1].weight)
assert torch.allclose(model.net[1].running_mean,expected_mean,atol=1e-6)
assert torch.allclose(model.net[1].running_var,expected_var,atol=1e-6)
assert torch.allclose(model.previous(x),features,atol=1e-5), 'Snapshot must reproduce pre-gradient features on same batch'
assert not model.net[1].training and not model.previous[1].training
for i in range(50):
    logits,z,m=model.step(torch.randn_like(x)+(i%5))
    assert torch.isfinite(logits).all()
    assert m['prototype_max_relative_move'] <= s.max_relative_move+1e-6
assert entropy(torch.full((10,),.1))>entropy(torch.tensor([1.]+[0.]*9))
proj=DriftCompensator(12,s,'cpu'); old=torch.randn(64,12)
new=old*1.01+.01
moved,m=proj.transport(old,new,p)
assert m['projector_mse_after'] < m['projector_mse_before']
assert moved.shape==p.shape
assert m['projector_max_scale_delta']<=s.max_scale_delta+1e-6
assert m['prototype_max_relative_move']<=s.max_relative_move+1e-6
moved,m=proj.transport(old,old,p)
assert torch.equal(moved,p)
print('CPU selfcheck passed: smoothed BN moments, exact snapshot, affine-only gradient updates, bounded transport, 50-step stream.')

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
    other,bs2,ss2=run_stream(root,MockProtocol(),list(range(64)),s,cache,101,'cpu',0,'test',1,False)
    assert result['accuracy']==other['accuracy'] and all(a['correct']==b['correct'] for a,b in zip(bs,bs2))
    assert all(r['oracle_batch_mean_cosine'] is None for r in ss2)
    result,bs,ss=run_stream(root,MockProtocol(),list(range(64)),s,cache,44,'cpu',0,'long',1,True)
    assert result['images']==4800 and len(ss)==75 and len(bs)==75
print('Mock stream checks passed: smoke, full test, long validation, oracle diagnostics leave predictions unchanged.')

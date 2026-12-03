import copy,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from torch import nn
from torchvision import models
from ldc_v3 import LDC,Settings
from ldc_v3_module import V3Sidecar,fuse,oracle_cosine
from run_benchmarks import NoTransport
from bench_data import cifar_ids,load_model,ccc_shards

torch.manual_seed(44);torch.set_num_threads(1)
class Tiny(nn.Module):
    def __init__(self):super().__init__();self.conv=nn.Conv2d(3,8,3,padding=1);self.bn=nn.BatchNorm2d(8);self.fc=nn.Identity()
    def forward(self,x):return self.fc(self.bn(self.conv(x)).relu().mean((2,3)))
for c in (100,1000):
    p=torch.randn(c,8);model=LDC(Tiny(),p,Settings());side=V3Sidecar(copy.deepcopy(model.previous),p)
    frozen=LDC(copy.deepcopy(model.previous),p,Settings());frozen.projector=NoTransport()
    for i in range(4):
        x=torch.randn(12,3,12,12)+i*.2
        q,z,_=side.step(x,model.net);r,w,m=model.step(x);frozen.step(x)
        assert q.shape==(12,c) and torch.allclose(q,r,rtol=1e-5,atol=1e-6)
        assert torch.allclose(z,w) and torch.equal(frozen.prototypes,p)
        assert m['prototype_max_relative_move']<=.010001
        assert torch.equal(fuse(r,q,0).argmax(1),r.argmax(1))
        oracle_cosine(model.prototypes,w,torch.arange(12)%c)
with tempfile.TemporaryDirectory() as d:
    root=Path(d); ck=root/'cifar.pth'
    net=models.resnet18(weights=None,num_classes=100);net.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False);net.maxpool=nn.Identity()
    torch.save({k.replace('.downsample.','.shortcut.').replace('fc.','linear.',1) if k.startswith('fc.') else k.replace('.downsample.','.shortcut.'):v for k,v in net.state_dict().items()},ck)
    a=SimpleNamespace(dataset='cifar100_c',checkpoint=ck,smoke=False,full_cifar=False)
    x=torch.rand(2,3,32,32);net.eval();loaded=load_model(a)
    assert torch.equal(net(x),loaded(x));assert load_model(a,head=False)(x).shape==(2,512)
    train=list(cifar_ids(a,101));assert len(train)==15 and all(len(ids)==9500 for _,ids in train)
    assert all(set(ids)==set(train[0][1]) for _,ids in train)
    a.smoke=True;smoke=list(cifar_ids(a,101));assert len(smoke)==2 and not set(smoke[0][1])&set(train[0][1])
    a.ccc_root=root;a.speed=2000;dr=root/'baseline_0_transition+speed_2000_seed_44';dr.mkdir()
    for i in range(2):(dr/f'serial_{i:05d}.tar').touch()
    assert len(ccc_shards(a,44))==2
    (dr/'serial_00000.tar').unlink()
    try:ccc_shards(a,44)
    except ValueError:pass
    else:raise AssertionError('Missing shard not detected')
print('Passed: 100/1000-class V3, sidecar parity, frozen transport control, CIFAR checkpoint key conversion and disjoint IDs, CCC shard order.')

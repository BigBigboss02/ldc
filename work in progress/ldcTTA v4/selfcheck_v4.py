"""CPU-only smoke for mathematics, state isolation, and data protocol."""
import torch
from torch import nn
from dataclasses import replace
from ldctta import LDCTTA,Config,METHODS,fit_transport
from run_v4 import plan,job,configs,TEST_SEEDS
from bench_data import cifar_ids
from types import SimpleNamespace
import numpy as np

torch.set_num_threads(1);torch.manual_seed(44)

def model():
    return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())

def run():
    p=torch.rand(100,16)+.05; base=Config(buffer_size=128,rank=4)
    for name in METHODS:
        net=model(); m=LDCTTA(net,p,base,name)
        frozen={k:v.clone() for k,v in m.previous.state_dict().items()}
        for i in range(5):
            x=torch.randn(64,3,8,8)+i*.25
            q,z,met=m.step(x)
            assert q.shape==(64,100) and torch.isfinite(q).all()
            assert all(torch.equal(v,m.previous.state_dict()[k]) for k,v in frozen.items())
            assert (m.prototypes-p).norm(dim=1).max()<10
            if name[-1] in 'cde':assert len(m.old_images)<=128
        control=LDCTTA(model(),p,base,name,True)
        for _ in range(2):control.step(torch.randn(64,3,8,8))
        if name[-1]!='h':assert torch.equal(control.prototypes,p)
        assert torch.isfinite(control.prototypes).all()
        assert 11<=len(configs(name))<=15
    x=torch.randn(128,16);y=x.clone();p=torch.randn(100,16)
    for v in 'abcdefgh':
        m,d=fit_transport(x,y,p,base,v,1);assert torch.allclose(m,p)
    # Positive paired transformation should be learned without labels; cap respected.
    y=x*1.1+.03
    m,d=fit_transport(x,y,p,base,'b',1);assert d['reliability']>0 and (m-p).norm()>0
    assert torch.all((m-p).norm(dim=1)<=.50001*p.norm(dim=1))
    val=job(METHODS[0],base,'long',45,2);test=job(METHODS[0],base,'test',101)
    vi=set(np.concatenate([ix for _,_,ix in plan(val)]));ti=set(np.concatenate([ix for _,_,ix in plan(test)]))
    assert len(vi)==500 and len(ti)==9500 and not vi&ti
    for s in TEST_SEEDS:
        original=list(cifar_ids(SimpleNamespace(smoke=False,full_cifar=False),s));new=list(plan(job(METHODS[0],base,'test',s)))
        assert all(n==n2 and np.array_equal(ids,ids2) for (n,ids),(_,n2,ids2) in zip(original,new))
    assert job(METHODS[0],base,'control',101,control=True)==job(METHODS[3],base,'control',101,control=True)
    assert job(METHODS[6],base,'control',101,control=True)!=job(METHODS[0],base,'control',101,control=True)
    print('PASS: all eight variants, source snapshot, buffers, no-transport controls, anchored identity/reliability/cap, candidate counts and exact V3 test ordering.')

if __name__=='__main__':run()

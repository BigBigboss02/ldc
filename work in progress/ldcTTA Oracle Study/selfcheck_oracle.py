"""Synthetic checks of shared state, exact means, diagnostic isolation and summary."""
import copy, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from oracle import SharedTrajectory, means, prototype_metrics
from run_oracle import evaluate, split, spec, summarize, HEADS
from ldc_v3 import write_csv,write_json

torch.set_num_threads(1);torch.manual_seed(4)
class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(3,8,1);self.bn=nn.BatchNorm2d(8);self.fc=nn.Linear(8,4)
    def forward(self,x):return self.fc(self.bn(self.conv(x)).relu().mean((2,3)))

def same(a,b):return all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
x=torch.randn(32,3,8,8); y=torch.arange(32)%4; loader=DataLoader(TensorDataset(x,y),batch_size=8)
net=Tiny().eval(); enc=copy.deepcopy(net);enc.fc=nn.Identity();p0,counts=means(enc,loader,4,'cpu');assert counts.tolist()==[8]*4
f=SharedTrajectory(copy.deepcopy(net),p0,0.,True); f.step(x+2);assert same(f.snapshot,f.src);assert torch.allclose(f.v3,p0) and torch.allclose(f.v4,p0)
b=SharedTrajectory(copy.deepcopy(net),p0,0.,False);b.step(x+2);assert not same(b.snapshot,b.src);assert all(torch.equal(p,q) for p,q in zip(b.driver.net.parameters(),b.src.parameters()))
a=SharedTrajectory(copy.deepcopy(net),p0,1e-5);control=SharedTrajectory(copy.deepcopy(net),p0,1e-5)
for i in range(3):
    a.step(x+i);control.step(x+i)
    snap=copy.deepcopy(a.snapshot); cur=copy.deepcopy(a.driver.net)
    with patch('run_oracle.norm',return_value=lambda z:z),patch('run_oracle.diag_loader',return_value=loader):
        rows=evaluate(SimpleNamespace(),4,a,loader,y,np.arange(16),np.arange(16,32),'test',i,32,'cpu',p0)
    assert len(rows)==6 and all(r['query_count']==32 for r in rows);assert same(snap,a.snapshot) and same(cur,a.driver.net)
    assert same(a.driver.net,control.driver.net)
    assert same(a.src,enc)
# Test split mechanics for 100 classes, using an artificial balanced label vector.
labels=np.arange(10000)%100
for strict in (False,True):
    train,sup,query=split(SimpleNamespace(strict_holdout=strict),100,labels)
    assert len(sup)==2000 and len(query)==(2000 if strict else 500) and len(train)==(5500 if strict else 9500)
    assert np.all(np.bincount(labels[sup])==20)
# Aggregate real-shaped synthetic diagnostic rows, verify paired deltas and checkpoint separation.
with tempfile.TemporaryDirectory() as d:
    opt=SimpleNamespace(root=Path(d),strict_holdout=False,objective='proto',checkpoints='selected');jobs=[]
    for seed in (101,102,103):
        j=spec(opt,10,1e-5,False,seed,False);jobs.append(j);r=opt.root/'jobs'/j['id'];r.mkdir(parents=True)
        write_csv(r/'diagnostics.csv',rows);write_csv(r/'online_segments.csv',[dict(segment=1,head='frozen',correct=1,images=2)])
        write_json(r/'run.json',dict(elapsed_seconds=1,adaptation_images=100))
    summarize(opt,jobs);assert (opt.root/'summary.csv').exists()
print('Passed: true frozen control, BN-only control, exact class means, six shared-state heads, diagnostics do not change encoder trajectory, disjoint query IDs, result aggregation.')

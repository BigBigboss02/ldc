"""Synthetic CPU tests; no network, datasets or GPU required."""
import tempfile,csv,json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from dataclasses import replace
from core import *
import run

def main():
    torch.set_num_threads(1);torch.manual_seed(5)
    net=nn.Sequential(nn.Linear(8,8),nn.BatchNorm1d(8),nn.ReLU());fc=nn.Linear(8,3);p0=torch.randn(3,8);x=torch.randn(16,8)
    from copy import deepcopy
    for recipe in ('raw','conservative'):
        s=run.base('10',recipe)
        a=Engine(deepcopy(net),deepcopy(fc),p0,s,0);b=Engine(deepcopy(net),deepcopy(fc),p0,s,0)
        for i in range(4):
            a.predict(x,(0.,1.));a.step(x,measure=True,rotation=True);b.predict(x,(0.,));b.step(x,transport=False)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k])
        torch.testing.assert_close(a.p0,p0);torch.testing.assert_close(a.opt_p(),p0)
        for lam in MOVES:
            e=Engine(deepcopy(net),deepcopy(fc),p0,s,lam);o=e.step(x,True,True);assert all(v is None or torch.isfinite(torch.tensor(v)) for v in o.values());torch.testing.assert_close(e.opt_p(),mix(p0,e.p,lam))
    p=torch.randn(3,8);z=torch.randn(16,8);q,_=torch.linalg.qr(torch.randn(8,8));shift=torch.randn(8);s=Settings();torch.testing.assert_close(logits(z,p,s).softmax(1),logits(z@q+shift,p@q+shift,s).softmax(1),atol=1e-6,rtol=1e-6)
    # Exercise real execute() and aggregation with a synthetic dataset adapter.
    class Fake:
        c=3;ds='10'
        def __init__(self,*args):pass
        def model(self,dev):return deepcopy(net).to(dev),deepcopy(fc).to(dev)
        def loader(self,part,c=None,**kw):return DataLoader(TensorDataset(x,torch.arange(len(x))%3),batch_size=8)
    run.Data=Fake;run.CORRUPTIONS=('noise',)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);(root/'data/10').mkdir(parents=True);torch.save({'p0':p0},root/'data/10/source.pt');a=SimpleNamespace(root=root,data_dir=root,imagenet_c=None,workers=0,batch=8)
        for module in ('Plasticity','Exact','Cancellation','Stability','Scale'):
            jobs=[run.job(a,'10','fake',module,'test','raw',Settings(),l,(0.,1.),101,'primary') for l in (0.,1.)]
            for j in jobs:run.execute(j,'cpu')
            run.aggregate(a,module,jobs);assert (root/module/'summary.csv').is_file();assert len(list(csv.DictReader((root/module/'paired.csv').open())))==4
    print('PASS: shared trajectory, prototype immutability, interpolation, isometry, all five synthetic jobs and aggregation.')
if __name__=='__main__':main()

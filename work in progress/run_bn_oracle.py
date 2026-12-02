"""BN/affine factorial oracle diagnostic. Put beside the previous run_oracle.py.
No oracle labels or checkpoint interventions enter the adaptation trajectory.
"""
import argparse, copy, csv, fcntl, hashlib, json, os, queue, statistics as st
import subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import run_oracle as base
from ldc_v3 import LDC, Settings, entropy, seed_all, sha, write_csv, write_json
from oracle import means, logits

HERE = Path(__file__).resolve().parent
STATES = {'A_original': (False, False), 'B_bn_only': (True, False),
          'C_affine_only': (False, True), 'D_bn_affine': (True, True)}
HEADS = ('frozen', 'source_matched_bn', 'source_original_bn', 'target_oracle', 'fc')
CHECKPOINTS = (1, 5, 10, 15)

def bn_layers(net):
    return {n: m for n, m in net.named_modules() if isinstance(m, nn.BatchNorm2d)}

@torch.no_grad()
def mixed_state(original, adapted, use_bn, use_affine):
    # Both models are feature encoders with fc=Identity and no moment-update hooks.
    m = copy.deepcopy(original).eval().requires_grad_(False)
    a = bn_layers(adapted); b = bn_layers(m)
    assert a.keys() == b.keys() and b
    for name, dst in b.items():
        src = a[name]
        if use_bn:
            dst.running_mean.copy_(src.running_mean)
            dst.running_var.copy_(src.running_var)
            if dst.num_batches_tracked is not None:
                dst.num_batches_tracked.copy_(src.num_batches_tracked)
        if use_affine and dst.affine:
            dst.weight.copy_(src.weight); dst.bias.copy_(src.bias)
    return m

class Driver:
    def __init__(self, net, p0, lr):
        self.fc = copy.deepcopy(net.fc).eval().requires_grad_(False)
        net.fc = nn.Identity()
        self.original = copy.deepcopy(net).eval().requires_grad_(False)
        self.ldc = LDC(net, p0, Settings(encoder_lr=max(lr, 1e-12)))
        self.p0 = p0; self.lr = lr

    def step(self, x):
        d = self.ldc
        with torch.set_grad_enabled(self.lr > 0):
            d._update_moments = True
            try: z = d.net(x)
            finally: d._update_moments = False
            q = logits(z, self.p0).softmax(1)
            loss = entropy(q).mean() - .5 * entropy(q.mean(0))
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            # Match the preceding oracle study: pre-gradient snapshot after BN update.
            d.save_space()
            if self.lr > 0:
                d.opt.zero_grad(set_to_none=True); loss.backward(); d.opt.step()
        return z.detach()

    @property
    def snapshot(self): return self.ldc.previous

@torch.no_grad()
def evaluate(a, ds, driver, source_loader, y, support, query, name, checkpoint, seen, dev):
    nrm = base.norm(a, ds); p0 = driver.p0; start = time.monotonic()
    nets = {k: mixed_state(driver.original, driver.snapshot, bn, affine)
            for k,(bn,affine) in STATES.items()}
    src = {'A_original': p0}
    # Full source dataset, as in the preceding study. No updates to moment buffers.
    for k in list(STATES)[1:]:
        src[k] = means(nets[k], source_loader, ds, dev, nrm)[0]
    rows = []
    for k,(bn,affine) in STATES.items():
        model = nets[k]
        target, counts = means(model, base.diag_loader(a,ds,y,name,support),ds,dev,nrm)
        ps = {'frozen':p0, 'source_matched_bn':src[k],
              'source_original_bn':src['C_affine_only' if affine else 'A_original'],
              'target_oracle':target}
        totals = {h:[0,0.,0] for h in HEADS}; drift=0.; num=0
        for x,l in base.diag_loader(a,ds,y,name,query):
            x=nrm(x.to(dev,non_blocking=True)); l=l.to(dev); z=model(x)
            drift += float((z-driver.original(x)).square().mean(1).sum()); num += len(l)
            scores = {h:logits(z,p) for h,p in ps.items()}; scores['fc']=driver.fc(z)
            for h,q in scores.items():
                true=q.gather(1,l[:,None]).squeeze(1)
                other=q.masked_fill(F.one_hot(l,ds).bool(),-torch.inf).max(1).values
                t=totals[h]; t[0]+=int((q.argmax(1)==l).sum()); t[1]+=float((true-other).sum()); t[2]+=len(l)
        for h,(correct,margin,n) in totals.items():
            p=ps.get(h)
            rows.append(dict(checkpoint=checkpoint,corruption=name,adaptation_images_seen=seen,
                state=k,adapted_bn=bn,adapted_affine=affine,head=h,correct=correct,query_count=n,
                accuracy=correct/n,mean_true_margin=margin/n,query_feature_mse=drift/num,
                prototype_relative_displacement=float(((p-p0).norm(dim=1)/p0.norm(dim=1).clamp_min(1e-8)).mean()) if p is not None else None,
                prototype_target_cos=float(F.cosine_similarity(p,target,dim=1).mean()) if p is not None else None,
                prototype_target_mse=float((p-target).square().mean()) if p is not None else None,
                target_support_count=int(counts.sum()),target_min_per_class=int(counts.min()),source_support_count=50000))
    print(f'  checkpoint {checkpoint} {name}: {time.monotonic()-start:.1f}s',flush=True)
    return rows

def cache_path(a,ds): return a.oracle_root/f'cifar{ds}'/'source_prototypes.pt'

def identity(a,j):
    ds=j['dataset']; root,ck=base.paths(a,ds)
    files=[root/'labels.npy']+[root/(n+'.npy') for n in base.CORRUPTIONS]
    codes=['run_bn_oracle.py','run_oracle.py','oracle.py','ldc_v3.py','bench_data.py','ldctta.py','ldc_v3_protocol_reference.json']+(['model.py','data.py','config.py'] if ds==10 else [])
    return dict(job=j,checkpoint_sha=sha(ck),source_cache_sha=sha(cache_path(a,ds)),
        code={n:sha(HERE/n) for n in codes},target_files={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in files},
        torch=str(torch.__version__),numpy=str(np.__version__))

def run(a,j):
    ds=j['dataset']; dev='cuda:0'; seed_all(j['seed']); root=a.root/'jobs'/j['id']; marker=root/'run.json'; ident=identity(a,j)
    if marker.exists():
        prior=json.loads(marker.read_text())
        if prior['identity']!=ident or not (root/'diagnostics.csv').is_file(): raise RuntimeError('Existing job provenance mismatch; choose new --root')
        print('REUSE',j['id'],flush=True); return
    y=base.labels(a,ds); train,support,query=base.split(a,ds,y)
    p0=torch.load(cache_path(a,ds),map_location='cpu',weights_only=True)['prototypes'].to(dev)
    src_data=base.source(a,ds)
    if len(src_data)!=50000: raise RuntimeError('Expected original full source dataset')
    source_loader=base.dl(src_data,256 if ds==10 else 128,a.workers)
    driver=Driver(base.network(a,ds,dev),p0,j['lr']); rows=[]; seen=0; begin=time.monotonic()
    for i,(name,loader,nrm) in enumerate(base.stream(a,ds,train,j['seed'],j['smoke']),1):
        for x,_ in loader:
            driver.step(nrm(x.to(dev,non_blocking=True))); seen+=len(x)
        if (j['smoke'] and i==1) or (not j['smoke'] and i in CHECKPOINTS):
            rows.extend(evaluate(a,ds,driver,source_loader,y,support,query,name,i,seen,dev))
        print(f'{j["id"]}: segment {i}/15; {seen} images',flush=True)
    assert seen==(256 if j['smoke'] else 15*len(train))
    write_csv(root/'diagnostics.csv',rows)
    write_json(marker,dict(identity=ident,elapsed_seconds=time.monotonic()-begin,adaptation_images=seen,
        support_ids=support.tolist(),query_ids=query.tolist(),train_count=len(train)))

def spec(a,ds,seed,smoke):
    j=dict(dataset=ds,seed=seed,lr=a.lr,smoke=smoke,strict_holdout=a.strict_holdout)
    j['id']=f'{"smoke" if smoke else "test"}_c{ds}_{seed}_'+hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:10]
    return j

def phase(a,jobs):
    q=queue.Queue()
    for j in jobs:q.put(j)
    def worker(gpu):
        while True:
            try:j=q.get_nowait()
            except queue.Empty:return
            path=a.root/'specs'/(j['id']+'.json'); write_json(path,j)
            log=a.root/'logs'/(j['id']+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-u',str(HERE/'run_bn_oracle.py'),'--job',str(path),'--root',str(a.root),'--oracle-root',str(a.oracle_root),'--data-dir',str(a.data_dir),'--workers',str(a.workers),'--lr',str(a.lr)]
            if a.strict_holdout:cmd+=['--strict-holdout']
            print('GPU',gpu,'START',j['id'],flush=True)
            with log.open('a') as f:
                p=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=HERE,stdout=f,stderr=subprocess.STDOUT)
            if p.returncode:raise RuntimeError(f'Job {j["id"]} failed; see {log}')
            print('GPU',gpu,'DONE',j['id'],flush=True)
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(worker,g) for g in a.gpus]
        for f in futures:f.result()

def summarize(a,jobs):
    all_rows=[]; runs=[]
    for j in jobs:
        root=a.root/'jobs'/j['id']; meta=json.loads((root/'run.json').read_text()); keys={k:j[k] for k in ('dataset','seed','lr')}
        with (root/'diagnostics.csv').open() as f:all_rows.extend(dict(**keys,**r) for r in csv.DictReader(f))
        runs.append(dict(**keys,elapsed_seconds=meta['elapsed_seconds'],adaptation_images=meta['adaptation_images']))
    write_csv(a.root/'all_diagnostics.csv',all_rows);write_csv(a.root/'runs.csv',runs)
    by=defaultdict(list); ck=defaultdict(list)
    for r in all_rows:
        key=(r['dataset'],r['state'],r['head'],r['seed']);by[key].append(r)
        ck[(r['dataset'],r['state'],r['head'],r['checkpoint'],r['corruption'])].append(r)
    scores={k:sum(int(r['correct']) for r in rr)/sum(int(r['query_count']) for r in rr) for k,rr in by.items()}
    out=[]
    for ds in a.datasets:
        for k in STATES:
            for h in HEADS:
                vals=[scores[ds,k,h,s] for s in (101,102,103)]
                gains=[100*(v-scores[ds,k,'frozen',s]) for v,s in zip(vals,(101,102,103))]
                out.append(dict(dataset=ds,state=k,head=h,mean_accuracy=st.mean(vals),sample_std_accuracy=st.stdev(vals),mean_gain_vs_frozen_pp=st.mean(gains),sample_std_paired_gain_pp=st.stdev(gains),seeds=3))
    write_csv(a.root/'summary.csv',out)
    out=[]
    for (ds,k,h,cp,c),rr in ck.items():
        metrics={f'mean_{m}':st.mean(float(r[m]) for r in rr) if rr[0][m]!='' else None for m in ('accuracy','mean_true_margin','query_feature_mse','prototype_relative_displacement','prototype_target_cos','prototype_target_mse')}
        out.append(dict(dataset=ds,state=k,head=h,checkpoint=cp,corruption=c,**metrics))
    write_csv(a.root/'checkpoint_summary.csv',out)
    contrasts=[('BN effect, original affine','B_bn_only','A_original'),('BN effect, adapted affine','D_bn_affine','C_affine_only'),('affine effect, original BN','C_affine_only','A_original'),('affine effect, adapted BN','D_bn_affine','B_bn_only')]
    out=[]
    for ds in a.datasets:
        for name,k,c in contrasts:
            for h in HEADS:
                vals=[100*(scores[ds,k,h,s]-scores[ds,c,h,s]) for s in (101,102,103)]
                out.append(dict(dataset=ds,comparison=name,head=h,mean_gain_pp=st.mean(vals),sample_std_gain_pp=st.stdev(vals)))
        for k in ('B_bn_only','D_bn_affine'):
            vals=[100*(scores[ds,k,'source_original_bn',s]-scores[ds,k,'source_matched_bn',s]) for s in (101,102,103)]
            out.append(dict(dataset=ds,comparison=f'{k}: original source BN vs target BN for source means',head='source_oracle',mean_gain_pp=st.mean(vals),sample_std_gain_pp=st.stdev(vals)))
    write_csv(a.root/'paired_differences.csv',out)

def selfcheck():
    torch.manual_seed(44); torch.set_num_threads(1)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.bn=nn.BatchNorm2d(3);self.fc=nn.Linear(3,3)
        def forward(self,x):return self.fc(self.bn(x).mean((2,3)))
    m=Tiny().eval(); p=torch.randn(3,3); d=Driver(m,p,1e-2)
    x=torch.randn(8,3,4,4)+2
    d.step(x);d.step(x)
    before={k:v.clone() for k,v in d.snapshot.state_dict().items()}
    original=d.original.bn;adapted=d.snapshot.bn
    assert not torch.equal(original.running_mean,adapted.running_mean)
    assert not torch.equal(original.weight,adapted.weight)
    for k,(b,w) in STATES.items():
        net=mixed_state(d.original,d.snapshot,b,w);n=net.bn
        assert torch.equal(n.running_mean,(adapted if b else original).running_mean)
        assert torch.equal(n.running_var,(adapted if b else original).running_var)
        assert torch.equal(n.weight,(adapted if w else original).weight)
        assert torch.equal(n.bias,(adapted if w else original).bias)
        old=n.running_mean.clone();net(x);assert torch.equal(old,n.running_mean)
        assert net(x).shape==(8,3)
    assert all(torch.equal(v,d.snapshot.state_dict()[k]) for k,v in before.items())
    # Mixed D reproduces exact shared diagnostic state.
    assert torch.allclose(mixed_state(d.original,d.snapshot,True,True)(x),d.snapshot(x))
    print('PASS: all four BN/affine combinations, D snapshot parity, no BN mutation.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.home()/'results/ldctta_bn_oracle'); p.add_argument('--oracle-root',type=Path,default=Path.home()/'results/ldctta_oracle'); p.add_argument('--data-dir',type=Path,default=Path.home()/'data');p.add_argument('--workers',type=int,default=2);p.add_argument('--gpus',type=int,nargs='+',default=[0,1]);p.add_argument('--datasets',type=int,nargs='+',choices=[10,100],default=[10,100]);p.add_argument('--lr',type=float,default=5e-6);p.add_argument('--strict-holdout',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--selfcheck',action='store_true');p.add_argument('--job',type=Path);a=p.parse_args()
    if a.selfcheck:selfcheck();return
    a.root=a.root.resolve();a.oracle_root=a.oracle_root.resolve();a.data_dir=a.data_dir.resolve()
    if a.lr<=0:raise ValueError('Use positive LR to obtain adapted affine weights')
    if a.job:run(a,json.loads(a.job.read_text()));return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0:raise ValueError('Specify distinct nonnegative GPUs')
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=dict(datasets=a.datasets,lr=a.lr,strict_holdout=a.strict_holdout,oracle_root=str(a.oracle_root),data_dir=str(a.data_dir))
        path=a.root/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise RuntimeError('Plan changed; choose a different --root')
        write_json(path,plan)
        for ds in a.datasets:
            expect=base.EXPECTED_CHECKPOINT if ds==10 else base.EXPECTED100
            if sha(base.paths(a,ds)[1])!=expect:raise RuntimeError(f'CIFAR-{ds} checkpoint mismatch')
            cache=cache_path(a,ds)
            if not cache.is_file():raise FileNotFoundError(f'Requires previous oracle prototype cache: {cache}')
            # Check against the actual prior run manifest, not just filename.
            matches=list((a.oracle_root/'jobs').glob(f'test_c{ds}_*/run.json'))
            if not matches:raise RuntimeError(f'No previous CIFAR-{ds} oracle manifest found')
            old=json.loads(matches[0].read_text())['identity']
            if old['source_cache_sha']!=sha(cache) or old['checkpoint_sha']!=expect:raise RuntimeError('Prior prototype cache provenance mismatch')
            for n,h in old['code'].items():
                if sha(HERE/n)!=h:raise RuntimeError(f'Previous oracle code mismatch: {n}; use the unchanged oracle folder')
        if a.smoke:phase(a,[spec(a,ds,101,True) for ds in a.datasets]);return
        jobs=[spec(a,ds,s,False) for ds in a.datasets for s in (101,102,103)]
        phase(a,jobs);summarize(a,jobs);print('FINISHED',a.root,flush=True)

if __name__=='__main__':main()

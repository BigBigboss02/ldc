"""CIFAR-10-C / CIFAR-100-C oracle diagnostics, automatically queue two GPUs."""
import argparse, csv, fcntl, hashlib, json, os, queue, statistics as st, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from torchvision import datasets,transforms
from ldc_v3 import EXPECTED_CHECKPOINT, original_protocol, prepare_prototypes, seed_all, sha, write_csv, write_json
from bench_data import CORRUPTIONS, Corruption, load_model, normalize, prepare, CIFAR_MEAN, CIFAR_STD
from oracle import SharedTrajectory, means, prototype_metrics
HERE=Path(__file__).resolve().parent
EXPECTED100='bcea223c8de3ad52615002365a801214ee78863351bc77f43eaa42a669e6bbe1'
RATES=[0.,5e-6,1e-5,5e-5,1e-4]
HEADS=('frozen','v3_transport','v4g_transport','source_oracle','target_oracle','fc')

def paths(a,ds):
    c=int(ds); return a.data_dir/('CIFAR-10-C' if c==10 else 'CIFAR-100-C'), a.data_dir/('resnet18.pt' if c==10 else 'cifar100_resnet18.pth')

def bargs(a,ds):
    return SimpleNamespace(dataset='cifar100_c',checkpoint=paths(a,ds)[1],data_dir=a.data_dir,root=a.root/f'cifar{ds}',workers=a.workers,custom_checkpoint=True)

def norm(a,ds):
    if ds==10:
        from data import MEAN, STD
        return transforms.Normalize(MEAN,STD)
    return normalize(bargs(a,ds))

def source(a,ds):
    if ds==10:
        roots=[a.data_dir,a.data_dir/'cifar10',a.data_dir/'CIFAR-10',a.data_dir/'cifar-10']
        root=next((p for p in roots if (p/'cifar-10-batches-py').is_dir()),a.data_dir)
        return datasets.CIFAR10(str(root),train=True,download=False,transform=transforms.ToTensor())
    return datasets.CIFAR100(str(a.data_dir),train=True,download=False,transform=transforms.ToTensor())

def network(a,ds,dev):
    if ds==10:
        from model import load_source_model
        return load_source_model(paths(a,ds)[1],dev).eval()
    return load_model(bargs(a,ds),dev,head=True)

def labels(a,ds):
    y=np.load(paths(a,ds)[0]/'labels.npy',allow_pickle=False)
    if y.shape==(50000,):
        if any(not np.array_equal(y[:10000],y[i:i+10000]) for i in range(0,50000,10000)):raise ValueError('Severity labels differ')
        y=y[:10000]
    if y.shape!=(10000,) or not np.array_equal(np.unique(y),np.arange(ds)):raise ValueError('Unexpected labels')
    return y

def split(a,ds,y):
    if ds==10:
        p,s=original_protocol(); assert tuple(p.corruptions)==CORRUPTIONS
        val=np.asarray(s['validation']); test=np.asarray(s['test'])
    else:
        order=np.random.default_rng(44).permutation(10000); val,test=order[:500],order[500:]
    rng=np.random.default_rng(411)
    if a.strict_holdout:
        support=[];query=[]
        for c in range(ds):
            candidates=rng.permutation(test[y[test]==c]); n=2000//ds
            if len(candidates)<2*n:raise ValueError('Not enough diagnostic IDs')
            support.extend(candidates[:n]);query.extend(candidates[n:2*n])
        train=test[~np.isin(test,np.r_[support,query])]
    else:
        # Query identities never enter adaptation. Support labels are oracle-only,
        # but those image identities are allowed in the historical adaptation stream.
        query=val;support=[];train=test
        for c in range(ds):
            candidates=rng.permutation(test[y[test]==c]); n=2000//ds
            if len(candidates)<n:raise ValueError('Not enough diagnostic support')
            support.extend(candidates[:n])
    support=np.asarray(support,dtype=np.int64);query=np.asarray(query,dtype=np.int64)
    assert not np.intersect1d(support,query).size and not np.intersect1d(query,train).size
    if a.strict_holdout:assert not np.intersect1d(support,train).size
    return train,support,query

def dl(ds,bs,workers):
    # Isolated generator: diagnostic DataLoaders never change the global RNG.
    return DataLoader(ds,batch_size=bs,shuffle=False,num_workers=workers,pin_memory=True,generator=torch.Generator().manual_seed(998))

def diag_loader(a,ds,y,corruption,ids):
    return dl(Corruption(paths(a,ds)[0]/(corruption+'.npy'),y,ids,5),128,a.workers)

def stream(a,ds,ids,seed,smoke):
    if ds==10:
        from data import stream_segments
        from dataclasses import replace
        p,_=original_protocol()
        if smoke:p=replace(p,corruptions=tuple(p.corruptions[:2]),image_cap=128)
        for name,sev,loader in stream_segments(paths(a,ds)[0],p,ids,seed,a.workers):yield name,loader,lambda x:x
    else:
        rng=np.random.default_rng(seed); y=labels(a,ds); nrm=norm(a,ds)
        for name in (CORRUPTIONS[:2] if smoke else CORRUPTIONS):
            order=rng.permutation(ids)
            if smoke:order=order[:128]
            yield name,dl(Corruption(paths(a,ds)[0]/(name+'.npy'),y,order,5),64,a.workers),nrm

@torch.no_grad()
def evaluate(a,ds,driver,source_loader,y,support,query,corruption,checkpoint,seen,dev,p0,initial=False):
    t=time.monotonic(); nrm=norm(a,ds); snap=driver.snapshot
    # Exactly the original 50,000 source training examples (raw feature means).
    src=p0.clone() if initial else means(snap,source_loader,ds,dev,nrm)[0]
    tgt,counts=means(snap,diag_loader(a,ds,y,corruption,support),ds,dev,nrm)
    heads={'frozen':p0,'v3_transport':driver.v3,'v4g_transport':driver.v4,'source_oracle':src,'target_oracle':tgt}
    stat=defaultdict(lambda:[0,0,0.,0.]); feat_mse=feat_cos=0.; seen_q=0
    for x,l in diag_loader(a,ds,y,corruption,query):
        x=nrm(x.to(dev,non_blocking=True)); l=l.to(dev); z=snap(x); z0=driver.src(x)
        feat_mse+=float((z-z0).square().mean(1).sum());feat_cos+=float(F.cosine_similarity(z,z0,dim=1).sum());seen_q+=len(l)
        for name,q in driver.score(z,heads).items():
            true=q.gather(1,l[:,None]).squeeze(1); mask=F.one_hot(l,num_classes=ds).bool(); other=q.masked_fill(mask,-torch.inf).max(1).values
            vals=stat[name];vals[0]+=int((q.argmax(1)==l).sum());vals[1]+=len(l);vals[2]+=float((true-other).sum());vals[3]+=float((true>other).sum())
    if str(dev).startswith("cuda"):torch.cuda.synchronize()
    elapsed=time.monotonic()-t
    out=[]
    for name in HEADS:
        k,n,m,_=stat[name]; metrics=prototype_metrics(heads[name],p0,src,tgt) if name in heads else {k:None for k in prototype_metrics(p0,p0,src,tgt)}
        out.append(dict(checkpoint=checkpoint,corruption=corruption,adaptation_images_seen=seen,head=name,query_count=n,correct=k,accuracy=k/n,
                        mean_true_margin=m/n,query_feature_mse_vs_source=feat_mse/seen_q,query_feature_cos_vs_source=feat_cos/seen_q,
                        source_support_count=50000,target_support_count=int(counts.sum()),target_support_min_per_class=int(counts.min()),elapsed_checkpoint_seconds=elapsed,**metrics))
    return out

def spec(a,ds,lr,freeze,seed,smoke):
    j=dict(dataset=ds,lr=lr,freeze_bn=freeze,seed=seed,smoke=smoke,strict_holdout=a.strict_holdout,objective=a.objective,checkpoints=a.checkpoints)
    j['id']=('smoke' if smoke else 'test')+f'_c{ds}_lr{lr:g}_bn{"frozen" if freeze else "smooth"}_{seed}_'+hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:10]
    return j

def identity(a,j):
    ds=j['dataset']; root,ck=paths(a,ds); cache=a.root/f'cifar{ds}'/'source_prototypes.pt'
    files=[root/'labels.npy']+[root/(n+'.npy') for n in CORRUPTIONS]
    code=['run_oracle.py','oracle.py','ldc_v3.py','ldctta.py','bench_data.py','ldc_v3_protocol_reference.json']+(['model.py','data.py','config.py'] if ds==10 else [])
    return dict(job=j,checkpoint_sha=sha(ck),source_cache_sha=sha(cache),code={n:sha(HERE/n) for n in code},target_files={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in files},torch=str(torch.__version__),numpy=str(np.__version__))

def run(a,j):
    ds=j['dataset'];dev='cuda:0';seed_all(j['seed']); root=a.root/'jobs'/j['id']; marker=root/'run.json'; ident=identity(a,j)
    if marker.exists():
        r=json.loads(marker.read_text())
        if r['identity']!=ident or not all((root/f).is_file() for f in ('diagnostics.csv','online_segments.csv','batch_metrics.csv')):raise RuntimeError('Completed job provenance mismatch; use new --root')
        print('Reusing',j['id'],flush=True);return
    y=labels(a,ds); train,support,query=split(a,ds,y)
    if j['smoke']:query=query[:min(128,len(query))]
    p0=torch.load(a.root/f'cifar{ds}'/'source_prototypes.pt',map_location='cpu',weights_only=True)['prototypes'].to(dev)
    source_data=source(a,ds)
    if len(source_data)!=50000:raise RuntimeError('Expected all 50,000 source training examples')
    source_loader=dl(source_data,256 if ds==10 else 128,a.workers)
    driver=SharedTrajectory(network(a,ds,dev),p0,j['lr'],j['freeze_bn'],j['objective'])
    n=0;segments=[];diagnostics=[];batches=[];begin=time.monotonic()
    # Diagnostic queries are never forwarded through driver.step().
    diagnostics.extend(evaluate(a,ds,driver,source_loader,y,support,query,CORRUPTIONS[0],0,0,dev,p0,initial=True))
    for i,(name,loader,nrm) in enumerate(stream(a,ds,train,j['seed'],j['smoke']),1):
        correct=defaultdict(int);count=0
        for x,l in loader:
            x=nrm(x.to(dev,non_blocking=True));scores=driver.step(x); l=l.to(dev); n+=len(l);count+=len(l)
            for h,q in scores.items():correct[h]+=int((q.argmax(1)==l).sum())
            batches.append(dict(batch=driver.steps,corruption=name,adaptation_images_seen=n,**driver.last_metrics))
        segments.extend(dict(segment=i,corruption=name,head=h,images=count,correct=k,accuracy=k/count) for h,k in correct.items())
        if j['smoke'] or j['checkpoints']=='all' or i in (1,5,10,15):
            diagnostics.extend(evaluate(a,ds,driver,source_loader,y,support,query,name,i,n,dev,p0))
        print(f'{j["id"]} {i} {name}: {count} images, frozen online {correct["frozen"]/count:.3%}',flush=True)
    expected=256 if j['smoke'] else 15*len(train)
    if n!=expected:raise RuntimeError(f'Expected {expected}, got {n}')
    write_csv(root/'diagnostics.csv',diagnostics);write_csv(root/'online_segments.csv',segments);write_csv(root/'batch_metrics.csv',batches)
    write_json(marker,dict(identity=ident,adaptation_images=n,elapsed_seconds=time.monotonic()-begin,source_train_count=50000,support_ids=support.tolist(),query_ids=query.tolist()))

def phase(a,jobs):
    q=queue.Queue();[q.put(j) for j in jobs]
    def worker(gpu):
        while True:
            try:j=q.get_nowait()
            except queue.Empty:return
            specpath=a.root/'specs'/(j['id']+'.json');write_json(specpath,j)
            log=a.root/'logs'/(j['id']+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-u',str(HERE/'run_oracle.py'),'--job',str(specpath),'--root',str(a.root),'--data-dir',str(a.data_dir),'--workers',str(a.workers),'--objective',a.objective,'--checkpoints',a.checkpoints]
            if a.strict_holdout:cmd+=['--strict-holdout']
            print('GPU',gpu,'START',j['id'],flush=True)
            with log.open('a') as f:subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
            print('GPU',gpu,'DONE',j['id'],flush=True)
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as ex:
        fs=[ex.submit(worker,g) for g in a.gpus]
        for f in fs:f.result()

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def summarize(a,jobs):
    all_rows=[]; online=[]; run_rows=[]
    for j in jobs:
        r=a.root/'jobs'/j['id']; meta=json.loads((r/'run.json').read_text()); keys={k:j[k] for k in ('dataset','lr','freeze_bn','seed','objective')}
        all_rows.extend(dict(**keys,**x) for x in read(r/'diagnostics.csv'));online.extend(dict(**keys,**x) for x in read(r/'online_segments.csv'))
        run_rows.append(dict(**keys,elapsed_seconds=meta['elapsed_seconds'],adaptation_images=meta['adaptation_images']))
    write_csv(a.root/'all_diagnostics.csv',all_rows);write_csv(a.root/'all_online_segments.csv',online);write_csv(a.root/'runs.csv',run_rows)
    groups=defaultdict(list); checkpoints=defaultdict(list)
    for r in all_rows:
        key=tuple(r[k] for k in ('dataset','lr','freeze_bn','objective','head'));checkpoints[key+(r['checkpoint'],r['corruption'])].append(r)
        if int(r['checkpoint'])>0:groups[key+(r['seed'],)].append(r)
    seed_scores={k:sum(int(r['correct']) for r in rr)/sum(int(r['query_count']) for r in rr) for k,rr in groups.items()}
    ag=defaultdict(list)
    for k,v in seed_scores.items():ag[k[:-1]].append((k[-1],v))
    out=[]
    for k,vs in ag.items():
        gains=[100*(v-seed_scores[k[:-1]+('frozen',s)]) for s,v in vs]; vals=[v for _,v in vs]
        out.append(dict(zip(('dataset','lr','freeze_bn','objective','head'),k),mean_diagnostic_accuracy=st.mean(vals),sample_std_accuracy=st.stdev(vals) if len(vals)>1 else None,mean_gain_vs_frozen_pp=st.mean(gains),sample_std_paired_gain_pp=st.stdev(gains) if len(gains)>1 else None,seeds=len(vals)))
    write_csv(a.root/'summary.csv',out)
    out=[]
    for k,rr in checkpoints.items():
        out.append(dict(zip(('dataset','lr','freeze_bn','objective','head','checkpoint','corruption'),k),mean_accuracy=st.mean(float(r['accuracy']) for r in rr),mean_source_mse=st.mean(float(r['source_mse']) for r in rr) if rr[0]['source_mse'] else None,mean_source_cos=st.mean(float(r['source_cos']) for r in rr) if rr[0]['source_cos'] else None,mean_relative_displacement=st.mean(float(r['relative_displacement']) for r in rr) if rr[0]['relative_displacement'] else None,mean_query_feature_mse=st.mean(float(r['query_feature_mse_vs_source']) for r in rr),mean_target_mse=st.mean(float(r['target_mse']) for r in rr) if rr[0]['target_mse'] else None,mean_target_cos=st.mean(float(r['target_cos']) for r in rr) if rr[0]['target_cos'] else None,mean_true_margin=st.mean(float(r['mean_true_margin']) for r in rr),seeds=len(rr)))
    write_csv(a.root/'checkpoint_summary.csv',out)
    online_groups=defaultdict(list)
    for r in online:online_groups[tuple(r[k] for k in ('dataset','lr','freeze_bn','objective','head','seed'))].append(r)
    seed_online={k:sum(int(r['correct']) for r in rr)/sum(int(r['images']) for r in rr) for k,rr in online_groups.items()}
    grouped=defaultdict(list)
    for k,v in seed_online.items():grouped[k[:-1]].append((k[-1],v))
    online_out=[]
    for k,vs in grouped.items():
        vals=[v for _,v in vs]; gains=[100*(v-seed_online[k[:-1]+('frozen',seed)]) for seed,v in vs]
        online_out.append(dict(zip(('dataset','lr','freeze_bn','objective','head'),k),mean_online_accuracy=st.mean(vals),sample_std_accuracy=st.stdev(vals) if len(vals)>1 else None,mean_gain_vs_frozen_pp=st.mean(gains),seeds=len(vals)))
    write_csv(a.root/'online_summary.csv',online_out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'results/ldctta_oracle');p.add_argument('--data-dir',type=Path,default=Path.home()/'data');p.add_argument('--workers',type=int,default=2);p.add_argument('--gpus',type=int,nargs='+',default=[0,1]);p.add_argument('--datasets',type=int,nargs='+',choices=[10,100],default=[10,100]);p.add_argument('--objective',choices=['proto','fc'],default='proto');p.add_argument('--checkpoints',choices=['selected','all'],default='selected');p.add_argument('--strict-holdout',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--job',type=Path);a=p.parse_args();a.root=a.root.resolve();a.data_dir=a.data_dir.resolve()
    if a.job:run(a,json.loads(a.job.read_text()));return
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for full experiment')
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0:raise ValueError('Specify distinct nonnegative GPUs')
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=dict(datasets=a.datasets,strict_holdout=a.strict_holdout,objective=a.objective,checkpoints=a.checkpoints)
        manifest=a.root/'plan.json'
        if manifest.exists() and json.loads(manifest.read_text())!=plan:raise RuntimeError('Plan changed; use a new --root')
        write_json(manifest,plan)
        for ds in a.datasets:
            ck=paths(a,ds)[1]; expect=EXPECTED_CHECKPOINT if ds==10 else EXPECTED100
            if sha(ck)!=expect:raise RuntimeError(f'CIFAR-{ds} checkpoint does not match previous run')
            seed_all(44); dev=f'cuda:{a.gpus[0]}'
            if ds==10:original_protocol();prepare_prototypes(a.data_dir,a.root/'cifar10',dev,a.workers,expect)
            else:prepare(bargs(a,ds),dev)
        if a.smoke:jobs=[spec(a,ds,5e-6,False,101,True) for ds in a.datasets];phase(a,jobs);return
        jobs=[spec(a,ds,lr,freeze,seed,False) for ds in a.datasets for lr,freeze in [(r,False) for r in RATES]+[(0.,True)] for seed in (101,102,103)]
        phase(a,jobs);summarize(a,jobs);print('FINISHED',a.root,flush=True)

if __name__=='__main__':main()

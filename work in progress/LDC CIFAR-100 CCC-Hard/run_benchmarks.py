"""CIFAR-100-C and official local CCC-Hard streams, unchanged LDC V3.
Run a single job per GPU. The scheduler parallelizes across independent streams.
"""
import argparse, copy, csv, fcntl, hashlib, json, os, queue, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ldc_v3 import LDC, Settings, sha, seed_all, write_json, write_csv
from ldc_v3_module import V3Sidecar, fuse, oracle_cosine, ALPHA
from bench_data import prepare, load_model, normalize, spec, stream, target_identity
from bench_baselines import configure, native_encoder, revision, METHODS

HERE=Path(__file__).resolve().parent
ALL=('ldc','ldc_frozen',*METHODS)

class NoTransport(torch.nn.Module):
    """Matched ablation: all V3 state updates unchanged except P stays at P0."""
    @torch.no_grad()
    def transport(self,old,new,prototypes):
        mse=F.mse_loss(old,new).item()
        return prototypes.clone(),dict(projector_mse_before=mse,projector_mse_after=mse,projector_fit_accepted=0,
            projector_max_scale_delta=0.,prototype_mean_relative_move=0.,prototype_max_relative_move=0.,prototype_clipped_fraction=0.)

def run_job(a,method,seed):
    if not torch.cuda.is_available() and not a.cpu: raise RuntimeError('CUDA not available; use --cpu only for a small local check')
    device='cpu' if a.cpu else 'cuda:0'; c=spec(a.dataset)[0]; norm=normalize(a)
    cache=a.root/'source_prototypes.pt'; proto=torch.load(cache,map_location='cpu',weights_only=True)['prototypes'].to(device)
    if proto.shape[0]!=c: raise ValueError('Wrong prototype count')
    target=json.loads(json.dumps(target_identity(a,seed)))
    host=method not in ('ldc','ldc_frozen')
    rev=revision(a) if host and method not in ('source','bn_adapt') else None
    ident=dict(dataset=a.dataset,method=method,seed=seed,smoke=a.smoke,settings=asdict(Settings()),alpha=ALPHA,batch_size=a.batch_size,
        checkpoint_sha256=sha(a.checkpoint),prototype_sha256=sha(cache),target=target,upstream_commit=rev,
        torch=str(torch.__version__),code={p:sha(HERE/p) for p in ('ldc_v3.py','ldc_v3_module.py','bench_data.py','bench_baselines.py','run_benchmarks.py')})
    folder=a.root/('smoke' if a.smoke else 'jobs')/method/f'seed_{seed}'; folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'run.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['identity']!=ident or not all((folder/f).exists() for f in ('batches.csv','segments.csv')): raise RuntimeError(f'Existing incompatible result: {folder}; choose a new root')
        print(f'Reusing {method} seed {seed}',flush=True); return
    seed_all(seed)
    if host:
        side=V3Sidecar(load_model(a,device,head=False),proto,Settings())
        seed_all(seed) # sidecar construction must not perturb host RNG
        adapter,config=configure(a,method,seed,device)
        write_json(folder/'effective_config.json',config)
        # Frozen prototype comparison shares exactly the transported branch's features,
        # normalization, native predictions and fusion weight, with P0 instead of Pt.
        names=('native','module','combined','frozen_module','frozen_combined')
    else:
        model=LDC(load_model(a,device,head=False),proto,Settings())
        if method=='ldc_frozen': model.projector=NoTransport()
        names=('standalone',)
    counts={k:0 for k in names}; n_total=0; b_total=0; segments=[]; cur=None; n_seg=0; seg={k:0 for k in names}; start=time.monotonic()
    diag_sum=0.; diag_count=0; fixed_diag_sum=0.; fixed_diag_count=0
    def finish_segment():
        if not n_seg:return
        row=dict(segment=cur,images=n_seg,**{k+'_accuracy':seg[k]/n_seg for k in names},oracle_cosine=diag_sum/diag_count if diag_count else None,
            frozen_oracle_cosine=fixed_diag_sum/fixed_diag_count if fixed_diag_count else None)
        segments.append(row); print(method,seed,cur,' '.join(f'{k}={seg[k]/n_seg:.2%}' for k in names),flush=True)
    tmp=folder/'batches.partial.csv'
    with tmp.open('w',newline='') as f:
        writer=None
        for segment,x,y in stream(a,seed):
            if cur!=segment:
                finish_segment(); cur=segment; n_seg=0; seg={k:0 for k in names}; diag_sum=0.; diag_count=0; fixed_diag_sum=0.; fixed_diag_count=0
            x=x.to(device,non_blocking=True); y=y.cpu().long().view(-1)
            if host:
                with torch.no_grad():
                    q,z,metrics=side.step(norm(x),native_encoder(adapter,method))
                    native=adapter(x).detach()
                    frozen=Settings().temperature*(F.normalize(z,dim=1)@F.normalize(proto,dim=1).T)
                    joint=fuse(native,q); joint_frozen=fuse(native,frozen)
                    if not torch.equal(fuse(native,q,0).argmax(1),native.argmax(1)): raise RuntimeError('alpha-zero parity failed')
                    logits=(native,q,joint,frozen,joint_frozen); active=side.prototypes
            else:
                q,z,metrics=model.step(norm(x)); logits=(q,); active=model.prototypes
            if any(l.shape!=(len(y),c) or not torch.isfinite(l).all() for l in logits): raise FloatingPointError('Invalid classifier logits')
            # Only after the predictions/adaptation: label-based diagnostic and accuracy.
            preds=[l.argmax(1).cpu() for l in logits]; hits={k:int((p==y).sum()) for k,p in zip(names,preds)}
            n=len(y); n_total+=n; n_seg+=n; b_total+=1
            for k in names: counts[k]+=hits[k]; seg[k]+=hits[k]
            d,dc=oracle_cosine(active,z,y); d0,dc0=oracle_cosine(proto,z,y)
            diag_sum+=d;diag_count+=dc;fixed_diag_sum+=d0;fixed_diag_count+=dc0
            row=dict(batch=b_total,segment=segment,images=n,**{k+'_correct':hits[k] for k in names},**{k+'_cumulative':counts[k]/n_total for k in names},
                oracle_cosine=d/dc if dc else None,frozen_oracle_cosine=d0/dc0 if dc0 else None,oracle_classes=dc,**metrics)
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row)
            if b_total%100==0: f.flush()
        finish_segment()
    expected=(256 if a.smoke else (150000 if a.full_cifar else 142500)) if a.dataset=='cifar100_c' else (128 if a.smoke else a.ccc_images)
    if n_total!=expected: raise RuntimeError(f'Expected {expected} observations, got {n_total}')
    tmp.replace(folder/'batches.csv'); write_csv(folder/'segments.csv',segments)
    result=dict(identity=ident,images=n_total,batches=b_total,seconds=time.monotonic()-start,accuracy={k:counts[k]/n_total for k in names},last_segment=segments[-1],
        native_paired=host,protocol='fixed V3; independent dataset transfer; not a hyperparameter search')
    write_json(marker,result); print('DONE',method,seed,result['accuracy'],flush=True)

def summarize(a,methods,seeds):
    rows=[]; run_rows=[]; kind='smoke' if a.smoke else 'jobs'
    for m in methods:
        runs=[]
        for seed in seeds:
            p=a.root/kind/m/f'seed_{seed}'/'run.json'
            if not p.exists(): continue
            r=json.loads(p.read_text()); runs.append(r); run_rows.append(dict(method=m,seed=seed,images=r['images'],seconds=r['seconds'],accuracy_json=json.dumps(r['accuracy'])))
        if not runs: continue
        acc=lambda k:[r['accuracy'][k] for r in runs if k in r['accuracy']]
        row=dict(method=m,number_of_runs=len(runs),expected_runs=len(seeds),complete=len(runs)==len(seeds))
        for k in ('standalone','native','module','combined','frozen_module','frozen_combined'):
            v=acc(k); row[k+'_mean']=statistics.mean(v) if v else None; row[k+'_std']=statistics.stdev(v) if len(v)>1 else None
        d=[100*(x-y) for x,y in zip(acc('combined'),acc('native'))]; t=[100*(x-y) for x,y in zip(acc('combined'),acc('frozen_combined'))]
        row['improvement_pp']=statistics.mean(d) if d else None; row['paired_gain_std_pp']=statistics.stdev(d) if len(d)>1 else None
        row['transport_gain_over_frozen_pp']=statistics.mean(t) if t else None; rows.append(row)
    write_csv(a.root/f'{kind}_runs.csv',run_rows); write_csv(a.root/('smoke_summary.csv' if a.smoke else 'summary.csv'),rows)

def parser():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',required=True,choices=['cifar100_c','ccc_hard'])
    p.add_argument('--data-dir',type=Path,default=Path.home()/'data'); p.add_argument('--checkpoint',type=Path)
    p.add_argument('--imagenet-train',type=Path); p.add_argument('--ccc-root',type=Path); p.add_argument('--source-per-class',type=int,default=50)
    p.add_argument('--repo',type=Path,default=Path.home()/'external/test-time-adaptation'); p.add_argument('--allow-new-upstream',action='store_true')
    p.add_argument('--root',type=Path); p.add_argument('--gpus',nargs='+',type=int,default=[0,1]); p.add_argument('--workers',type=int,default=2)
    p.add_argument('--methods',nargs='+',choices=ALL); p.add_argument('--seeds',nargs='+',type=int); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--speed',type=int,choices=[1000,2000,5000],default=2000); p.add_argument('--ccc-images',type=int,default=150000)
    p.add_argument('--full-cifar',action='store_true'); p.add_argument('--smoke',action='store_true'); p.add_argument('--cpu',action='store_true')
    p.add_argument('--prepare-only',action='store_true'); p.add_argument('--summarize-only',action='store_true'); p.add_argument('--job',nargs=2,metavar=('METHOD','SEED'))
    return p

def main():
    a=parser().parse_args(); a.data_dir=a.data_dir.expanduser().resolve(); a.repo=a.repo.expanduser().resolve()
    a.custom_checkpoint=a.checkpoint is not None; a.checkpoint=(a.checkpoint or a.data_dir/('cifar100_resnet18.pth' if a.dataset=='cifar100_c' else 'resnet50-0676ba61.pth')).resolve()
    if a.dataset=='ccc_hard':
        a.ccc_root=(a.ccc_root or a.data_dir/'ccc').resolve(); a.imagenet_train=(a.imagenet_train or a.data_dir/'imagenet/train').resolve()
        if not 1<=a.ccc_images<=7500000: raise ValueError('CCC length must be 1..7500000')
    a.methods=tuple(a.methods or (('ldc','ldc_frozen','source','bn_adapt','roid','sar','rdumb') if a.dataset=='ccc_hard' else ('ldc','ldc_frozen','source','bn_adapt','tent','eata','sar','roid','cotta')))
    if a.dataset=='cifar100_c' and 'rdumb' in a.methods: raise ValueError('RDumb is included for CCC only')
    a.seeds=tuple(a.seeds or ((43,44,45) if a.dataset=='ccc_hard' else (101,102,103)))
    if a.dataset=='ccc_hard' and not set(a.seeds)<={43,44,45}: raise ValueError('Official CCC stream seeds are 43/44/45')
    if a.smoke:a.seeds=a.seeds[:1]
    suffix=f'ccc_hard_s{a.speed}_n{a.ccc_images}_p{a.source_per_class}_b{a.batch_size}' if a.dataset=='ccc_hard' else f'cifar100_c_{"full" if a.full_cifar else "95pct"}_b{a.batch_size}'
    a.root=(a.root or Path.home()/'results'/suffix).resolve(); a.root.mkdir(parents=True,exist_ok=True)
    if a.summarize_only: summarize(a,a.methods,a.seeds);return
    if a.job: run_job(a,a.job[0],int(a.job[1]));return
    if a.batch_size<2 or a.batch_size>200 or a.source_per_class<1: raise ValueError('Invalid batch/source setting')
    if a.cpu and not (a.smoke or a.prepare_only): raise ValueError('CPU mode is intended for smoke/prepare only')
    if len(set(a.gpus))!=len(a.gpus): raise ValueError('Duplicate GPUs')
    with (a.root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Set GPU before first CUDA call. Child jobs have their own CUDA_VISIBLE_DEVICES.
        if not a.cpu: os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpus[0])
        seed_all(44); prepare(a,'cpu' if a.cpu else 'cuda:0')
        if a.prepare_only:return
        if any(m not in ('ldc','ldc_frozen','source','bn_adapt') for m in a.methods):revision(a)
        # Preflight target files for every requested seed before launching expensive jobs.
        for s in a.seeds:target_identity(a,s)
        q=queue.Queue()
        for m in a.methods:
            for s in a.seeds:q.put((m,s))
        def worker(gpu):
            fails=[]
            while True:
                try:m,s=q.get_nowait()
                except queue.Empty:return fails
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
                cmd=[sys.executable,'-u',str(HERE/'run_benchmarks.py'),*sys.argv[1:],'--root',str(a.root),'--job',m,str(s)]
                logs=a.root/'logs';logs.mkdir(exist_ok=True); path=logs/f'{"smoke_" if a.smoke else ""}{m}_seed{s}.log'
                print(f'GPU {gpu}: {m}/{s} -> {path}',flush=True)
                with path.open('a') as out:
                    out.write('\n--- job ---\n');out.flush(); r=subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT,cwd=HERE)
                if r.returncode:fails.append((m,s,str(path)))
        devices=a.gpus[:1] if a.cpu else a.gpus
        with ThreadPoolExecutor(max_workers=len(devices)) as ex: failures=[f for result in ex.map(worker,devices) for f in result]
        summarize(a,a.methods,a.seeds)
        if failures:raise RuntimeError(f'Jobs failed; inspect logs: {failures}')

if __name__=='__main__':main()

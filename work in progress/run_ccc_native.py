"""Native-only CCC baseline runner. Reuses the earlier benchmark package's data and upstream configuration adapters."""
import argparse, csv, fcntl, json, os, queue, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from ldc_v3 import sha, seed_all, write_json, write_csv
from bench_data import download_checkpoint, spec, stream, target_identity, source_dataset
from bench_baselines import configure, revision, METHODS
HERE=Path(__file__).resolve().parent
ALL=METHODS

def run_job(a,method,seed):
    if not a.cpu and not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    device='cpu' if a.cpu else 'cuda:0'
    rev=revision(a) if method not in ('source','bn_adapt') else None
    identity=json.loads(json.dumps(dict(dataset=a.dataset, method=method, seed=seed, smoke=a.smoke, batch_size=a.batch_size, checkpoint_sha256=sha(a.checkpoint), target=target_identity(a,seed), upstream_commit=rev, torch=str(torch.__version__), code={p:sha(HERE/p) for p in ('ldc_v3.py','bench_data.py','bench_baselines.py','run_ccc_native.py')}, imagenet_train=str(a.imagenet_train), workers=a.workers)))
    folder=a.root/('smoke' if a.smoke else 'jobs')/method/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True); marker=folder/'run.json'
    if marker.exists():
        r=json.loads(marker.read_text())
        if r['identity']!=identity or not all((folder/f).exists() for f in ('batches.csv','segments.csv')): raise RuntimeError(f'Existing incompatible result: {folder}; choose new root')
        print(f'Reusing {method} seed {seed}',flush=True); return
    seed_all(seed)
    adapter,config=configure(a,method,seed,device)
    write_json(folder/'effective_config.json',config)
    if not a.cpu: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start=time.monotonic(); total=correct=batches=0; cur=None; n_seg=h_seg=0; segments=[]
    def finish():
        if n_seg:
            segments.append(dict(segment=cur,images=n_seg,native_correct=h_seg,native_accuracy=h_seg/n_seg))
            print(method,seed,cur,f'{h_seg/n_seg:.2%}',flush=True)
    tmp=folder/'batches.partial.csv'
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['batch','segment','images','native_correct','native_cumulative']);writer.writeheader()
        for segment,x,y in stream(a,seed):
            if segment!=cur:
                finish();cur=segment;n_seg=h_seg=0
            x=x.to(device,non_blocking=True)
            # Match the previous host-call context; upstream adapters enable gradients internally.
            with torch.no_grad(): logits=adapter(x).detach()
            y=y.cpu().long().view(-1)
            if logits.shape!=(len(y),spec(a.dataset)[0]) or not torch.isfinite(logits).all(): raise FloatingPointError('Invalid native logits')
            hits=int((logits.argmax(1).cpu()==y).sum()); n=len(y)
            total+=n;correct+=hits;batches+=1;n_seg+=n;h_seg+=hits
            writer.writerow(dict(batch=batches,segment=segment,images=n,native_correct=hits,native_cumulative=correct/total))
            if batches%100==0:f.flush()
        finish()
    expected=128 if a.smoke else a.ccc_images
    if total!=expected: raise RuntimeError(f'Expected {expected} observations; got {total}')
    if not a.cpu: torch.cuda.synchronize()
    tmp.replace(folder/'batches.csv'); write_csv(folder/'segments.csv',segments)
    result=dict(identity=identity,images=total,batches=batches,seconds=time.monotonic()-start,peak_allocated_mib=None if a.cpu else torch.cuda.max_memory_allocated()/1048576,accuracy={'native':correct/total},last_segment=segments[-1],protocol='native only; fixed upstream dataset-specific settings; batch-online')
    write_json(marker,result);print('DONE',method,seed,result['accuracy'],flush=True)

def summarize(a,methods,seeds):
    rows=[]; run_rows=[]; kind='smoke' if a.smoke else 'jobs'
    for m in methods:
        runs=[]
        for seed in seeds:
            p=a.root/kind/m/f'seed_{seed}'/'run.json'
            if not p.exists(): continue
            r=json.loads(p.read_text()); runs.append(r); run_rows.append(dict(method=m,seed=seed,images=r['images'],seconds=r['seconds'],peak_allocated_mib=r['peak_allocated_mib'],accuracy_json=json.dumps(r['accuracy'])))
        if not runs: continue
        acc=lambda k:[r['accuracy'][k] for r in runs if k in r['accuracy']]
        row=dict(method=m,number_of_runs=len(runs),expected_runs=len(seeds),complete=len(runs)==len(seeds))
        for k in ('native',):
            v=acc(k); row[k+'_mean']=statistics.mean(v) if v else None; row[k+'_std']=statistics.stdev(v) if len(v)>1 else None
        row['mean_seconds']=statistics.mean(r['seconds'] for r in runs); rows.append(row)
    write_csv(a.root/f'{kind}_runs.csv',run_rows); write_csv(a.root/('smoke_summary.csv' if a.smoke else 'summary.csv'),rows)

def parser():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',required=True,choices=['ccc_hard'])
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
    a.methods=tuple(a.methods or METHODS)
    if a.dataset=='cifar100_c' and 'rdumb' in a.methods: raise ValueError('RDumb is included for CCC only')
    a.seeds=tuple(a.seeds or ((43,44,45) if a.dataset=='ccc_hard' else (101,102,103)))
    if a.dataset=='ccc_hard' and not set(a.seeds)<={43,44,45}: raise ValueError('Official CCC stream seeds are 43/44/45')
    if a.smoke:a.seeds=a.seeds[:1]
    suffix=f'ccc_native_s{a.speed}_n{a.ccc_images}_b{a.batch_size}' if a.dataset=='ccc_hard' else f'cifar100_c_{"full" if a.full_cifar else "95pct"}_b{a.batch_size}'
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
        seed_all(44); download_checkpoint(a)
        if any(m in ('eata','rdumb') for m in a.methods): source_dataset(a,download=False)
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
                cmd=[sys.executable,'-u',str(HERE/'run_ccc_native.py'),*sys.argv[1:],'--root',str(a.root),'--job',m,str(s)]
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

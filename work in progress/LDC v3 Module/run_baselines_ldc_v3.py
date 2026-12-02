"""Schedule native baseline + LDC V3 sidecar pairs, preserving the host adaptation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import torch
from ldc_v3 import (Settings, EXPECTED_CHECKPOINT, original_protocol, load_encoder,
                    prepare_prototypes, sha, seed_all, write_csv, write_json)
from ldc_v3_module import V3Sidecar, ALPHA, fuse, oracle_cosine

HERE = Path(__file__).resolve().parent
# Launch expensive CoTTA runs first so both GPUs can be used efficiently.
METHODS = ('cotta','roid','sar','eata','tent','bn_adapt','source')
SEEDS = (101,102,103)


def revision(repo):
    rev = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise RuntimeError('Tracked upstream files modified; use the same clean checkout as baseline runs')
    return rev


def original_match(a, method, seed, identity, native_correct, segments, current_config):
    """Check old output metadata and native correct counts, never tune from it."""
    path = a.original_results / method / f'seed_{seed}' / 'run.json'
    if not path.exists():
        return 'original_missing', None, None
    old = json.loads(path.read_text())
    checks = ('checkpoint_sha256','protocol','test_ids','upstream_commit','runner_sha256','torch','torchvision','numpy')
    if any(old.get(k)!=identity.get(k) for k in checks):
        return 'metadata_mismatch', old.get('accuracy'), None
    old_cfg=path.with_name('effective_config.yaml')
    if old_cfg.exists() and old_cfg.read_text()!=current_config:
        return 'config_mismatch', old.get('accuracy'), None
    if old.get('images')!=sum(r['images'] for r in segments):
        return 'image_count_mismatch', old.get('accuracy'), None
    # Compare per-corruption integer counts when available. Aggregate match is not logits parity.
    import csv
    seg_path = path.with_name('segments.csv')
    if not seg_path.exists():
        return ('total_count_match' if old.get('correct')==native_correct else 'native_count_mismatch'), old.get('accuracy'), None
    with seg_path.open(newline='') as f:
        prior = list(csv.DictReader(f))
    same = len(prior)==len(segments) and all(
        p['corruption']==s['corruption'] and int(p['severity'])==s['severity'] and
        int(p['images'])==s['images'] and int(p['correct'])==s['native_correct']
        for p,s in zip(prior,segments))
    return ('per_segment_counts_match' if same and old.get('correct')==native_correct else 'native_count_mismatch'), old.get('accuracy'), same


def native_encoder(adapter, method):
    # Baseline runner wraps the underlying CIFAR ResNet in PixelInputModel.net.
    wrapped = adapter if method in ('source','bn_adapt') else (adapter.model_ema if method=='cotta' else adapter.model)
    if not hasattr(wrapped,'net'):
        raise TypeError(f'Unexpected model wrapper for {method}')
    return wrapped.net


def run_job(a):
    import numpy as np
    import torchvision
    from torchvision import transforms
    import run_baselines as base
    from data import MEAN, STD, stream_segments
    method, seed = a.method, a.seed
    device = 'cuda:0'
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    digest=sha(a.data_dir/'resnet18.pt')
    if digest!=EXPECTED_CHECKPOINT: raise ValueError(f'Checkpoint differs: {digest}')
    protocol,splits=original_protocol()
    ids=splits['validation' if a.smoke else 'test']
    if a.smoke:
        protocol=replace(protocol,corruptions=tuple(protocol.corruptions[:2]),image_cap=128)
    rev=revision(a.repo)
    cache=a.root/'source_prototypes.pt'
    if not cache.exists(): raise FileNotFoundError('Run scheduler preparation first')
    # Existing prototype cache provenance is checked in the scheduler preparation process.
    identity=dict(method=method,seed=seed,smoke=a.smoke,alpha=ALPHA,settings=asdict(Settings()),
        checkpoint_sha256=digest,protocol=json.loads(json.dumps(asdict(protocol))),test_ids=np.asarray(ids).tolist(),
        upstream_commit=rev,runner_sha256=sha(HERE/'run_baselines.py'),prototype_sha256=sha(cache),
        torch=str(torch.__version__),torchvision=str(torchvision.__version__),numpy=str(np.__version__),
        module_code={name:sha(HERE/name) for name in ('ldc_v3.py','ldc_v3_module.py','run_baselines_ldc_v3.py','model.py','data.py','config.py','ldc_v3_protocol_reference.json')})
    folder=a.root/('smoke' if a.smoke else 'jobs')/method/f'seed_{seed}'
    marker=folder/'run.json'
    if marker.exists():
        existing=json.loads(marker.read_text())
        if existing['identity']!=identity or not all((folder/f).exists() for f in ('segments.csv','batches.csv','effective_config.yaml')):
            raise RuntimeError(f'Existing result provenance differs or files missing: {marker}. Use a fresh --root.')
        print('Reuse',marker,flush=True); return
    # Construct the sidecar BEFORE seeding/configuring the native adapter, so model
    # initialization cannot perturb the baseline RNG stream.
    proto=torch.load(cache,map_location='cpu',weights_only=True)['prototypes'].to(device)
    side=V3Sidecar(load_encoder(a.data_dir/'resnet18.pt',device),proto)
    normalize=transforms.Normalize(MEAN,STD)
    upstream,classes=base.load_upstream(a.repo)
    base.seed_all(seed)
    args=SimpleNamespace(data_dir=a.data_dir,repo=a.repo,device=device,workers=a.workers)
    adapter,cfg,orig_bs,optimizer=base.configure(method,args,protocol,seed,upstream,classes)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'effective_config.yaml').write_text(cfg.dump())
    batches=[]; segments=[]; all_n=0; totals=[0,0,0]; batch_no=0
    start=time.monotonic()
    for corruption,severity,loader in stream_segments(a.data_dir/'CIFAR-10-C',protocol,ids,seed,a.workers):
        loader.dataset.transform=transforms.ToTensor()
        seg_n=0; correct=[0,0,0]; pred_counts=[torch.zeros(10,dtype=torch.long) for _ in range(3)]
        diag_sum=0.; diag_count=0
        for pixels,labels in loader:
            pixels=pixels.to(device,non_blocking=True)
            # Sidecar pre-native-update features; exact same batch, independent BN.
            # No native weights/buffers mutated and no stochastic operations.
            with torch.no_grad():
                ldc_logits,features,metrics=side.step(normalize(pixels),native_encoder(adapter,method))
                native_logits=adapter(pixels).detach()  # host forward_and_adapt runs exactly once
                joint=fuse(native_logits,ldc_logits)
                predictions=[native_logits.argmax(1).cpu(),ldc_logits.argmax(1).cpu(),joint.argmax(1).cpu()]
                # Weight zero must reduce exactly to native predictions.
                if not torch.equal(fuse(native_logits,ldc_logits,0).argmax(1).cpu(),predictions[0]):
                    raise RuntimeError('Alpha-zero prediction parity failed')
            # Evaluation only. Never pass target labels to either adaptation path.
            y=labels.cpu(); n=len(y); seg_n+=n; all_n+=n; batch_no+=1
            hits=[int((p==y).sum()) for p in predictions]
            for i,p in enumerate(predictions):
                correct[i]+=hits[i]; totals[i]+=hits[i]; pred_counts[i]+=torch.bincount(p,minlength=10)
            ds,dc=oracle_cosine(side.prototypes,features,y); diag_sum+=ds; diag_count+=dc
            batches.append(dict(batch=batch_no,corruption=corruption,severity=severity,images=n,
                native_correct=hits[0],module_correct=hits[1],combined_correct=hits[2],
                native_accuracy=hits[0]/n,module_accuracy=hits[1]/n,combined_accuracy=hits[2]/n,
                native_cumulative=totals[0]/all_n,combined_cumulative=totals[2]/all_n,
                oracle_batch_mean_cosine=ds/dc if dc else None,**metrics))
        row=dict(corruption=corruption,severity=severity,images=seg_n,native_correct=correct[0],module_correct=correct[1],combined_correct=correct[2],
            native_accuracy=correct[0]/seg_n,module_accuracy=correct[1]/seg_n,combined_accuracy=correct[2]/seg_n,
            native_largest_prediction_fraction=pred_counts[0].max().item()/seg_n,
            combined_largest_prediction_fraction=pred_counts[2].max().item()/seg_n,
            oracle_batch_mean_cosine=diag_sum/diag_count if diag_count else None)
        segments.append(row)
        print(f'{method} seed={seed} {corruption:20s} native={row["native_accuracy"]:.2%} +LDC={row["combined_accuracy"]:.2%}',flush=True)
    expected=min(len(ids),protocol.image_cap or len(ids))*len(protocol.corruptions)*len(protocol.severities)
    if all_n!=expected: raise RuntimeError(f'Expected {expected} images, got {all_n}')
    if a.smoke: status,old_accuracy,segment_match='smoke_not_comparable',None,None
    else: status,old_accuracy,segment_match=original_match(a,method,seed,identity,totals[0],segments,cfg.dump())
    result=dict(identity=identity,images=all_n,batches=batch_no,native_accuracy=totals[0]/all_n,
        module_accuracy=totals[1]/all_n,combined_accuracy=totals[2]/all_n,
        improvement_pp=100*(totals[2]-totals[0])/all_n,
        native_last_segment_accuracy=segments[-1]['native_accuracy'],combined_last_segment_accuracy=segments[-1]['combined_accuracy'],
        old_baseline_status=status,old_baseline_accuracy=old_accuracy,old_segment_counts_match=segment_match,
        optimizer=optimizer,upstream_batch_size=orig_bs,seconds=time.monotonic()-start,confirmatory=False)
    write_csv(folder/'batches.csv',batches); write_csv(folder/'segments.csv',segments); write_json(marker,result)
    print(f'DONE {method} seed={seed}: native={result["native_accuracy"]:.2%} +LDC={result["combined_accuracy"]:.2%}; old baseline check={status}',flush=True)


def summarize(root, methods, seeds, smoke=False):
    out=[]; runs=[]
    for method in methods:
        group=[]
        for seed in seeds:
            path=root/('smoke' if smoke else 'jobs')/method/f'seed_{seed}'/'run.json'
            if not path.exists(): continue
            r=json.loads(path.read_text()); group.append(r)
            runs.append(dict(method=method,seed=seed,**{k:v for k,v in r.items() if k!='identity'}))
        if not group: continue
        avg=lambda key: statistics.mean(r[key] for r in group)
        sd=lambda key: statistics.stdev(r[key] for r in group) if len(group)>1 else None
        out.append(dict(method=method,mean_native_accuracy=avg('native_accuracy'),mean_plus_ldc_accuracy=avg('combined_accuracy'),
            improvement_pp=avg('improvement_pp'),sample_std_native=sd('native_accuracy'),sample_std_plus_ldc=sd('combined_accuracy'),sample_std_paired_improvement_pp=sd('improvement_pp'),
            mean_module_only_accuracy=avg('module_accuracy'),mean_native_last_segment=avg('native_last_segment_accuracy'),mean_plus_ldc_last_segment=avg('combined_last_segment_accuracy'),
            number_of_runs=len(group),complete=len(group)==len(seeds),original_baseline_checks=';'.join(r['old_baseline_status'] for r in group)))
    prefix='smoke_' if smoke else ''
    write_csv(root/f'{prefix}runs.csv',runs); write_csv(root/f'{prefix}summary.csv',out)
    for r in out:
        print(f'{r["method"]:8s} {r["mean_native_accuracy"]:.2%} -> {r["mean_plus_ldc_accuracy"]:.2%} ({r["improvement_pp"]:+.2f} pp), {r["number_of_runs"]} runs; {r["original_baseline_checks"]}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',nargs='+',type=int,default=[0,1]); p.add_argument('--workers',type=int,default=2)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS)); p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--root',type=Path,default=HERE/'results/baselines_ldc_v3'); p.add_argument('--data-dir',type=Path,default=HERE/'data')
    p.add_argument('--repo',type=Path,default=HERE/'external/test-time-adaptation'); p.add_argument('--original-results',type=Path,default=HERE/'results/baselines')
    p.add_argument('--smoke',action='store_true'); p.add_argument('--summary-only',action='store_true')
    p.add_argument('--internal-job',action='store_true',help=argparse.SUPPRESS); p.add_argument('--method',choices=METHODS,help=argparse.SUPPRESS); p.add_argument('--seed',type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    for key in ('root','data_dir','repo','original_results'): setattr(a,key,getattr(a,key).resolve())
    if a.internal_job: run_job(a); return
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0 or a.workers<0: p.error('Use distinct nonnegative GPUs and worker count')
    methods=[m for m in METHODS if m in a.methods]; seeds=[101] if a.smoke else sorted(set(a.seeds))
    a.root.mkdir(parents=True,exist_ok=True)
    if a.summary_only: summarize(a.root,methods,seeds,a.smoke); return
    with (a.root/'scheduler.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another scheduler is using this results directory')
        def env_for(gpu):
            env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'); return env
        # Single cache writer; V3's original prepare command also verifies checkpoint and protocol.
        subprocess.run([sys.executable,'-u',str(HERE/'ldc_v3.py'),'prepare','--root',str(a.root),'--data-dir',str(a.data_dir),'--workers',str(a.workers)],env=env_for(a.gpus[0]),cwd=HERE,check=True)
        q=queue.Queue()
        for m in methods:
            for s in seeds: q.put((m,s))
        def worker(gpu):
            failed=[]
            while True:
                try: m,s=q.get_nowait()
                except queue.Empty: return failed
                log=a.root/'logs'/f'{"smoke_" if a.smoke else ""}{m}_seed{s}.log'; log.parent.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--internal-job','--method',m,'--seed',str(s),'--root',str(a.root),'--data-dir',str(a.data_dir),'--repo',str(a.repo),'--original-results',str(a.original_results),'--workers',str(a.workers)]
                if a.smoke: cmd.append('--smoke')
                print(f'GPU {gpu}: {m} seed {s} (log: {log})',flush=True)
                with log.open('a') as f:
                    f.write(f'\n--- GPU {gpu} ---\n'); f.flush()
                    proc=subprocess.run(cmd,env=env_for(gpu),cwd=HERE,stdout=f,stderr=subprocess.STDOUT)
                if proc.returncode: failed.append((m,s)); print(f'FAILED {m} seed {s}: {log}',flush=True)
                else: print(f'DONE {m} seed {s}',flush=True)
        with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
            fs=[pool.submit(worker,g) for g in a.gpus]; failed=[j for f in fs for j in f.result()]
        summarize(a.root,methods,seeds,a.smoke)
        if failed: raise RuntimeError(f'Failed jobs: {failed}. Fix logs and rerun to reuse completed jobs.')
        print('SMOKE COMPLETE (not research results)' if a.smoke else 'EXPLORATORY COMPARISONS COMPLETE',flush=True)

if __name__=='__main__': main()

"""Queue CPU checks, validation and paired CIFAR-10-C testing across GPUs."""
import argparse, csv, fcntl, hashlib, json, os, queue, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch
from ldc_v3 import EXPECTED_CHECKPOINT, original_protocol, prepare_prototypes, seed_all, sha, write_csv, write_json
from ablation import FIXED, TENT, build
HERE=Path(__file__).resolve().parent
SEEDS=(101,102,103)
LR=(5e-6,1e-5,5e-5,1e-4,5e-4,1e-3)

def spec(method,stage,seed,lr=None,diversity=None,cycles=1):
    j=dict(method=method,stage=stage,seed=seed,lr=lr,diversity=diversity,cycles=cycles)
    j['id']=f'{stage}_{method}_{seed}_'+hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:12]
    return j

def protocol_check(a):
    digest=sha(a.data_dir/'resnet18.pt')
    if digest!=EXPECTED_CHECKPOINT:raise RuntimeError('CIFAR-10 checkpoint hash does not match prior runs: '+digest)
    return original_protocol()

def run(a,j):
    from data import stream_segments
    from model import load_source_model
    import torchvision
    protocol,splits=protocol_check(a); device='cuda:0'; seed_all(j['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    stage=j['stage']; ids=splits['test' if stage=='test' else 'validation']
    cache=a.root/'source_prototypes.pt'
    code={n:sha(HERE/n) for n in ('run_ablation.py','ablation.py','ldc_v3.py','ldctta.py','config.py','data.py','model.py','ldc_v3_protocol_reference.json')}
    identity=dict(job=j,checkpoint=EXPECTED_CHECKPOINT,prototype_sha=sha(cache),protocol=json.loads(json.dumps(asdict(protocol))),ids=np.asarray(ids).tolist(),code=code,torch=str(torch.__version__),torchvision=str(torchvision.__version__),numpy=str(np.__version__),gpu=torch.cuda.get_device_name(0),cuda=str(torch.version.cuda))
    folder=a.root/'jobs'/j['id']; marker=folder/'run.json'
    if marker.exists():
        result=json.loads(marker.read_text())
        if result['identity']!=identity or not all((folder/n).is_file() for n in ('segments.csv','batches.csv')):raise RuntimeError(f'Provenance mismatch: {marker}; use a new root')
        print('Reusing',marker,flush=True);return
    p=torch.load(cache,map_location='cpu',weights_only=True)['prototypes'].to(device)
    net=load_source_model(a.data_dir/'resnet18.pt',device).eval()
    adapter=build(net,p,j['method'],j['lr'],j['diversity'])
    if stage=='smoke': plan=[(0,j['seed'],replace(protocol,corruptions=tuple(protocol.corruptions[:2]),image_cap=128))]
    elif stage=='test':plan=[(0,j['seed'],protocol)]
    elif stage in ('screen','long'):plan=[(i,j['seed']+1009*i,protocol) for i in range(j['cycles'])]
    else:raise ValueError(stage)
    batches=[]; segments=[]; n=correct=0
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    for cycle,seed,pr in plan:
        for corruption,severity,loader in stream_segments(a.data_dir/'CIFAR-10-C',pr,ids,seed,a.workers):
            sn=sc=0
            for images,labels in loader:
                logits,metrics=adapter.step(images.to(device,non_blocking=True))
                if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite predictions')
                pred=logits.argmax(1).cpu(); k=int((pred==labels.cpu()).sum()); b=len(labels); n+=b; correct+=k; sn+=b; sc+=k
                batches.append(dict(batch=len(batches)+1,cycle=cycle,corruption=corruption,severity=severity,images=b,correct=k,accuracy=k/b,cumulative_accuracy=correct/n,**metrics))
            segments.append(dict(cycle=cycle,corruption=corruption,severity=severity,images=sn,correct=sc,accuracy=sc/sn,cumulative_accuracy=correct/n))
            print(f'{j["method"]} {cycle+1} {corruption} {sc/sn:.3%}',flush=True)
    torch.cuda.synchronize(); elapsed=time.monotonic()-t
    expected=256 if stage=='smoke' else len(ids)*15*len(plan)
    if n!=expected:raise RuntimeError(f'Expected {expected} images, got {n}')
    write_csv(folder/'batches.csv',batches);write_csv(folder/'segments.csv',segments)
    write_json(marker,dict(identity=identity,accuracy=correct/n,images=n,correct=correct,last_segment_accuracy=segments[-1]['accuracy'],elapsed_seconds=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))

def phase(a,jobs):
    q=queue.Queue()
    for j in jobs:q.put(j)
    def worker(gpu):
        while True:
            try:j=q.get_nowait()
            except queue.Empty:return
            path=a.root/'specs'/f'{j["id"]}.json';write_json(path,j)
            log=a.root/'logs'/f'{j["id"]}.log';log.parent.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            cmd=[sys.executable,'-u',str(HERE/'run_ablation.py'),'--job',str(path),'--root',str(a.root),'--data-dir',str(a.data_dir),'--workers',str(a.workers)]
            print('GPU',gpu,'START',j,flush=True)
            with log.open('a') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,cwd=HERE)
            r=result(a,j);print('GPU',gpu,'DONE',j['id'],f'{r["accuracy"]:.3%}',flush=True)
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(worker,gpu) for gpu in a.gpus]
        for f in futures:f.result()
    return [result(a,j) for j in jobs]

def result(a,j):
    r=json.loads((a.root/'jobs'/j['id']/'run.json').read_text())
    if r['identity']['job']!=j:raise RuntimeError('Job identity mismatch')
    return r

def rows(rs):
    return [dict(**r['identity']['job'],accuracy=r['accuracy'],last_segment_accuracy=r['last_segment_accuracy'],images=r['images'],elapsed_seconds=r['elapsed_seconds'],peak_allocated_mib=r['peak_allocated_mib']) for r in rs]

def aggregate(rs):
    grouped={}
    for r in rs:grouped.setdefault(r['identity']['job']['method'],[]).append(r)
    out=[]
    for name,rr in grouped.items():
        vals=[r['accuracy'] for r in rr]; assert len(vals)==3
        out.append(dict(method=name,mean_test_accuracy=st.mean(vals),sample_std_test_accuracy=st.stdev(vals),mean_last_segment_accuracy=st.mean(r['last_segment_accuracy'] for r in rr),mean_seconds=st.mean(r['elapsed_seconds'] for r in rr),mean_peak_allocated_mib=st.mean(r['peak_allocated_mib'] for r in rr),number_of_runs=len(rr)))
    return out

def paired(rs,selected):
    by={(r['identity']['job']['method'],r['identity']['job']['seed']):r['accuracy'] for r in rs}
    pairs=[('B_bn_smooth_fc','A_bn_batch_fc','BN smoothing'),('C_bn_smooth_proto','B_bn_smooth_fc','prototype head'),('D_proto_entropy','C_bn_smooth_proto','entropy optimization'),('E_proto_entropy_diversity','D_proto_entropy','diversity'),('F_ldc_v3','E_proto_entropy_diversity','V3 learned transport'),('E_proto_entropy_diversity','G_fc_entropy_diversity','prototype head with adaptation'),('V4g_transport','V4g_no_transport','V4g learned transport'),('TENT_div_fixed_v3_lr','TENT_fixed_v3_lr','TENT-style diversity at fixed LR'),('TENT_fixed_v3_lr','TENT_fixed_published_lr','TENT-style conservative LR'),('TENT_div_tuned','TENT_tuned','separately tuned TENT-style variants')]
    out=[]
    for x,y,label in pairs:
        v=[100*(by[x,s]-by[y,s]) for s in SEEDS];out.append(dict(comparison=label,method=x,control=y,seed101_pp=v[0],seed102_pp=v[1],seed103_pp=v[2],mean_gain_pp=st.mean(v),sample_std_gain_pp=st.stdev(v)))
    return out

def historical_parity(a,rs):
    refs=json.loads((HERE/'historical_counts.json').read_text()); out=[]
    for r in rs:
        j=r['identity']['job']; key=f"{j['method']}:{j['seed']}"
        if key not in refs:continue
        with (a.root/'jobs'/j['id']/'segments.csv').open() as f:
            actual=[dict(corruption=x['corruption'],images=int(x['images']),correct=int(x['correct'])) for x in csv.DictReader(f)]
        expected=refs[key]; match=actual==expected
        out.append(dict(method=j['method'],seed=j['seed'],historical_accuracy=sum(x['correct'] for x in expected)/sum(x['images'] for x in expected),current_accuracy=r['accuracy'],segment_counts_match=match))
        if not match:print('WARNING historical segment counts differ for',key,flush=True)
    write_csv(a.root/'historical_parity.csv',out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.home()/'results/ldctta_cifar10_ablation');p.add_argument('--data-dir',type=Path,default=Path.home()/'data');p.add_argument('--workers',type=int,default=2);p.add_argument('--gpus',type=int,nargs='+',default=[0,1]);p.add_argument('--job',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();a.root=a.root.resolve();a.data_dir=a.data_dir.resolve()
    if a.job:run(a,json.loads(a.job.read_text()));return
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0:raise ValueError('Use distinct nonnegative GPU IDs')
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Preparation runs in parent on first visible physical GPU, no concurrent jobs.
        device=f'cuda:{a.gpus[0]}';protocol_check(a);seed_all(44);prepare_prototypes(a.data_dir,a.root,device,a.workers,EXPECTED_CHECKPOINT)
        if a.smoke:
            phase(a,[spec(m,'smoke',44) for m in FIXED]+[spec('TENT_fixed_published_lr','smoke',44,1e-3,0.),spec('TENT_div_fixed_v3_lr','smoke',44,5e-6,.5)]);return
        # Compare all rates at both diversity settings, then carry the two best and
        # the best conservative rate per loss into full-length stability validation.
        screen=phase(a,[spec(m,'screen',44,lr,d) for m,d in [('TENT_tuned',0.),('TENT_div_tuned',.5)] for lr in LR]);write_csv(a.root/'screening.csv',rows(screen))
        long=[]
        for m in ('TENT_tuned','TENT_div_tuned'):
            ranked=sorted([r for r in screen if r['identity']['job']['method']==m],key=lambda r:(-r['accuracy'],r['identity']['job']['lr']))
            keep=ranked[:2]; conservative=next(r for r in ranked if r['identity']['job']['lr']<=1e-5)
            if conservative not in keep:keep.append(conservative)
            for r in keep:
                j=r['identity']['job'];long.append(spec(m,'long',44,j['lr'],j['diversity'],19))
        ext=phase(a,long);write_csv(a.root/'extended_validation.csv',rows(ext));selected={}
        for m in ('TENT_tuned','TENT_div_tuned'):
            r=min([r for r in ext if r['identity']['job']['method']==m],key=lambda r:(-r['accuracy'],r['identity']['job']['lr']));j=r['identity']['job'];selected[m]=dict(lr=j['lr'],diversity=j['diversity'],validation_accuracy=r['accuracy'],job_id=j['id'])
        write_json(a.root/'selected_hyperparameters.json',selected)
        jobs=[spec(m,'test',s) for m in FIXED for s in SEEDS]
        for m,lr,d in [('TENT_fixed_published_lr',1e-3,0.),('TENT_fixed_v3_lr',5e-6,0.),('TENT_div_fixed_v3_lr',5e-6,.5)]+[(m,c['lr'],c['diversity']) for m,c in selected.items()]:
            jobs.extend(spec(m,'test',s,lr,d) for s in SEEDS)
        rs=phase(a,jobs);write_csv(a.root/'test_runs.csv',rows(rs));write_csv(a.root/'summary.csv',aggregate(rs));write_csv(a.root/'paired_differences.csv',paired(rs,selected));historical_parity(a,rs);print('FINISHED',a.root,flush=True)
if __name__=='__main__':main()

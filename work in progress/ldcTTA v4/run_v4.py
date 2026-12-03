"""Queue screening -> extended validation -> selected final testing on CIFAR-100-C.
Run on Linux with one independent process per GPU. No baseline reruns.
"""
import argparse,csv,fcntl,hashlib,json,os,queue,signal,statistics,subprocess,sys,threading,time,shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from ldc_v3 import sha,seed_all,write_json,write_csv
from ldctta import Config,LDCTTA,METHODS
from bench_data import CORRUPTIONS,Corruption,prepare,load_model,normalize
HERE=Path(__file__).resolve().parent
EXPECTED_SHA='bcea223c8de3ad52615002365a801214ee78863351bc77f43eaa42a669e6bbe1'
EXPECTED_SOURCE='f062ca493c4d44a3d0921f223fbc3b1e88b46fd03322e97c635a0ac2a5f8baab'
TEST_SEEDS=(101,102,103)


def configs(method):
    base=Config(); v=method[-1]
    candidates=[base]+[replace(base,encoder_lr=x) for x in (1e-5,5e-5,1e-4)]
    candidates += [replace(base,diversity_weight=x) for x in (.1,.25,1.)]
    candidates += [replace(base,temperature=x) for x in (20.,50.)]
    candidates += [replace(base,ridge=x) for x in (.01,1.)]
    if v in 'cde': candidates += [replace(base,buffer_size=x) for x in (128,256)]
    if v=='e': candidates += [replace(base,rank=x) for x in (4,16)]
    if v=='f': candidates += [replace(base,geometry_weight=x) for x in (.01,1.)]
    if v=='g': candidates += [replace(base,temporal_momentum=x) for x in (.9,.99)]
    if v=='h':
        candidates += [replace(base,pseudo_confidence=x) for x in (.7,.9)]
        candidates += [replace(base,pseudo_weight=x) for x in (.05,.2)]
    return candidates


def job(method,cfg,stage,seed,cycles=1,control=False):
    # Identical frozen controls share results across variants, except g/h retain their own extras.
    if control:
        v=method[-1]
        method='ldcTTAv4'+(v if v in 'gh' else 'a')
        cfg=replace(Config(),encoder_lr=cfg.encoder_lr,temperature=cfg.temperature,diversity_weight=cfg.diversity_weight,
                    temporal_momentum=cfg.temporal_momentum if v=='g' else Config().temporal_momentum,
                    pseudo_confidence=cfg.pseudo_confidence if v=='h' else Config().pseudo_confidence,
                    pseudo_weight=cfg.pseudo_weight if v=='h' else Config().pseudo_weight)
    j=dict(method=method,config=asdict(cfg),stage=stage,seed=seed,cycles=cycles,control=control)
    j['id']=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:16]
    return j


def folder(a,j):return a.root/'jobs'/j['stage']/j['method']/j['id']
def result(a,j):return json.loads((folder(a,j)/'run.json').read_text())


def plan(j):
    # Same original-ID partition and within-corruption permutation as prior CIFAR100 transfer.
    ids=np.random.default_rng(44).permutation(10000)
    ids=ids[500:] if j['stage'] in ('test','control') else ids[:500]
    rng=np.random.default_rng(j['seed'])
    names=CORRUPTIONS[:4] if j['stage']=='smoke' else CORRUPTIONS
    for cycle in range(j['cycles']):
        for name in names:
            idx=rng.permutation(ids)
            if j['stage']=='smoke':idx=idx[:128]
            yield cycle,name,idx


def target_manifest(a):
    root=a.data_dir/'CIFAR-100-C'
    paths=[root/'labels.npy']+[root/(n+'.npy') for n in CORRUPTIONS]
    return {p.name:{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths}


def labels(a):
    y=np.load(a.data_dir/'CIFAR-100-C'/'labels.npy',allow_pickle=False)
    if y.shape==(50000,):
        if not all(np.array_equal(y[:10000],y[i:i+10000]) for i in range(0,50000,10000)):raise ValueError('Labels differ between severities')
        y=y[:10000]
    if y.shape!=(10000,) or y.min()!=0 or y.max()!=99:raise ValueError('Unexpected CIFAR-100-C labels')
    return y


def stream(a,j):
    y=labels(a)
    for cycle,name,ids in plan(j):
        ds=Corruption(a.data_dir/'CIFAR-100-C'/f'{name}.npy',y,ids,5)
        for x,l in DataLoader(ds,batch_size=64,shuffle=False,num_workers=a.workers,pin_memory=not a.cpu):
            yield cycle,name,x,l


@torch.no_grad()
def oracle(p,z,y):
    # Target labels used only after predictions/adaptation, for diagnostic means.
    sums=torch.zeros_like(p); y=y.to(z.device); n=y.bincount(minlength=len(p)); sums.index_add_(0,y,z)
    mask=n>=2
    if not mask.any():return None,None,0
    centers=sums[mask]/n[mask,None]
    return F.cosine_similarity(p[mask],centers,dim=1).mean().item(),mask,n[mask].sum().item()


def identity(a,j):
    manifest=json.loads((a.root/'manifest.json').read_text())
    if manifest['target']!=target_manifest(a):raise RuntimeError('Target files changed; use a new root after checking integrity')
    return dict(job=j,manifest_sha=sha(a.root/'manifest.json'))


def run_one(a,j):
    if not a.cpu and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    dev='cpu' if a.cpu else 'cuda:0'; out=folder(a,j);out.mkdir(parents=True,exist_ok=True)
    ident=identity(a,j); mark=out/'run.json'
    if mark.exists():
        if result(a,j)['identity']!=ident or not all((out/f).exists() for f in ('batches.csv','segments.csv')):raise RuntimeError(f'Incompatible completed result: {out}')
        print('REUSE',j['id'],flush=True);return
    seed_all(j['seed']); cfg=Config(**j['config'])
    proto=torch.load(a.root/'source_prototypes.pt',map_location='cpu',weights_only=True)['prototypes'].to(dev)
    m=LDCTTA(load_model(a,dev,head=False),proto,cfg,j['method'],j['control']); norm=normalize(a)
    total=correct=batches=0; segs=[]; current=None; sc=sn=0; start=time.monotonic(); diag=diag0=0.; diag_n=0
    def finish():
        if sn:
            row=dict(cycle=current[0]+1,corruption=current[1],images=sn,accuracy=sc/sn,
                     oracle_cosine=diag/diag_n if diag_n else None,source_oracle_cosine=diag0/diag_n if diag_n else None,oracle_class_observations=diag_n)
            segs.append(row); print(j['method'],j['stage'],j['seed'],current,'accuracy',f'{sc/sn:.2%}',flush=True)
    temp=out/'batches.partial.csv'
    with temp.open('w',newline='') as f:
        writer=None
        for cycle,name,x,y in stream(a,j):
            if (cycle,name)!=current:
                finish();current=(cycle,name);sc=sn=0;diag=diag0=0.;diag_n=0
            q,z,metrics=m.step(norm(x.to(dev,non_blocking=True)))
            if q.shape!=(len(y),100) or not torch.isfinite(q).all():raise FloatingPointError('Invalid logits')
            hit=int((q.argmax(1).cpu()==y).sum());n=len(y);correct+=hit;total+=n;sc+=hit;sn+=n;batches+=1
            oc,mask,_=oracle(m.prototypes,z,y); oc0,_,_=oracle(proto,z,y)
            nc=int(mask.sum()) if mask is not None else 0
            if nc:diag+=oc*nc;diag0+=oc0*nc;diag_n+=nc
            row=dict(batch=batches,cycle=cycle+1,corruption=name,images=n,correct=hit,cumulative_accuracy=correct/total,
                oracle_cosine=oc,source_oracle_cosine=oc0,oracle_classes=nc,**metrics)
            if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
            writer.writerow(row)
            if batches%100==0:f.flush()
        finish()
    expected=512 if j['stage']=='smoke' else 142500 if j['stage'] in ('test','control') else 7500*j['cycles']
    if total!=expected:raise RuntimeError(f'Expected {expected} images, got {total}')
    temp.replace(out/'batches.csv');write_csv(out/'segments.csv',segs)
    write_json(mark,dict(identity=ident,accuracy=correct/total,images=total,batches=batches,seconds=time.monotonic()-start,last_segment_accuracy=segs[-1]['accuracy']))
    print('DONE',j['method'],j['stage'],j['id'],f'{correct/total:.3%}',flush=True)


def dispatch(a,jobs):
    jobs=list({j['id']:j for j in jobs}.values()); q=queue.Queue()
    for j in jobs:q.put(j)
    logs=a.root/'logs';logs.mkdir(exist_ok=True); spec=a.root/'job_specs';spec.mkdir(exist_ok=True)
    stop=threading.Event(); children=set(); lock=threading.Lock(); failures=[]
    for j in jobs:write_json(spec/(j['id']+'.json'),j)
    def worker(gpu):
        while not stop.is_set():
            try:j=q.get_nowait()
            except queue.Empty:return
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            log=logs/f"{j['stage']}_{j['method']}_{j['id']}.log"
            print(f"GPU {gpu}: {j['stage']} {j['method']} seed {j['seed']} -> {log.name}",flush=True)
            cmd=[sys.executable,'-u',str(HERE/'run_v4.py'),'--root',str(a.root),'--data-dir',str(a.data_dir),'--checkpoint',str(a.checkpoint),'--workers',str(a.workers),'--job',str(spec/(j['id']+'.json'))]
            if a.cpu:cmd.append('--cpu')
            with log.open('a') as out:
                with lock:
                    if stop.is_set():return
                    p=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,env=env,cwd=HERE,start_new_session=True)
                    children.add(p)
                rc=p.wait()
                with lock:children.discard(p)
            if rc:
                with lock:failures.append(str(log))
                stop.set();return
    ex=ThreadPoolExecutor(max_workers=len(a.gpus)); fut=[ex.submit(worker,g) for g in a.gpus]
    try:
        for f in fut:f.result()
    except BaseException:
        stop.set()
        with lock:
            for p in children:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        raise
    finally:ex.shutdown(wait=True)
    if failures:raise RuntimeError('Stage stopped after failure; check '+', '.join(failures))


def summary(a,chosen,tests,controls):
    rows=[]; run_rows=[]
    for m in a.methods:
        rr=[result(a,j) for j in tests[m]]; cc=[result(a,j) for j in controls[m]]
        x=[r['accuracy'] for r in rr];y=[r['accuracy'] for r in cc]; gains=[100*(i-k) for i,k in zip(x,y)]
        rows.append(dict(method=m,validation_accuracy=chosen[m]['validation_accuracy'],mean_test_accuracy=statistics.mean(x),sample_std_test_accuracy=statistics.stdev(x),
            mean_last_segment_accuracy=statistics.mean(r['last_segment_accuracy'] for r in rr),mean_matched_no_transport_accuracy=statistics.mean(y),
            transport_gain_pp=statistics.mean(gains),sample_std_paired_gain_pp=statistics.stdev(gains),number_of_runs=len(x),complete=True))
        for j,r,k,c,g in zip(tests[m],rr,controls[m],cc,gains):run_rows.append(dict(method=m,seed=j['seed'],test_id=j['id'],control_id=k['id'],accuracy=r['accuracy'],no_transport_accuracy=c['accuracy'],gain_pp=g,seconds=r['seconds']))
    write_csv(a.root/'summary.csv',rows);write_csv(a.root/'test_runs.csv',run_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=Path.home()/'data');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--root',type=Path,default=Path.home()/'results/ldctta_v4_cifar100');p.add_argument('--gpus',type=int,nargs='+',default=[0,1]);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);p.add_argument('--long-cycles',type=int,default=19);p.add_argument('--smoke',action='store_true');p.add_argument('--cpu',action='store_true');p.add_argument('--job',type=Path)
    a=p.parse_args();a.root=a.root.expanduser().resolve();a.data_dir=a.data_dir.expanduser().resolve();a.custom_checkpoint=a.checkpoint is not None
    a.checkpoint=(a.checkpoint or a.data_dir/'cifar100_resnet18.pth').expanduser().resolve();a.dataset='cifar100_c'
    if a.job:run_one(a,json.loads(a.job.read_text()));return
    if a.cpu and not a.smoke:raise ValueError('CPU supported only for smoke')
    if a.long_cycles<2 or a.workers<0 or len(set(a.gpus))!=len(a.gpus) or len(set(a.methods))!=len(a.methods):raise ValueError('Invalid schedule arguments')
    if a.smoke:a.root=a.root/'smoke'
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpus[0]); seed_all(44)
        if not a.checkpoint.exists():raise FileNotFoundError(f'Expected previous CIFAR-100 checkpoint: {a.checkpoint}')
        if sha(a.checkpoint)!=EXPECTED_SHA:raise ValueError('Checkpoint differs from the archived V3 CIFAR-100 experiment')
        # Reuse original source-prototype cache if available; prepare() independently validates its identity.
        old=Path.home()/'results/cifar100_c_95pct_b64/source_prototypes.pt'; new=a.root/'source_prototypes.pt'
        if old.is_file() and not new.exists():
            tmp=new.with_suffix('.copy');shutil.copy2(old,tmp);tmp.replace(new)
        cache=prepare(a,'cpu' if a.cpu else 'cuda:0')
        source=torch.load(cache,map_location='cpu',weights_only=True)['identity']
        if source['source_identity']!=EXPECTED_SOURCE or source['source_count']!=50000:raise ValueError('Source training dataset differs from archived CIFAR-100 run')
        # Verify all targets before starting the large queue.
        labels(a); targets=target_manifest(a)
        manifest=dict(dataset='CIFAR-100-C',severity=5,split_seed=44,validation_ids=500,test_ids=9500,batch_size=64,
            test_seeds=list(TEST_SEEDS),checkpoint_sha256=EXPECTED_SHA,source_prototype_sha256=sha(cache),source=source,target=targets,
            code={f:sha(HERE/f) for f in ('run_v4.py','ldctta.py','ldc_v3.py','bench_data.py')},torch=str(torch.__version__),
            methods=list(a.methods),search={m:[asdict(c) for c in configs(m)] for m in a.methods},long_cycles=a.long_cycles,
            screening_seed=44,long_seed=45,smoke=a.smoke,confirmatory=False)
        mp=a.root/'manifest.json'
        if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError('Existing root has a different protocol/code; use a new --root')
        if not mp.exists():write_json(mp,manifest)
        if a.smoke:
            jobs=[job(m,Config(),'smoke',44) for m in a.methods]
            dispatch(a,jobs);write_csv(a.root/'summary.csv',[dict(method=j['method'],accuracy=result(a,j)['accuracy']) for j in jobs]);print('SMOKE PASSED',flush=True);return
        short={m:[job(m,c,'screen',44) for c in configs(m)] for m in a.methods}
        print('STAGE 1: short screening',sum(map(len,short.values())),flush=True);dispatch(a,[j for v in short.values() for j in v])
        finalists={};sr=[]
        for m,js in short.items():
            ranked=sorted(js,key=lambda j:(-result(a,j)['accuracy'],j['config']['encoder_lr'],j['id']))
            for j in ranked:sr.append(dict(method=m,job_id=j['id'],accuracy=result(a,j)['accuracy'],**j['config']))
            top=ranked[0]
            # Force a distinct conservative candidate into long validation if the screen winner is aggressive.
            conservative=[j for j in ranked if j['id']!=top['id'] and j['config']['encoder_lr']<=1e-5]
            second=conservative[0] if conservative and top['config']['encoder_lr']>1e-5 else ranked[1]
            finalists[m]=[job(m,Config(**j['config']),'long',45,a.long_cycles) for j in (top,second)]
        write_csv(a.root/'screening.csv',sr)
        write_json(a.root/'finalists.json',finalists)
        print('STAGE 2: extended validation',sum(map(len,finalists.values())),flush=True);dispatch(a,[j for v in finalists.values() for j in v])
        chosen={};lr=[];tests={};controls={}
        for m,js in finalists.items():
            ranked=sorted(js,key=lambda j:(-result(a,j)['accuracy'],j['config']['encoder_lr'],j['id']))
            for j in ranked:lr.append(dict(method=m,job_id=j['id'],accuracy=result(a,j)['accuracy'],last_segment_accuracy=result(a,j)['last_segment_accuracy'],**j['config']))
            j=ranked[0];cfg=Config(**j['config']);chosen[m]=dict(config=j['config'],validation_accuracy=result(a,j)['accuracy'],validation_job_id=j['id'],selection='highest mean accuracy over repeated validation stream only')
            tests[m]=[job(m,cfg,'test',s) for s in TEST_SEEDS];controls[m]=[job(m,cfg,'control',s,control=True) for s in TEST_SEEDS]
        write_csv(a.root/'extended_validation.csv',lr);write_json(a.root/'selected_hyperparameters.json',chosen)
        # Once selected, configs are fixed. No test labels enter the selection procedure.
        print('STAGE 3: tests and matched controls',flush=True);dispatch(a,[j for v in tests.values() for j in v]+[j for v in controls.values() for j in v])
        summary(a,chosen,tests,controls);print('ALL DONE:',a.root/'summary.csv',flush=True)

if __name__=='__main__':main()

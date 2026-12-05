"""Standalone scheduler. Run `python run.py --help` for options."""
import argparse,csv,hashlib,json,os,random,statistics,subprocess,sys,threading,time,queue
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch
from core import Settings,Engine,MOVES,mix,logits
from data import Data,CORRUPTIONS,means,sha
HERE=Path(__file__).resolve().parent

def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def csvsave(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.set_num_threads(1)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(n);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def base(ds,recipe):
    raw=Settings(temperature=10. if ds=='100' else 50.,diversity=.5 if ds!='10' else 1.)
    return raw if recipe=='raw' else replace(raw,lr=1e-5,geometry='cosine',bn_weight=.2,projector='diagonal',temporal=.95,diversity=.5)
def candidates(ds,recipe):
    s=base(ds,recipe)
    return [s,replace(s,lr=1e-6),replace(s,lr=1e-5 if recipe=='raw' else 1e-4),(replace(s,temperature=s.temperature*2) if recipe=='raw' else replace(s,scale=5.)),(replace(s,temperature=s.temperature/2) if recipe=='raw' else replace(s,scale=20.)),replace(s,diversity=.5 if s.diversity==1 else 1.)]

def fingerprint():return {p.name:sha(p) for p in sorted(HERE.glob('*.py'))}

def cache_source(a,ds,dev):
    seed(44);d=Data(ds,a.data_dir,a.imagenet_c); net,fc=d.model(dev)
    if ds=='imagenet':
        h=hashlib.sha256()
        for k,v in list(net.state_dict().items())+list(fc.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        d.manifest['checkpoint_state_sha256']=h.hexdigest()
    token=digest({'data':d.manifest,'code':fingerprint(),'torch':torch.__version__,'torchvision':__import__('torchvision').__version__});root=Path(a.root)/'data'/ds;root.mkdir(parents=True,exist_ok=True)
    p=root/'source.pt';m=root/'manifest.json'
    if m.exists() and json.loads(m.read_text())['fingerprint']==token and p.exists():return token
    if m.exists():raise RuntimeError(f'Data/code changed; choose new --root: {root}')
    p0,counts=means(net,d.loader('source',workers=a.workers,batch=128 if ds!='imagenet' else 64),d.c,dev)
    tmp=p.with_suffix('.tmp');torch.save({'p0':p0.cpu(),'counts':counts.cpu()},tmp);tmp.replace(p);atomic(m,{'fingerprint':token,'dataset':d.manifest,'code':fingerprint()});return token

@torch.no_grad()
def probes(d,e,c,j,dev):
    ptarget,counts=means(e.net,d.loader('support',c,workers=j['workers']),d.c,dev)
    heads={f'mu_{mu:g}':mix(e.p0,e.p,mu) for mu in j['mus']};heads['target_oracle']=ptarget
    if j['module']=='Exact' or j['module']=='Scale':
        pexact,sc=means(e.net,d.loader('source',workers=j['workers'],batch=128 if d.ds!='imagenet' else 64),d.c,dev);heads['exact_source']=pexact
    ok={k:0 for k in heads};ok['fc']=0;total=0
    for x,y in d.loader('query',c,workers=j['workers']):
        z=e.net(x.to(dev));y=y.to(dev);total+=len(y)
        for k,p in heads.items():ok[k]+=int((logits(z,p,e.s).argmax(1)==y).sum())
        ok['fc']+=int((e.fc(z).argmax(1)==y).sum())
    rows=[]
    for k,n in ok.items():
        p=heads.get(k);dist=float((p-ptarget).norm(dim=1).mean()) if p is not None else None;cos=float(torch.nn.functional.cosine_similarity(p,ptarget).mean()) if p is not None else None
        rows.append(dict(corruption=c,head=k,correct=n,images=total,accuracy=n/total,oracle_l2=dist,oracle_cosine=cos,exact_source_l2=float((p-heads['exact_source']).norm(dim=1).mean()) if p is not None and 'exact_source' in heads else None))
    vectors={'support_counts':counts.cpu(),'target_oracle':ptarget.cpu(),'source':e.p0.cpu(),'learned':e.p.cpu()}
    if 'exact_source' in heads:vectors['exact_source']=heads['exact_source'].cpu()
    return rows,vectors

def execute(j,device):
    seed(j['seed']);dev=torch.device(device);root=Path(j['root']);folder=root/'jobs'/j['id'];folder.mkdir(parents=True,exist_ok=True)
    d=Data(j['dataset'],j['data_dir'],j['imagenet_c']);net,fc=d.model(dev);p0=torch.load(root/'data'/j['dataset']/'source.pt',weights_only=True,map_location=dev)['p0'];s=Settings(**j['settings']);e=Engine(net,fc,p0,s,j['lam']);mus=j['mus'];tot=0;correct={f'mu_{m:g}':0 for m in mus};correct.update(source_fc=0,source_ncm=0);batches=[];segments=[];oracle=[];vectors={};bn=0;start=time.monotonic()
    for cycle in range(j['cycles']):
        for ci,c in enumerate(CORRUPTIONS[:1] if j['stage']=='smoke' else CORRUPTIONS):
            part='val' if j['stage'] in ('validation','smoke') else 'test';nseg=0;seg={k:0 for k in correct}
            for x,y in d.loader(part,c,seed=j['seed']+cycle*1000,workers=j['workers'],batch=j['batch'],cap=64 if j['stage']=='smoke' else None):
                x=x.to(dev);y=y.to(dev);n=len(y);bn+=1
                with torch.no_grad():
                    z,heads=e.predict(x,mus);src=e.source(x);heads={f'mu_{m:g}':heads[str(m)] for m in mus};heads.update(source_fc=e.fc(src),source_ncm=logits(src,e.p0,s));ncorrect={k:int((l.argmax(1)==y).sum()) for k,l in heads.items()};p=logits(z,e.opt_p(),s).argmax(1);largest=float(torch.bincount(p,minlength=d.c).max())/n;classes=int(p.unique().numel())
                measure=j['module']=='Cancellation' or (j['module']=='Plasticity' and j['lam'] in (0.,1.) and j['stage']=='test')
                metrics=e.step(x,measure=measure,rotation=measure and bn%50==0,transport=j['lam']!=0 or any(m!=0 for m in mus),pre=z,source_features=src)
                if measure:metrics.update({k+'_correct':int((v==y).sum()) for k,v in e.diagnostic_predictions.items()})
                for k,v in ncorrect.items():seg[k]+=v;correct[k]+=v
                tot+=n;nseg+=n;batches.append(dict(batch=bn,cycle=cycle,corruption=c,images=n,largest_prediction_fraction=largest,predicted_classes=classes,**ncorrect,**metrics))
            for k,v in seg.items():segments.append(dict(cycle=cycle,corruption=c,head=k,images=nseg,correct=v,accuracy=v/nseg))
            if j['stage']=='smoke' or j['stage']=='test' and (j['module']!='Exact' and j['module']!='Scale' or ci in (0,4,9,14)):
                rows,vec=probes(d,e,c,j,dev);oracle.extend(rows);vectors[c]=vec
            print(j['id'],c,round(time.monotonic()-start,1),flush=True)
    csvsave(folder/'batches.csv',batches);csvsave(folder/'segments.csv',segments);csvsave(folder/'oracle.csv',oracle)
    if vectors:torch.save(vectors,folder/'oracle_prototypes.pt')
    rows=[]
    for k,v in correct.items():
        rr=[r for r in oracle if r['head']==k];rows.append(dict(head=k,correct=v,images=tot,accuracy=v/tot,oracle_probe_accuracy=sum(r['correct'] for r in rr)/sum(r['images'] for r in rr) if rr else None))
    for k in ('target_oracle','exact_source','fc'):
        rr=[r for r in oracle if r['head']==k]
        if rr:rows.append(dict(head=k,correct=None,images=None,accuracy=None,oracle_probe_accuracy=sum(r['correct'] for r in rr)/sum(r['images'] for r in rr)))
    atomic(folder/'done.json',{'job':j,'rows':rows,'elapsed_seconds':time.monotonic()-start})

def launch(a,jobs):
    q=queue.Queue();errors=[];lock=threading.Lock()
    for j in jobs:q.put(j)
    def work(gpu):
        while True:
            try:j=q.get_nowait()
            except queue.Empty:return
            folder=Path(a.root)/'jobs'/j['id'];folder.mkdir(parents=True,exist_ok=True);done=folder/'done.json'
            try:
                if done.exists():
                    if json.loads(done.read_text())['job']!=j:raise RuntimeError('Job identity changed: '+j['id'])
                    if not (folder/'batches.csv').exists() or not (folder/'segments.csv').exists():raise RuntimeError('Missing completed output: '+j['id'])
                    continue
                atomic(folder/'job.json',j);print(f'GPU {gpu}: {j["id"]}',flush=True)
                with (folder/'log.txt').open('w') as log:
                    cmd=[sys.executable,str(HERE/'run.py'),'--job',str(folder/'job.json'),'--device','cpu' if gpu=='cpu' else f'cuda:{gpu}'];subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            except Exception as exc:
                with lock:errors.append(f'{j["id"]}: {exc}; see {folder}/log.txt')
                return
    threads=[threading.Thread(target=work,args=(g,)) for g in a.gpus]
    for t in threads:t.start()
    for t in threads:t.join()
    if errors:raise RuntimeError('\n'.join(errors))

def read(a,j):return json.loads((Path(a.root)/'jobs'/j['id']/'done.json').read_text())
def job(a,ds,token,module,stage,recipe,s,lam,mus,seedval,tag,cycles=1):
    j=dict(dataset=ds,module=module,stage=stage,recipe=recipe,settings=asdict(s),lam=lam,mus=list(mus),seed=seedval,tag=tag,cycles=cycles,workers=a.workers,batch=a.batch,root=str(a.root),data_dir=str(a.data_dir),imagenet_c=str(a.imagenet_c) if a.imagenet_c else None,source_fingerprint=token)
    j['id']=f'{module}_{ds}_{recipe}_{tag}_l{lam:g}_s{seedval}_{digest(j)[:12]}';return j

def compatibility(a,ds):
    m=json.loads((Path(a.root)/'data'/ds/'manifest.json').read_text())['dataset'];m=dict(m)
    if 'target_files' in m:m['target_files']={k:v[0] for k,v in m['target_files'].items()}
    return digest({'data':m,'batch':a.batch,'code':fingerprint()})

def select(a,ds,token,recipe):
    dest=Path(a.root)/'selection'/f'{ds}_{recipe}.json';cs=candidates(ds,recipe);compat=compatibility(a,ds)
    if a.selection_dir:
        src=Path(a.selection_dir)/dest.name;record=json.loads(src.read_text())
        if record.get('compatibility')!=compat or record.get('dataset')!=ds or record.get('recipe')!=recipe:raise ValueError(f'Incompatible selection: {src}')
        atomic(dest,record);return Settings(**record['selected']['settings'])
    if a.fixed_settings:
        s=base(ds,recipe);atomic(dest,{'dataset':ds,'recipe':recipe,'criterion':'prespecified reference; no search','selected':{'settings':asdict(s)},'source_fingerprint':token,'compatibility':compat});return s
    jobs=[job(a,ds,token,'Validation','validation',recipe,s,lam,(lam,),44,f'candidate{i}',cycles=3) for i,s in enumerate(cs) for lam in (0.,1.)];launch(a,jobs)
    rows=[]
    for i,s in enumerate(cs):
        scores=[]
        for j in jobs[2*i:2*i+2]:scores.append(next(r['accuracy'] for r in read(a,j)['rows'] if r['head']==f'mu_{j["lam"]:g}'))
        rows.append(dict(candidate=i,score=sum(scores)/2,fixed=scores[0],coupled=scores[1],settings=asdict(s)))
    best=max(rows,key=lambda r:r['score']);atomic(dest,{'dataset':ds,'recipe':recipe,'criterion':'mean of fixed and coupled validation accuracy, 3 cycles, seed 44','candidates':rows,'selected':best,'source_fingerprint':token,'compatibility':compat});return Settings(**best['settings'])

def conditions(module,s):
    if module=='Stability':
        return [('reference',s),('lr_1e-6',replace(s,lr=1e-6)),('lr_1e-5',replace(s,lr=1e-5)),('lr_1e-4',replace(s,lr=1e-4)),('cosine',replace(s,geometry='cosine')),('smoothed_bn',replace(s,bn_weight=.2)),('constrained',replace(s,projector='diagonal')),('temporal',replace(s,temporal=.95)),('blend',replace(s,blend=.1))]
    if module=='Plasticity':return [('primary',s),('blend_reference',replace(s,blend=.1))] if s.geometry=='euclidean' else [('primary',s)]
    if module=='Cancellation':return [('primary',s),('blend_reference',replace(s,blend=.1))] if s.geometry=='euclidean' else [('primary',s)]
    return [('primary',s)]

def aggregate(a,module,jobs):
    rows=[];probes_rows=[];cancels=[]
    for j in jobs:
        r=read(a,j);meta={k:j[k] for k in ('id','dataset','recipe','tag','lam','seed')};rows.extend(dict(**meta,**x) for x in r['rows']);p=Path(a.root)/'jobs'/j['id']
        if (p/'oracle.csv').exists():
            with (p/'oracle.csv').open() as f:probes_rows.extend(dict(**meta,**x) for x in csv.DictReader(f))
        if module=='Cancellation':
            with (p/'batches.csv').open() as f:br=list(csv.DictReader(f))
            good=[b for b in br if b['cancellation_ratio']!=''];rat=[float(b['cancellation_ratio']) for b in good];g=[float(b['encoder_gain']) for b in good];rev=[float(b['projection_reversal']) for b in good]
            cancels.append(dict(**meta,batches=len(br),positive_gain_batches=len(good),excluded_batches=len(br)-len(good),median_ratio=statistics.median(rat) if rat else None,ratio_of_sums=sum(rev)/sum(g) if g else None,fraction_full_reversal=sum(x>=1 for x in rat)/len(rat) if rat else None))
    folder=Path(a.root)/module;folder.mkdir(exist_ok=True);csvsave(folder/'runs.csv',rows);csvsave(folder/'oracle.csv',probes_rows);csvsave(folder/'cancellation.csv',cancels)
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in ('dataset','recipe','tag','lam','head')),[]).append(r)
    summary=[]
    for key,rs in groups.items():
        row=dict(zip(('dataset','recipe','tag','lam','head'),key));row['seeds']=len(rs)
        for metric in ('accuracy','oracle_probe_accuracy'):
            v=[r[metric] for r in rs if r[metric] is not None];row[metric+'_mean']=statistics.mean(v) if v else None;row[metric+'_sd']=statistics.stdev(v) if len(v)>1 else None
        summary.append(row)
    csvsave(folder/'summary.csv',summary)
    # Seed-paired contrasts relative to fixed classification on each encoder.
    idx={(r['dataset'],r['recipe'],r['tag'],r['lam'],r['seed'],r['head']):r for r in rows};paired=[]
    for key,r in idx.items():
        if not r['head'].startswith('mu_'):continue
        fixed=idx.get(key[:-1]+('mu_0',));baseline=idx.get(key[:3]+(0.,key[4],key[5]));paired.append(dict(dataset=key[0],recipe=key[1],tag=key[2],lam=key[3],seed=key[4],head=key[5],inference_delta_pp=100*(r['accuracy']-fixed['accuracy']) if fixed else None,optimization_delta_pp=100*(r['accuracy']-baseline['accuracy']) if baseline else None,probe_inference_delta_pp=100*(r['oracle_probe_accuracy']-fixed['oracle_probe_accuracy']) if fixed and r['oracle_probe_accuracy'] is not None and fixed['oracle_probe_accuracy'] is not None else None))
    csvsave(folder/'paired.csv',paired)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--modules',nargs='+',choices=['Plasticity','Exact','Cancellation','Stability','Scale'],default=['Plasticity']);p.add_argument('--datasets',nargs='+',choices=['10','100'],default=['10','100']);p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--workers',type=int,default=2);p.add_argument('--batch',type=int,default=64);p.add_argument('--seeds',nargs='+',type=int,default=[101,102,103]);p.add_argument('--root',type=Path,default=Path.home()/'results/ldcTTA_Paper');p.add_argument('--data-dir',type=Path,default=Path.home()/'data');p.add_argument('--imagenet-c',type=Path);p.add_argument('--fixed-settings',action='store_true',help='skip search, use declared reference settings (separate output root)');p.add_argument('--selection-dir',type=Path,help='reuse validated selection JSONs copied from another VM');p.add_argument('--validate-only',action='store_true');p.add_argument('--smoke-only',action='store_true');p.add_argument('--job');p.add_argument('--device',default='cpu');a=p.parse_args()
    if a.fixed_settings and a.selection_dir:p.error('Choose either --fixed-settings or --selection-dir')
    if a.job:execute(json.loads(Path(a.job).read_text()),a.device);return
    a.root=a.root.resolve();a.data_dir=a.data_dir.resolve();a.root.mkdir(parents=True,exist_ok=True)
    if len(set(a.gpus))!=len(a.gpus) or len(set(a.seeds))!=len(a.seeds) or a.batch<2:raise ValueError('Invalid devices/seeds/batch')
    import fcntl
    with (a.root/'scheduler.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev='cpu' if a.gpus[0]=='cpu' else f'cuda:{a.gpus[0]}';datasets=(list(a.datasets) if any(m!='Scale' for m in a.modules) else [])+(['imagenet'] if 'Scale' in a.modules else []);tokens={ds:cache_source(a,ds,dev) for ds in datasets};selected={}
        if torch.cuda.is_available():torch.cuda.empty_cache()
        for ds in datasets:
            for recipe in ('raw','conservative'):
                s=base(ds,recipe);smokes=[job(a,ds,tokens[ds],'Smoke','smoke',recipe,s,l,(0.,1.),44,'reference') for l in (0.,1.)];launch(a,smokes)
                if not a.smoke_only:selected[ds,recipe]=select(a,ds,tokens[ds],recipe)
        if a.smoke_only or a.validate_only:return
        for module in a.modules:
            jobs=[]
            for ds in (['imagenet'] if module=='Scale' else a.datasets):
                for recipe in (('raw',) if module=='Stability' else ('raw','conservative')):
                    s=selected[ds,recipe];seen=set()
                    for tag,c in conditions(module,s):
                        sig=digest(asdict(c))
                        if sig in seen:continue
                        seen.add(sig);ls=MOVES if module=='Plasticity' and tag=='primary' else (0.,1.);mus=MOVES if module in ('Plasticity','Cancellation') else (0.,1.)
                        for lam in ls:
                            for sd in a.seeds:jobs.append(job(a,ds,tokens[ds],'Plasticity' if module=='Cancellation' else module,'test',recipe,c,lam,mus,sd,tag))
            launch(a,jobs);aggregate(a,module,jobs)
if __name__=='__main__':main()

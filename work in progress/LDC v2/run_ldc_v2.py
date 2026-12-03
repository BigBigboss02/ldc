"""Run LDC V2 on one VM, distributing independent jobs over its GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys

from ldc_v2 import Settings, write_csv, write_json

HERE = Path(__file__).resolve().parent

def setting_id(s):
    return hashlib.sha256(json.dumps(asdict(s),sort_keys=True).encode()).hexdigest()[:12]


def unique(settings):
    return list(dict.fromkeys(settings))


def job(s, stage, seed, cycles):
    return dict(id=f'{stage}_{setting_id(s)}_seed{seed}_c{cycles}',stage=stage,seed=seed,cycles=cycles,settings=asdict(s))


def stage_one():
    return [replace(Settings(), encoder_lr=lr) for lr in (1e-7,5e-7,1e-6,5e-6,1e-5,5e-5,1e-4)]


def stage_two(best):
    # One-factor perturbations around the best LR, not a Cartesian product.
    return unique([best]+[replace(best,temperature=v) for v in (5.,25.,50.)]+
        [replace(best,diversity_weight=v) for v in (.25,1.)]+
        [replace(best,projector_lr=v) for v in (1e-5,1e-3)]+
        [replace(best,projector_steps=v) for v in (1,10)]+
        [replace(best,projector_reg=v) for v in (0.,.01)]+
        [replace(best,projector_type='linear')])


class Scheduler:
    def __init__(self,args): self.a=args
    def command(self, action, gpu, path=None):
        a=self.a
        cmd=[sys.executable,'-u',str(HERE/'ldc_v2.py'),action,'--root',str(a.root),'--data-dir',str(a.data_dir),'--workers',str(a.workers)]
        if path: cmd+=['--job',str(path)]
        env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu); env['OMP_NUM_THREADS']='1'; env['MKL_NUM_THREADS']='1'
        return cmd,env
    def prepare(self):
        cmd,env=self.command('prepare',self.a.gpus[0]); subprocess.run(cmd,env=env,check=True,cwd=HERE)
    def phase(self,jobs):
        root=self.a.root; q=queue.Queue()
        for j in jobs: q.put(j)
        def worker(gpu):
            errors=[]
            while True:
                try: j=q.get_nowait()
                except queue.Empty: break
                jid=j['id']; spec=root/'specs'/f'{jid}.json'; log=root/'logs'/f'{jid}.log'
                write_json(spec,j); log.parent.mkdir(parents=True,exist_ok=True)
                cmd,env=self.command('run',gpu,spec)
                print(f'GPU {gpu}: {jid} {j["settings"]}',flush=True)
                with log.open('a') as f:
                    f.write(f'\n--- GPU {gpu} ---\n'); f.flush()
                    p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=HERE)
                if p.returncode: errors.append(jid); print(f'FAILED {jid}: see {log}',flush=True)
                else:
                    result=self.result(j); print(f'GPU {gpu} DONE {jid}: {result["selection_score"]:.2%}',flush=True)
                q.task_done()
            return errors
        with ThreadPoolExecutor(max_workers=len(self.a.gpus)) as pool:
            futures=[pool.submit(worker,g) for g in self.a.gpus]
            failures=[j for f in futures for j in f.result()]
        if failures: raise RuntimeError(f'Phase failed; no selection/testing performed: {failures}. Fix errors and rerun same command to reuse completed jobs.')
        return [self.result(j) for j in jobs]
    def result(self,j):
        r=json.loads((self.a.root/'jobs'/j['id']/'run.json').read_text())
        if r['identity']['job']!=j: raise RuntimeError('Job spec mismatch')
        return r


def ranked(rows):
    groups={}
    for r in rows:
        s=Settings(**r['identity']['job']['settings']); groups.setdefault(s,[]).append(r['selection_score'])
    return sorted(groups,key=lambda s:(-statistics.mean(groups[s]),setting_id(s)))


def search_csv(root,name,rows):
    write_csv(root/name,[dict(job=r['identity']['job']['id'],seed=r['identity']['job']['seed'],cycles=r['identity']['job']['cycles'],**r['identity']['job']['settings'],selection_score=r['selection_score'],overall_accuracy=r['accuracy'],last_segment_accuracy=r['last_segment_accuracy'],images=r['images'],batches=r['batches'],elapsed_seconds=r['elapsed_seconds']) for r in rows])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1]); p.add_argument('--workers',type=int,default=2)
    p.add_argument('--root',type=Path,default=HERE/'results/ldc_v2'); p.add_argument('--data-dir',type=Path,default=HERE/'data')
    p.add_argument('--smoke',action='store_true'); p.add_argument('--no-test',action='store_true')
    a=p.parse_args(); a.root=a.root.resolve(); a.data_dir=a.data_dir.resolve()
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0: p.error('List distinct nonnegative physical GPU indices')
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'scheduler.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another V2 scheduler is using this output root')
        sch=Scheduler(a); sch.prepare()
        if a.smoke:
            sch.phase([job(Settings(),'smoke',44+i,1) for i in range(len(a.gpus))]); print('Smoke complete. Not research results.'); return
        print('Stage 1: seven encoder learning rates; one 600-batch validation cycle each.',flush=True)
        r1=sch.phase([job(s,'short',44,1) for s in stage_one()]); search_csv(a.root,'stage1.csv',r1)
        best=ranked(r1)[0]
        print('Stage 2: one-factor changes around the best learning rate.',flush=True)
        already={setting_id(Settings(**r['identity']['job']['settings'])) for r in r1}
        r2=sch.phase([job(s,'short',44,1) for s in stage_two(best) if setting_id(s) not in already]); search_csv(a.root,'stage2.csv',r2)
        print('Stage 3: best four short-search candidates, two seeds, four cycles each.',flush=True)
        finalists=ranked(r1+r2)[:4]
        r3=sch.phase([job(s,'long',seed,4) for s in finalists for seed in (44,45)]); search_csv(a.root,'stage3.csv',r3)
        winner=ranked(r3)[0]; selected=[r for r in r3 if r['identity']['job']['settings']==asdict(winner)]
        selection=dict(settings=asdict(winner),mean_validation_severity5_accuracy=statistics.mean(r['selection_score'] for r in selected),validation_seeds=[44,45],cycles=4,selection_rule='highest mean severity-5 accuracy across four cycles and two seeds',checkpoint_sha256=selected[0]['identity']['checkpoint_sha256'],confirmatory=False)
        write_json(a.root/'selected_hyperparameters.json',selection); print('Selected:',selection,flush=True)
        if a.no_test: print('Validation done; testing disabled.'); return
        print('Stage 4: exploratory comparison on V1 test IDs, three seeds. Do not use for further hyperparameter selection.',flush=True)
        tests=sch.phase([job(winner,'test',seed,1) for seed in (101,102,103)])
        search_csv(a.root,'test_runs.csv',tests)
        acc=[r['accuracy'] for r in tests]
        summary=dict(method='ldc_v2',validation_accuracy=selection['mean_validation_severity5_accuracy'],mean_test_accuracy=statistics.mean(acc),sample_std_test_accuracy=statistics.stdev(acc),mean_last_segment_accuracy=statistics.mean(r['last_segment_accuracy'] for r in tests),number_of_runs=len(tests))
        write_csv(a.root/'summary.csv',[summary]); print('FINAL EXPLORATORY RESULTS:',summary,flush=True)

if __name__=='__main__': main()

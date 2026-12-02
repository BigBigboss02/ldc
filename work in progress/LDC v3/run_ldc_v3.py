"""Run LDC V3 on one VM, distributing independent jobs over its GPUs."""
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

from ldc_v3 import Settings, write_csv, write_json

HERE = Path(__file__).resolve().parent

def setting_id(s):
    return hashlib.sha256(json.dumps(asdict(s),sort_keys=True).encode()).hexdigest()[:12]


def job(s, stage, seed, cycles):
    return dict(id=f'{stage}_{setting_id(s)}_seed{seed}_c{cycles}',stage=stage,seed=seed,cycles=cycles,settings=asdict(s))


class Scheduler:
    def __init__(self,args): self.a=args
    def command(self, action, gpu, path=None):
        a=self.a
        cmd=[sys.executable,'-u',str(HERE/'ldc_v3.py'),action,'--root',str(a.root),'--data-dir',str(a.data_dir),'--workers',str(a.workers)]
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


def search_csv(root,name,rows):
    write_csv(root/name,[dict(job=r['identity']['job']['id'],seed=r['identity']['job']['seed'],cycles=r['identity']['job']['cycles'],**r['identity']['job']['settings'],selection_score=r['selection_score'],overall_accuracy=r['accuracy'],last_segment_accuracy=r['last_segment_accuracy'],images=r['images'],batches=r['batches'],elapsed_seconds=r['elapsed_seconds']) for r in rows])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1]); p.add_argument('--workers',type=int,default=2)
    p.add_argument('--root',type=Path,default=HERE/'results/ldc_v3'); p.add_argument('--data-dir',type=Path,default=HERE/'data')
    p.add_argument('--smoke',action='store_true'); p.add_argument('--validate',action='store_true',help='Optional long validation of the same fixed configuration, not a search'); p.add_argument('--no-test',action='store_true',help='Requires --validate; run validation only')
    a=p.parse_args();
    if a.no_test and not a.validate: p.error('--no-test requires --validate')
    if a.smoke and (a.validate or a.no_test): p.error('--smoke is separate from full runs')
    a.root=a.root.resolve(); a.data_dir=a.data_dir.resolve()
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0: p.error('List distinct nonnegative physical GPU indices')
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'scheduler.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another V3 scheduler is using this output root')
        sch=Scheduler(a); sch.prepare()
        if a.smoke:
            sch.phase([job(Settings(),'smoke',44+i,1) for i in range(len(a.gpus))]); print('Smoke complete. Not research results.'); return
        settings = Settings()
        record = dict(settings=asdict(settings), selection_rule='Fixed a priori for this exploratory run; no hyperparameter search', confirmatory=False)
        write_json(a.root/'fixed_hyperparameters.json',record)
        validation_accuracy = None
        if a.validate:
            print('Optional long validation of ONE fixed configuration (two seeds). No selection.',flush=True)
            validation=sch.phase([job(settings,'long',seed,4) for seed in (44,45)])
            search_csv(a.root,'validation_runs.csv',validation)
            validation_accuracy=statistics.mean(r['selection_score'] for r in validation)
        if a.no_test:
            print('Validation only complete:',validation_accuracy,flush=True); return
        print('Exploratory testing: one fixed configuration, three independent seeds.',flush=True)
        tests=sch.phase([job(settings,'test',seed,1) for seed in (101,102,103)])
        search_csv(a.root,'test_runs.csv',tests)
        acc=[r['accuracy'] for r in tests]
        summary=dict(method='ldc_v3',validation_accuracy=validation_accuracy,mean_test_accuracy=statistics.mean(acc),sample_std_test_accuracy=statistics.stdev(acc),mean_last_segment_accuracy=statistics.mean(r['last_segment_accuracy'] for r in tests),number_of_runs=len(tests))
        write_csv(a.root/'summary.csv',[summary]); print('FINAL EXPLORATORY RESULTS:',summary,flush=True)

if __name__=='__main__': main()

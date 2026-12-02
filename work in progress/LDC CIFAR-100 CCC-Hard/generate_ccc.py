"""Run the official CCC generator, optionally stopping after the first N images.
A prefix uses the original corruption selection, calibrations and transforms;
it is a pilot, not the full official evaluation. Run from a fresh destination.
"""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--imagenet-val',type=Path,required=True);p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[43,44,45],default=44);p.add_argument('--speed',type=int,choices=[1000,2000,5000],default=2000)
    p.add_argument('--images',type=int,default=150000);a=p.parse_args()
    if not 1<=a.images<=7500000:raise ValueError('Invalid prefix length')
    repo=a.repo.resolve();val=a.imagenet_val.resolve();dest=a.dest.resolve();src=repo/'generate.py'
    classes=sorted(x.name for x in val.iterdir() if x.is_dir())
    if len(classes)!=1000 or not all(re.fullmatch(r'n\d{8}',s) for s in classes):raise ValueError('Expected ImageNet val with 1000 synset folders')
    name=f'baseline_0_transition+speed_{a.speed}_seed_{a.seed}'; run=dest/name
    if run.exists():raise FileExistsError(f'{run} already exists. Do not mix partially regenerated shards; use a fresh destination for this stream.')
    code=src.read_text();pat=r'(?m)^(\s*cutoff\s*=\s*)7500000\b'
    edited,n=re.subn(pat,lambda m:m[1]+str(a.images),code)
    if n!=1:raise RuntimeError('Official generator changed; inspect cutoff manually. No files modified.')
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():raise RuntimeError('Use unmodified official generator checkout')
    idx=(a.seed-43)*3+[1000,2000,5000].index(a.speed);dest.mkdir(parents=True,exist_ok=True)
    meta=dict(generator_commit=commit,original_sha256=hashlib.sha256(code.encode()).hexdigest(),baseline=0,speed=a.speed,seed=a.seed,requested_images=a.images,prefix=a.images!=7500000)
    manifest=dest/(name+'.generation.json');manifest.write_text(json.dumps(dict(meta,status='started'),indent=2))
    # Official script's cwd is important for its auxiliary frost assets.
    os.chdir(repo);sys.path.insert(0,str(repo));sys.argv=[str(src),'--imagenetval',str(val),'--dest',str(dest),'--baseline','0','--processind',str(idx),'--totalprocesses','9']
    exec(compile(edited,str(src),'exec'),{'__name__':'__main__','__file__':str(src)})
    manifest.write_text(json.dumps(dict(meta,status='complete',shards=[(x.name,x.stat().st_size) for x in sorted(run.glob('serial_*.tar'))]),indent=2))
    print('Generation completed',run,flush=True)
if __name__=='__main__':main()

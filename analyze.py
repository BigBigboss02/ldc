"""Make paper-ready diagnostic plots from completed result CSVs. No test-based selection."""
import argparse,csv,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def num(s):return float(s) if s not in ('',None) else np.nan
def save(fig,path):fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches='tight');plt.close(fig)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'results/ldcTTA_Paper');a=p.parse_args();out=a.root/'figures';out.mkdir(exist_ok=True)
    for mod in ('Plasticity','Exact','Stability','Scale'):
        path=a.root/mod/'summary.csv'
        if not path.exists():continue
        rows=read(path);groups=defaultdict(list)
        for r in rows:groups[r['dataset'],r['recipe'],r['tag']].append(r)
        if mod=='Plasticity':
            for (ds,recipe,tag),rs in groups.items():
                v=[r for r in rs if r['head'].startswith('mu_')];ls=sorted({num(r['lam']) for r in v});ms=sorted({float(r['head'][3:]) for r in v});matrix=np.full((len(ls),len(ms)),np.nan)
                for r in v:matrix[ls.index(num(r['lam'])),ms.index(float(r['head'][3:]))]=100*num(r['accuracy_mean'])
                fig,ax=plt.subplots(figsize=(6.4,4.8));im=ax.imshow(matrix,aspect='auto');fig.colorbar(im,ax=ax,label='Online accuracy (%)');ax.set_xticks(range(len(ms)),[str(m) for m in ms]);ax.set_yticks(range(len(ls)),[str(l) for l in ls]);ax.set_xlabel('Inference movement μ');ax.set_ylabel('Optimization movement λ');ax.set_title(f'{ds} • {recipe} • {tag}');save(fig,out/f'{mod}_{ds}_{recipe}_{tag}.pdf')
                probes=[r for r in rs if r['head'] in ('target_oracle','fc')];fig,ax=plt.subplots(figsize=(6,3.6))
                for head in ('target_oracle','fc'):
                    rr=sorted((r for r in probes if r['head']==head),key=lambda r:num(r['lam']));ax.errorbar([num(r['lam']) for r in rr],[100*num(r['oracle_probe_accuracy_mean']) for r in rr],yerr=[100*num(r['oracle_probe_accuracy_sd']) if r['oracle_probe_accuracy_sd'] else 0. for r in rr],label=head,marker='o')
                ax.set(xlabel='Optimization movement λ',ylabel='Held-out diagnostic accuracy (%)',title=f'{ds} • {recipe} • {tag}');ax.legend();save(fig,out/f'{mod}_{ds}_{recipe}_{tag}_oracle.pdf')
        if mod in ('Exact','Scale'):
            for (ds,recipe,tag),rs in groups.items():
                heads=['mu_0','mu_1','exact_source','target_oracle','fc'];fig,ax=plt.subplots(figsize=(7,3.8));xx=np.arange(len(heads));width=.35
                for i,l in enumerate((0.,1.)):
                    lookup={r['head']:r for r in rs if num(r['lam'])==l};ax.bar(xx+(i-.5)*width,[100*num(lookup.get(h,{}).get('oracle_probe_accuracy_mean')) for h in heads],width,label=f'λ={l:g}')
                ax.set_xticks(xx,['Fixed','Learned','Exact source','Target oracle','FC'],rotation=15);ax.set_ylabel('Held-out diagnostic accuracy (%)');ax.set_title(f'{ds} • {recipe}');ax.legend();save(fig,out/f'{mod}_{ds}_{recipe}_{tag}.pdf')
        if mod=='Stability':
            for ds in sorted({r['dataset'] for r in rows}):
                values=[]
                for (dd,recipe,tag),rs in groups.items():
                    if dd!=ds:continue
                    look={(num(r['lam']),r['head']):100*num(r['accuracy_mean']) for r in rs};values.append((tag,look[(1.,'mu_1')]-look[(0.,'mu_0')],look[(0.,'mu_1')]-look[(0.,'mu_0')]))
                fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(values));ax.barh(x-.17,[v[1] for v in values],.34,label='Coupled − fixed');ax.barh(x+.17,[v[2] for v in values],.34,label='Decoupled − fixed');ax.set_yticks(x,[v[0] for v in values]);ax.axvline(0,color='gray',linewidth=1);ax.set_xlabel('Accuracy difference (pp)');ax.legend();save(fig,out/f'Stability_{ds}.pdf')
    c=a.root/'Cancellation/cancellation.csv'
    if c.exists():
        groups=defaultdict(list)
        for r in read(c):groups[(r['dataset'],r['recipe'],r['tag'],r['lam'])].append(r)
        fig,ax=plt.subplots(figsize=(8,max(3,len(groups)*.24)));keys=list(groups);x=np.arange(len(keys));v=[np.nanmean([num(r['ratio_of_sums']) for r in groups[k]]) for k in keys];ax.barh(x,v);ax.set_yticks(x,[' / '.join(k) for k in keys]);ax.axvline(1,color='gray',linestyle='--');ax.set_xlabel('Sum of reversal / sum of positive encoder gains');save(fig,out/'Cancellation.pdf')
    print(f'Plots saved in {out}')
if __name__=='__main__':main()

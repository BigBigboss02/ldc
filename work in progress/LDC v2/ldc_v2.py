"""LDC V2: one continual TTA method with batch-statistics transport.
Place beside the original config.py, data.py, model.py (not replacements).
"""
import argparse
import copy
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXPECTED_CHECKPOINT = '72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0'

@dataclass(frozen=True)
class Settings:
    encoder_lr: float = 1e-5
    temperature: float = 10.0  # inverse temperature / logit scale
    diversity_weight: float = 0.5
    projector_lr: float = 1e-4
    projector_steps: int = 5
    projector_reg: float = 1e-3
    projector_type: str = 'residual'  # residual = I + W, W starts at zero


def sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def write_csv(path, rows):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def entropy(prob):
    return -(prob * prob.clamp_min(1e-12).log()).sum(-1)


class DriftCompensator(nn.Module):
    """Fit transport on paired unlabeled features; transport prototypes, not labels.
    Reset the map to identity per transition; persistent prototypes carry state.
    Both parameterizations represent a full affine map. Regularization favors identity.
    """
    def __init__(self, dim, settings, device):
        super().__init__()
        self.s = settings
        self.linear = nn.Linear(dim, dim, bias=True, device=device)
        self.register_buffer('eye', torch.eye(dim, device=device))

    def forward(self, x):
        y = self.linear(x)
        return x + y if self.s.projector_type == 'residual' else y

    def transport(self, old, new, prototypes):
        old, new = old.detach(), new.detach()
        with torch.no_grad():
            self.linear.weight.copy_(torch.zeros_like(self.eye) if self.s.projector_type == 'residual' else self.eye)
            self.linear.bias.zero_()
        opt = torch.optim.Adam(self.linear.parameters(), lr=self.s.projector_lr)
        # Dimensionless error relative to the feature energy, not batch labels.
        energy = new.square().mean().clamp_min(1e-6)
        target_w = 0.0 if self.s.projector_type == 'residual' else self.eye
        with torch.enable_grad():
            for _ in range(self.s.projector_steps):
                opt.zero_grad(set_to_none=True)
                err = F.mse_loss(self(old), new) / energy
                reg = (self.linear.weight - target_w).square().sum() / self.eye.shape[0] + self.linear.bias.square().mean()
                (err + self.s.projector_reg * reg).backward()
                opt.step()
        with torch.no_grad():
            before = F.mse_loss(old, new).item()
            after = F.mse_loss(self(old), new).item()
            moved = self(prototypes.detach()).detach()
            if not torch.isfinite(moved).all(): raise FloatingPointError('Nonfinite transported prototypes')
        return moved, before, after


class LDC(nn.Module):
    """Pre-gradient predictions in current target-BN space.
    Previous snapshot uses exact biased moments from the previous predicted batch.
    Map from previous space to current space on the *same* unlabeled inputs.
    The encoder gradient update is accounted for at the next batch transition.
    """
    def __init__(self, net, prototypes, settings):
        super().__init__()
        self.s = settings
        self.net = net
        self.previous = copy.deepcopy(net).eval().requires_grad_(False)
        self.register_buffer('prototypes', prototypes.detach().clone())
        self.net.eval().requires_grad_(False)
        self.current_bn = {name: m for name,m in self.net.named_modules() if isinstance(m, nn.BatchNorm2d)}
        self.old_bn = {name: m for name,m in self.previous.named_modules() if isinstance(m, nn.BatchNorm2d)}
        if not self.current_bn or any(m.running_mean is None for m in self.old_bn.values()):
            raise ValueError('Expected ResNet BatchNorm2d layers with source running moments')
        self.moments = {}
        self.handles = []
        params = []
        for name, m in self.current_bn.items():
            m.train(); m.track_running_stats = False
            if m.affine:
                m.weight.requires_grad_(True); m.bias.requires_grad_(True)
                params.extend([m.weight,m.bias])
            def capture(module, inputs, name=name):
                with torch.no_grad():
                    a = inputs[0].detach()
                    var, mean = torch.var_mean(a, dim=(0,2,3), unbiased=False)
                    self.moments[name] = (mean, var)
            self.handles.append(m.register_forward_pre_hook(capture))
        self.opt = torch.optim.Adam(params, lr=settings.encoder_lr)
        self.projector = DriftCompensator(prototypes.shape[1], settings, prototypes.device)

    @torch.no_grad()
    def save_space(self):
        # Snapshot all parameters BEFORE the gradient step, and exact moments of the
        # current forward. Do not copy BN's untouched source running buffers.
        for (_, src), (_, dst) in zip(self.net.named_parameters(), self.previous.named_parameters()):
            dst.copy_(src)
        for name, (mean,var) in self.moments.items():
            self.old_bn[name].running_mean.copy_(mean)
            self.old_bn[name].running_var.copy_(var)

    def step(self, images):
        with torch.no_grad(): old = self.previous(images)
        self.moments.clear()
        with torch.enable_grad():
            features = self.net(images)
            moved, before, after = self.projector.transport(old, features, self.prototypes)
            self.prototypes.copy_(moved)
            # Cosine distance logits; temperature here is inverse temperature (scale).
            logits = self.s.temperature * (F.normalize(features, dim=1) @ F.normalize(self.prototypes, dim=1).T)
            prob = logits.softmax(1)
            individual = entropy(prob).mean()
            marginal = entropy(prob.mean(0))
            loss = individual - self.s.diversity_weight * marginal
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite adaptation loss')
            self.save_space()
            self.opt.zero_grad(set_to_none=True)
            loss.backward(); self.opt.step()
        return logits.detach(), features.detach(), dict(encoder_loss=loss.item(), individual_entropy=individual.item(), marginal_entropy=marginal.item(), projector_mse_before=before, projector_mse_after=after)


def load_encoder(path, device):
    # Authoritative V1 loader preserves checkpoint format and CIFAR stem.
    from model import load_source_model
    net = load_source_model(path, device).eval()
    if not hasattr(net, 'fc') or not isinstance(net.fc, nn.Linear) or net.fc.out_features != 10:
        raise ValueError('Expected the original ResNet-18 with a 10-class linear fc head')
    net.fc = nn.Identity()
    return net.to(device)


@torch.no_grad()
def prepare_prototypes(data_dir, out, device, workers, digest):
    from data import MEAN, STD
    from torchvision import datasets, transforms
    import torchvision
    # Source TRAIN labels only; no target information. Match original normalization.
    cache = out / 'source_prototypes.pt'
    identity = dict(checkpoint=digest, mean=list(MEAN), std=list(STD), dataset='CIFAR10 train all 50000', feature='pre-fc raw mean', torch=str(torch.__version__), torchvision=str(torchvision.__version__), model_code=sha(Path(__file__).with_name('model.py')), data_code=sha(Path(__file__).with_name('data.py')))
    if cache.exists():
        obj = torch.load(cache, map_location='cpu', weights_only=True)
        if obj['identity'] != identity: raise ValueError('Prototype cache provenance mismatch; use a new output directory')
        return cache
    # Locate an already downloaded torchvision CIFAR10 archive if present.
    roots = [data_dir, data_dir/'cifar10', data_dir/'CIFAR-10', data_dir/'cifar-10']
    root = next((p for p in roots if (p/'cifar-10-batches-py').is_dir()), data_dir)
    ds = datasets.CIFAR10(str(root), train=True, download=True,
            transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)]))
    loader = torch.utils.data.DataLoader(ds,batch_size=256,shuffle=False,num_workers=workers)
    net = load_encoder(data_dir/'resnet18.pt', device)
    sums = None; counts = torch.zeros(10, device=device)
    for x,y in loader:
        z = net(x.to(device)); y=y.to(device)
        if sums is None: sums=torch.zeros(10,z.shape[1],device=device)
        sums.index_add_(0,y,z); counts.index_add_(0,y,torch.ones_like(y,dtype=torch.float32))
    if counts.sum().item()!=50000 or (counts==0).any(): raise ValueError('Invalid source training set')
    out.mkdir(parents=True,exist_ok=True)
    tmp=cache.with_suffix('.tmp'); torch.save(dict(identity=identity, prototypes=(sums/counts[:,None]).cpu()),tmp); tmp.replace(cache)
    return cache


def original_protocol():
    from config import get_protocol
    from data import split_image_ids
    p=get_protocol('full'); splits=split_image_ids(p)
    if (p.batch_size != 64 or tuple(p.severities)!=(5,) or len(p.corruptions)!=15 or len(splits['validation'])!=500 or len(splits['test'])!=9500 or tuple(p.test_stream_seeds)!=(101,102,103)):
        raise ValueError('V1 full protocol differs from the expected benchmark')
    ref=json.loads(Path(__file__).with_name('ldc_v2_protocol_reference.json').read_text())
    if json.loads(json.dumps(asdict(p)))!=ref['protocol'] or np.asarray(splits['validation']).tolist()!=ref['validation_ids']:
        raise ValueError('Original protocol or validation ID order does not match the archived V1 run')
    return p,splits


def run_stream(data_dir, protocol, ids, settings, proto_path, seed, device, workers, stage, cycles, diagnostic=False):
    from data import stream_segments
    seed_all(seed)
    proto=torch.load(proto_path,map_location='cpu',weights_only=True)['prototypes'].to(device)
    model=LDC(load_encoder(data_dir/'resnet18.pt', device),proto,settings)
    batches=[]; segments=[]; n_all=ok_all=0; batch_no=0; start=time.monotonic()
    if stage=='test': plan=[(0,5,seed,protocol)]
    elif stage=='smoke': plan=[(0,5,seed,replace(protocol,corruptions=tuple(protocol.corruptions[:2]),severities=(5,),image_cap=64))]
    else:
        # 500 held-out identities only. 5 severity blocks x 15 corruptions per cycle.
        # Distinct ordering seed per block; repeat identities deliberately for long-horizon tuning.
        plan=[(cycle,sev,seed+1009*cycle+37*sev,replace(protocol,severities=(sev,))) for cycle in range(cycles) for sev in (1,2,3,4,5)]
    for cycle,sev,stream_seed,p in plan:
        for corruption,severity,loader in stream_segments(data_dir/'CIFAR-10-C',p,ids,stream_seed,workers):
            n=ok=0; pred_counts=torch.zeros(10,dtype=torch.long); oracle_sums=None; oracle_counts=torch.zeros(10,device=device); diag_sum=0.; diag_count=0
            for x,y in loader:
                x=x.to(device,non_blocking=True)
                logits,z,metrics=model.step(x)
                # Target labels are used only after adaptation/prediction, for evaluation.
                preds=logits.argmax(1).cpu(); y=y.cpu(); correct=int((preds==y).sum()); size=len(y)
                n+=size; ok+=correct; n_all+=size; ok_all+=correct; batch_no+=1
                pred_counts+=torch.bincount(preds,minlength=10)
                if diagnostic:
                    # Batch-local oracle means, in the identical feature/BN space as P.
                    # These are never written back or consulted by the optimizer.
                    with torch.no_grad():
                        sums=torch.zeros_like(model.prototypes); counts=torch.zeros(10,device=device); yy=y.to(device)
                        sums.index_add_(0,yy,z); counts.index_add_(0,yy,torch.ones_like(yy,dtype=torch.float32))
                        mask=counts>=2
                        if mask.any():
                            means=sums[mask]/counts[mask,None]
                            cos=F.cosine_similarity(model.prototypes[mask],means,dim=1)
                            diag_sum+=cos.sum().item(); diag_count+=int(mask.sum())
                batches.append(dict(batch=batch_no,cycle=cycle,corruption=corruption,severity=severity,images=size,correct=correct,accuracy=correct/size,cumulative_accuracy=ok_all/n_all,largest_prediction_fraction=float(torch.bincount(preds,minlength=10).max())/size,**metrics))
            row=dict(cycle=cycle,corruption=corruption,severity=severity,images=n,correct=ok,accuracy=ok/n,cumulative_accuracy=ok_all/n_all,largest_prediction_fraction=float(pred_counts.max())/n,oracle_batch_mean_cosine=(diag_sum/diag_count if diag_count else None))
            segments.append(row)
            print(f'cycle {cycle+1} severity {severity} {corruption:20s} {ok/n:.2%}',flush=True)
    expected=(min(len(ids),64)*2 if stage=='smoke' else len(ids)*15*(1 if stage=='test' else 5*cycles))
    if n_all!=expected: raise RuntimeError(f'Expected {expected} observations, got {n_all}')
    # Selection: severity-5 accuracy, not the easier severity levels.
    target=[r for r in segments if r['severity']==5]
    score=sum(r['correct'] for r in target)/sum(r['images'] for r in target)
    return dict(accuracy=ok_all/n_all,selection_score=score,images=n_all,batches=batch_no,last_segment_accuracy=segments[-1]['accuracy'],elapsed_seconds=time.monotonic()-start),batches,segments


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--root',type=Path,default=Path('results/ldc_v2'))
    parser.add_argument('--device',default='cuda:0'); parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--job',type=Path)
    args=parser.parse_args(); args.data_dir=args.data_dir.resolve(); args.root=args.root.resolve()
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    digest=sha(args.data_dir/'resnet18.pt')
    if digest!=EXPECTED_CHECKPOINT: raise ValueError(f'Checkpoint differs from V1: {digest}')
    protocol,splits=original_protocol()
    if args.action=='prepare':
        seed_all(44)
        print(prepare_prototypes(args.data_dir,args.root,args.device,args.workers,digest)); return
    if args.job is None: parser.error('--job required for run')
    job=json.loads(args.job.read_text()); settings=Settings(**job['settings'])
    stage=job['stage']; seed=job['seed']; cycles=job['cycles']; diagnostic=stage=='test'
    proto_path=args.root/'source_prototypes.pt'
    # Verify cache before use, including loader and normalization identity.
    prepare_prototypes(args.data_dir,args.root,args.device,args.workers,digest)
    ids=splits['test' if stage=='test' else 'validation']
    identity=dict(job=job,checkpoint_sha256=digest,prototype_sha256=sha(proto_path),protocol=json.loads(json.dumps(asdict(protocol))),ids=np.asarray(ids).tolist(),code_sha256={f:sha(Path(__file__).with_name(f)) for f in ('ldc_v2.py','config.py','data.py','model.py','ldc_v2_protocol_reference.json')},torch=str(torch.__version__),numpy=str(np.__version__))
    folder=args.root/'jobs'/job['id']; marker=folder/'run.json'
    if marker.exists():
        existing=json.loads(marker.read_text())
        if existing['identity']!=identity: raise ValueError(f'Existing job provenance mismatch: {marker}')
        if not (folder/'batches.csv').exists() or not (folder/'segments.csv').exists(): raise ValueError('Incomplete job files')
        print(f'Skip completed {job["id"]}'); return
    result,batches,segments=run_stream(args.data_dir,protocol,ids,settings,proto_path,seed,args.device,args.workers,stage,cycles,diagnostic)
    write_csv(folder/'batches.csv',batches); write_csv(folder/'segments.csv',segments)
    write_json(marker,dict(identity=identity,**result))
    print(f'Completed {job["id"]}: {result["accuracy"]:.2%}; selection {result["selection_score"]:.2%}',flush=True)

if __name__=='__main__': main()

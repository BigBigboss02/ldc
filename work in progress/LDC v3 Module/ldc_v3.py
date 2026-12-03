"""LDC V3: one continual TTA method with smoothed target BN and constrained diagonal transport.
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
    # Fixed before this run; not selected on test labels or a hyperparameter grid.
    encoder_lr: float = 5e-6
    temperature: float = 10.0  # inverse temperature / cosine logit scale
    diversity_weight: float = 0.5
    bn_momentum: float = 0.2  # weight of incoming target batch moments
    projector_ridge: float = 0.1
    max_scale_delta: float = 0.02
    max_shift_rms: float = 0.02
    max_relative_move: float = 0.01

    def __post_init__(self):
        if not (0 < self.bn_momentum <= 1 and self.encoder_lr > 0 and
                self.temperature > 0 and self.diversity_weight > 0 and
                self.projector_ridge > 0 and 0 < self.max_scale_delta < 1 and
                self.max_shift_rms > 0 and 0 < self.max_relative_move < 1):
            raise ValueError('Invalid V3 settings')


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
    """Fit an identity-centered diagonal affine map on paired, unlabeled features.

    Each coordinate fits new-old = a*(old-mean(old)) + b using ridge on a.
    This has 2*d coefficients instead of d*d+d. The centered intercept is
    shrunk, and slope/shift and actual prototype movement are bounded.
    This is a learned least-squares map, not an optimizer-trained dense map.
    """
    def __init__(self, dim, settings, device):
        super().__init__()
        self.s = settings
        self.dim = dim

    @torch.no_grad()
    def transport(self, old, new, prototypes):
        old, new, prototypes = old.detach(), new.detach(), prototypes.detach()
        if old.ndim != 2 or old.shape != new.shape or old.shape[1] != self.dim:
            raise ValueError('Expected paired B x d feature matrices')
        if not all(torch.isfinite(t).all() for t in (old,new,prototypes)):
            raise FloatingPointError('Nonfinite transport inputs')
        s = self.s
        center = old.mean(0)
        centered = old - center
        delta = new - old
        # Scale the ridge term by feature energy, with a shared positive floor.
        # This suppresses unstable slope estimates for near-constant channels.
        energy = old.square().mean(0)
        floor = energy.mean().clamp_min(1e-8) * 0.01
        denom = centered.square().mean(0) + s.projector_ridge * (energy + floor)
        a = (centered * delta).mean(0) / denom
        a = a.clamp(-s.max_scale_delta, s.max_scale_delta)
        rms = (energy + floor).sqrt()
        b = (delta.mean(0) / (1.0 + s.projector_ridge)).clamp(-s.max_shift_rms*rms, s.max_shift_rms*rms)
        fitted = old + (old-center)*a + b
        before = F.mse_loss(old,new)
        after = F.mse_loss(fitted,new)
        accepted = bool(after <= before)
        if not accepted:
            a.zero_(); b.zero_(); after = before
        update = (prototypes-center)*a + b
        # Keep the actual movement of each prototype within a trust region.
        limit = s.max_relative_move * prototypes.norm(dim=1,keepdim=True).clamp_min(1e-8)
        factor = (limit / update.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
        moved = prototypes + update*factor
        rel = (moved-prototypes).norm(dim=1) / prototypes.norm(dim=1).clamp_min(1e-8)
        if not torch.isfinite(moved).all(): raise FloatingPointError('Nonfinite transported prototypes')
        return moved, dict(projector_mse_before=before.item(), projector_mse_after=after.item(),
            projector_fit_accepted=int(accepted), projector_max_scale_delta=a.abs().max().item(),
            prototype_mean_relative_move=rel.mean().item(), prototype_max_relative_move=rel.max().item(),
            prototype_clipped_fraction=(factor<1).float().mean().item())


class LDC(nn.Module):
    """Smooth current target moments, transport prototypes, predict, then update affine parameters.

    The previous snapshot includes the exact BN moments and parameters used for
    the previous prediction. Both feature spaces are evaluated on the same
    current unlabeled images. Encoder updates are accounted for on the next step.
    """
    def __init__(self, net, prototypes, settings):
        super().__init__()
        self.s = settings
        self.net = net.eval().requires_grad_(False)
        self.previous = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.register_buffer('prototypes', prototypes.detach().clone())
        self.current_bn = {name: m for name,m in self.net.named_modules() if isinstance(m, nn.BatchNorm2d)}
        self.old_bn = {name: m for name,m in self.previous.named_modules() if isinstance(m, nn.BatchNorm2d)}
        if not self.current_bn or any(m.running_mean is None or m.running_var is None for m in self.current_bn.values()):
            raise ValueError('Expected BatchNorm2d layers with source running moments')
        self.handles = []
        self._update_moments = False
        params = []
        for name,m in self.current_bn.items():
            m.eval()
            if m.affine:
                m.weight.requires_grad_(True); m.bias.requires_grad_(True)
                params.extend([m.weight,m.bias])
            def smooth(module, inputs):
                if not self._update_moments:
                    return
                with torch.no_grad():
                    a = inputs[0].detach()
                    var, mean = torch.var_mean(a, dim=(0,2,3), unbiased=False)
                    w = self.s.bn_momentum
                    # Variance of a two-component mixture includes mean shift.
                    diff = mean - module.running_mean
                    new_var = (1-w)*module.running_var + w*var + w*(1-w)*diff.square()
                    module.running_mean.add_(w*diff)
                    module.running_var.copy_(new_var.clamp_min(0.))
            self.handles.append(m.register_forward_pre_hook(smooth))
        if not params: raise ValueError('No BN affine parameters available')
        self.opt = torch.optim.Adam(params, lr=settings.encoder_lr)
        self.projector = DriftCompensator(prototypes.shape[1], settings, prototypes.device)

    @torch.no_grad()
    def save_space(self):
        # Snapshot BEFORE gradient update, including exact smoothed BN buffers.
        self.previous.load_state_dict(self.net.state_dict())

    def step(self, images):
        with torch.no_grad(): old = self.previous(images)
        with torch.enable_grad():
            self._update_moments = True
            try:
                features = self.net(images)
            finally:
                self._update_moments = False
            moved, metrics = self.projector.transport(old, features, self.prototypes)
            self.prototypes.copy_(moved)
            logits = self.s.temperature * (F.normalize(features, dim=1) @ F.normalize(self.prototypes, dim=1).T)
            prob = logits.softmax(1)
            individual = entropy(prob).mean()
            marginal = entropy(prob.mean(0))
            loss = individual - self.s.diversity_weight * marginal
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite adaptation loss')
            self.save_space()
            self.opt.zero_grad(set_to_none=True)
            loss.backward(); self.opt.step()
        with torch.no_grad():
            p = F.normalize(self.prototypes,dim=1)
            mask = ~torch.eye(len(p),dtype=torch.bool,device=p.device)
            separation = (p@p.T)[mask].mean().item()
        return logits.detach(), features.detach(), dict(encoder_loss=loss.item(), individual_entropy=individual.item(),
            marginal_entropy=marginal.item(), prototype_mean_offdiag_cosine=separation, **metrics)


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
    ref=json.loads(Path(__file__).with_name('ldc_v3_protocol_reference.json').read_text())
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
                batch_oracle_cosine=None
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
                            batch_oracle_cosine=cos.mean().item()
                batches.append(dict(batch=batch_no,cycle=cycle,corruption=corruption,severity=severity,images=size,correct=correct,accuracy=correct/size,cumulative_accuracy=ok_all/n_all,largest_prediction_fraction=float(torch.bincount(preds,minlength=10).max())/size,oracle_batch_mean_cosine=batch_oracle_cosine,**metrics))
            row=dict(cycle=cycle,corruption=corruption,severity=severity,images=n,correct=ok,accuracy=ok/n,cumulative_accuracy=ok_all/n_all,largest_prediction_fraction=float(pred_counts.max())/n,oracle_batch_mean_cosine=(diag_sum/diag_count if diag_count else None))
            segments.append(row)
            print(f'cycle {cycle+1} severity {severity} {corruption:20s} {ok/n:.2%}',flush=True)
    expected=(min(len(ids),64)*2 if stage=='smoke' else len(ids)*15*(1 if stage=='test' else 5*cycles))
    if stage not in ('test','smoke','long'): raise ValueError('Unknown V3 stage')
    if n_all!=expected: raise RuntimeError(f'Expected {expected} observations, got {n_all}')
    # Selection: severity-5 accuracy, not the easier severity levels.
    target=[r for r in segments if r['severity']==5]
    score=sum(r['correct'] for r in target)/sum(r['images'] for r in target)
    return dict(accuracy=ok_all/n_all,selection_score=score,images=n_all,batches=batch_no,last_segment_accuracy=segments[-1]['accuracy'],elapsed_seconds=time.monotonic()-start),batches,segments


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--root',type=Path,default=Path('results/ldc_v3'))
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
    stage=job['stage']; seed=job['seed']; cycles=job['cycles']; diagnostic=stage in ('test','long')
    proto_path=args.root/'source_prototypes.pt'
    # Verify cache before use, including loader and normalization identity.
    prepare_prototypes(args.data_dir,args.root,args.device,args.workers,digest)
    ids=splits['test' if stage=='test' else 'validation']
    identity=dict(job=job,checkpoint_sha256=digest,prototype_sha256=sha(proto_path),protocol=json.loads(json.dumps(asdict(protocol))),ids=np.asarray(ids).tolist(),code_sha256={f:sha(Path(__file__).with_name(f)) for f in ('ldc_v3.py','config.py','data.py','model.py','ldc_v3_protocol_reference.json')},torch=str(torch.__version__),numpy=str(np.__version__),cuda=str(torch.version.cuda))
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

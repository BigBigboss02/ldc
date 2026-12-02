"""Run published TTA benchmark implementations on the existing LDC test stream."""
import argparse
from dataclasses import asdict
from pathlib import Path
import csv
import functools
import inspect
import json
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torchvision import transforms
import torchvision

# These files come from your existing LDC project. Do not replace them.
from config import Protocol, get_protocol
from data import MEAN, STD, split_image_ids, stream_segments
from model import load_source_model, checkpoint_hash

METHODS = ('source', 'bn_adapt', 'tent', 'eata', 'sar', 'roid', 'cotta')
YAML_NAMES = {m: m for m in METHODS}
YAML_NAMES['bn_adapt'] = 'norm_test'


class PixelInputModel(nn.Module):
    """Augment in pixel space, normalize immediately before the same ResNet."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.normalize = transforms.Normalize(MEAN, STD)
        self.model_preprocess = transforms.Compose([transforms.ToTensor()])

    def forward(self, pixels):
        return self.net(self.normalize(pixels))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_upstream(repo):
    path = repo / 'classification'
    if not (path / 'conf.py').is_file():
        raise FileNotFoundError(f'Clone the upstream benchmark into {repo}')
    # Append, not prepend: our project's config.py/data.py/model.py stay authoritative.
    sys.path.insert(1, str(path))
    from conf import cfg
    from methods.tent import Tent
    from methods.eata import EATA
    from methods.sar import SAR
    from methods.roid import ROID
    from methods.cotta import CoTTA
    # Upstream EATA omits the newer required use_clip argument. Supply only that
    # argument; the upstream source sampling and Fisher calculation are unchanged.
    import methods.eata as eata_module
    sig = inspect.signature(eata_module.get_source_loader)
    if 'use_clip' in sig.parameters:
        eata_module.get_source_loader = functools.partial(
            eata_module.get_source_loader, use_clip=False)
    classes = dict(tent=Tent, eata=EATA, sar=SAR, roid=ROID, cotta=CoTTA)
    return cfg, classes


def configure(method, args, protocol, seed, upstream, classes):
    # Reload the clean checkpoint independently for every run.
    net = load_source_model(args.data_dir / 'resnet18.pt', args.device)
    model = PixelInputModel(net).to(args.device)
    cfg = upstream.clone()
    cfg.defrost()
    path = args.repo / 'classification' / 'cfgs' / 'cifar10_c' / (YAML_NAMES[method] + '.yaml')
    cfg.merge_from_file(str(path))
    upstream_batch = cfg.TEST.BATCH_SIZE
    cfg.MODEL.ARCH = 'resnet18'
    cfg.MODEL.CKPT_PATH = str(args.data_dir / 'resnet18.pt')
    cfg.MODEL.USE_CLIP = False
    cfg.MODEL.EPISODIC = False
    cfg.MODEL.RESET_AFTER_NUM_UPDATES = 0
    cfg.SETTING = 'continual'
    cfg.DATA_DIR = str(args.data_dir)
    cfg.RNG_SEED = seed
    cfg.DETERMINISM = True
    cfg.MIXED_PRECISION = False
    cfg.CUDNN.BENCHMARK = False
    cfg.TEST.BATCH_SIZE = protocol.batch_size
    cfg.TEST.NUM_WORKERS = args.workers
    cfg.SOURCE.NUM_WORKERS = args.workers
    cfg.CORRUPTION.TYPE = list(protocol.corruptions)
    cfg.CORRUPTION.SEVERITY = list(protocol.severities)
    # Exactly one update; upstream outputs correspond to pre-gradient predictions.
    if cfg.OPTIM.STEPS != 1:
        raise ValueError('Expected the published one-step configuration.')
    cfg.freeze()
    if method in ('source', 'bn_adapt'):
        model.eval().requires_grad_(False)
        if method == 'bn_adapt':
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    # BN-1: predictions use current batch moments; no learned update.
                    module.train()
        adapter = model
        optimizer_name = None
    else:
        adapter = classes[method](cfg, model, num_classes=10)
        optimizer_name = type(adapter.optimizer).__name__
    return adapter, cfg, upstream_batch, optimizer_name


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def run_one(method, seed, args, protocol, splits, digest, revision, upstream, classes):
    directory = args.output / method / f'seed_{seed}'
    identity = dict(method=method, seed=seed, protocol=json.loads(json.dumps(asdict(protocol))),
                    checkpoint_sha256=digest, test_ids=splits['test'].tolist(),
                    upstream_commit=revision, torch=str(torch.__version__),
                    torchvision=str(torchvision.__version__), numpy=str(np.__version__),
                    runner_sha256=checkpoint_hash(Path(__file__)))
    done = directory / 'run.json'
    if done.exists():
        existing = json.loads(done.read_text())
        if any(existing.get(k) != v for k, v in identity.items()):
            raise ValueError(f'Existing result has a different protocol/code: {done}')
        print(f'Skipping completed {method} / {seed}', flush=True)
        return
    seed_all(seed)
    start = time.perf_counter()
    adapter, cfg, upstream_batch, optim_name = configure(method, args, protocol, seed, upstream, classes)
    synchronize(args.device)
    setup_seconds = time.perf_counter() - start
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'effective_config.yaml').write_text(cfg.dump(), encoding='utf-8')
    n_total = correct_total = batch_no = 0
    batches, segments = [], []
    stream_start = time.perf_counter()
    for corruption, severity, loader in stream_segments(
            args.data_dir / 'CIFAR-10-C', protocol, splits['test'], seed, args.workers):
        # Existing loader constructs the exact same ID permutation as LDC.
        # Move normalization inside the model for CoTTA/ROID pixel augmentations.
        loader.dataset.transform = transforms.ToTensor()
        n_segment = correct_segment = 0
        counts = torch.zeros(10, dtype=torch.long)
        for pixels, labels in loader:
            pixels = pixels.to(args.device, non_blocking=True)
            # Official adapters return predictions computed before the optimizer
            # step (CoTTA teacher; ROID prior-corrected logits). Never pass labels.
            with torch.no_grad():
                logits = adapter(pixels)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f'Non-finite logits: {method}, {corruption}, batch {batch_no+1}')
                preds = logits.argmax(1).cpu()
            labels = labels.cpu()
            correct = int((preds == labels).sum().item())
            n = len(labels)
            counts += torch.bincount(preds, minlength=10)
            n_total += n
            correct_total += correct
            n_segment += n
            correct_segment += correct
            batch_no += 1
            batches.append(dict(batch=batch_no, corruption=corruption, severity=severity,
                                images=n, correct=correct, accuracy=correct/n,
                                cumulative_accuracy=correct_total/n_total,
                                predicted_classes=int(preds.unique().numel())))
        segments.append(dict(corruption=corruption, severity=severity, images=n_segment,
                             correct=correct_segment, accuracy=correct_segment/n_segment,
                             cumulative_accuracy=correct_total/n_total,
                             predicted_classes=int((counts>0).sum()),
                             largest_prediction_fraction=float(counts.max())/n_segment))
        print(f'  {method:8s} seed={seed} {corruption:20s} severity={severity} '
              f'accuracy={correct_segment/n_segment:.2%}', flush=True)
    synchronize(args.device)
    elapsed = time.perf_counter() - stream_start
    expected = min(len(splits['test']), protocol.image_cap or len(splits['test'])) * len(protocol.corruptions) * len(protocol.severities)
    if n_total != expected:
        raise RuntimeError(f'Expected {expected} observations, got {n_total}')
    write_csv(directory / 'batches.csv', batches)
    write_csv(directory / 'segments.csv', segments)
    result = dict(**identity, images=n_total, correct=correct_total,
                  accuracy=correct_total/n_total, last_segment_accuracy=segments[-1]['accuracy'],
                  upstream_batch_size=upstream_batch, optimizer=optim_name,
                  device=str(args.device), gpu=(torch.cuda.get_device_name(args.device) if str(args.device).startswith('cuda') else None),
                  setup_seconds=setup_seconds, test_seconds=elapsed,
                  evaluation='native predictions before gradient update; current-batch BN/teacher/priors allowed')
    # Completion marker written last, so interrupted jobs rerun from source.
    write_json(done, result)
    print(f'  OVERALL: {result["accuracy"]:.2%}; {elapsed/60:.1f} min', flush=True)
    del adapter
    if str(args.device).startswith('cuda'):
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--repo', type=Path, default=Path('external/test-time-adaptation'))
    parser.add_argument('--output', type=Path, default=Path('results/baselines'))
    parser.add_argument('--selected', type=Path, help='LDC selected_hyperparameters.json (protocol only)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    args.repo = args.repo.resolve()
    if args.device not in ('cuda', 'cuda:0', 'cpu'):
        parser.error('Use CUDA_VISIBLE_DEVICES=N and --device cuda:0 for other GPUs.')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this environment.')
    if args.smoke and args.selected:
        parser.error('Do not combine --smoke and --selected.')
    digest = checkpoint_hash(args.data_dir / 'resnet18.pt')
    if args.selected:
        selected = json.loads(args.selected.read_text())
        protocol = Protocol(**selected['protocol'])
        if selected['checkpoint_sha256'] != digest:
            raise ValueError('LDC and baseline checkpoints differ.')
    else:
        protocol = get_protocol('smoke' if args.smoke else 'full')
    splits = split_image_ids(protocol)
    if args.selected and not np.array_equal(splits['validation'], selected['validation_ids']):
        raise ValueError('Validation IDs differ from LDC selection.')
    if protocol.profile == 'smoke':
        print('WARNING: smoke results are not publishable.', flush=True)
        if args.output == Path('results/baselines'):
            args.output = Path('results/baselines_smoke')
    if protocol.batch_size < 2:
        raise ValueError('This runner requires batch size >= 2.')
    seeds = args.seeds or list(protocol.test_stream_seeds)
    if not set(seeds).issubset(protocol.test_stream_seeds):
        raise ValueError('Seeds must be part of the LDC protocol.')
    revision = subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'], text=True).strip()
    if subprocess.check_output(['git','-C',str(args.repo),'status','--porcelain','--untracked-files=no'], text=True).strip():
        raise ValueError('Upstream has modified tracked files; use a clean checkout.')
    upstream, classes = load_upstream(args.repo)
    for method in args.methods:
        for seed in seeds:
            print(f'\nRunning {method}, seed {seed}', flush=True)
            run_one(method, seed, args, protocol, splits, digest, revision, upstream, classes)
    print('Run python summarize_baselines.py --output', args.output, flush=True)


if __name__ == '__main__':
    main()

# Prototype-based Test-Time Adaptation with Learnable Drift Compensation

CIFAR-10 / CIFAR-10-C / pretrained CIFAR-specific ResNet-18. No PACS, no ImageNet training, no source optimization.

## 1. Setup and commands

Use Python 3.10+ (3.11 recommended). Run commands from this project directory. Install a matching torch/torchvision build for your CUDA version if using a GPU; see https://pytorch.org/get-started/locally/.

```bash
python -m pip install -r requirements.txt
python sanity_checks.py
python prepare_data.py
python validate.py
python test.py
```

`prepare_data.py` downloads the clean training data through torchvision, the official CIFAR-10-C archive (~2.9 GB), and the original checkpoint publisher's weight archive (~933 MB, containing multiple models). Only the ResNet-18 checkpoint and standard corruption arrays are extracted. Allow several GB of disk space (roughly 8 GB including archives). Setup computes all ten initial prototypes once. No source training is performed. The scripts use CUDA automatically if available; override with `--device cpu` or `--device cuda:0`. DataLoader workers default to zero for portability; increase with `--workers 4` if useful.

If the original Box weight download fails, get `resnet18.pt` from the original repository's linked backup archive and run:

```bash
python prepare_data.py --checkpoint /path/to/resnet18.pt
```

You can also manually place the official files in `data/CIFAR-10-C/` and `data/resnet18.pt`. The script will reuse those files. Never use a checkpoint from a different ResNet architecture. If a cached download is corrupt, delete that archive and incomplete extracted files before retrying.

### Quick pipeline check (not publishable results)

```bash
python validate.py --profile smoke --output results/smoke_validation
python test.py --selected results/smoke_validation/selected_hyperparameters.json --output results/smoke_test
```

This runs two corruptions with 64 image IDs per split and one candidate per method. It still requires the real setup data. `sanity_checks.py` instead uses synthetic images/weights and needs no downloads.

To initially focus on the three core NCM methods, plus the frozen baseline:

```bash
python validate.py --methods source_ncm fixed iterative anchored --output results/core_validation
python test.py --selected results/core_validation/selected_hyperparameters.json --output results/core_test
```

For full results, use the default commands, not the smoke profile. The full grid is deliberately small but still takes substantial computation. Use a GPU. Pick a new output directory to rerun validation or final testing; scripts refuse to overwrite selected settings or an existing test manifest.

## 2. Files

| File | Purpose |
|---|---|
| `config.py` | All protocol settings and explicit hyperparameter candidates |
| `prepare_data.py` | Download and compute the initial prototypes |
| `data.py` | Source data, validation/test splits and continual stream |
| `model.py` | Checkpoint-compatible architecture, feature extraction and prototype means |
| `adaptation.py` | Entropy loss, projector fitting, and the actual TTA update |
| `runner.py` | Shared predict-before-update evaluation loop and metrics |
| `validate.py` | Select each method's hyperparameters using validation IDs only |
| `test.py` | Run final evaluation with the saved hyperparameters; no searching |
| `sanity_checks.py` | Offline unit and synthetic pipeline checks |

Start reading `adaptation.py` and `runner.py` to understand the research algorithm. No framework abstractions, training engine, or external TTA library are required.

## 3. Experimental protocol

- Source: all 50,000 labelled clean CIFAR-10 training images. Model weights already pretrained; class prototypes are 10 x 512 arithmetic means. Use raw features (no L2 normalization) and squared Euclidean distance, as in the proposal.
- Target: official CIFAR-10-C, 15 standard corruption types, severity 5 by default. The underlying 10,000 test image IDs are randomly split once using seed 44: 500 validation IDs and 9,500 test IDs. Every corruption/severity obeys the same split. No label-based stratification. The default validation stream has 7,500 corrupted observations, final test stream 142,500 per method per seed. These observations are repeated versions of the underlying images, not independent images.
- Stream: canonical corruption order; independent within-segment shuffle. There is no reset between corruptions. Validation uses seed 44; final uses seeds 101, 102, 103. These are repeated image-order runs on the same test IDs, not independent datasets or independent source checkpoints.
- Evaluate each batch using the state from the previous adaptation step, THEN update with images alone. This is the proposal's predict-before-update protocol; some published TTA papers use predict-after-update, so published numbers may not be directly comparable.
- Each candidate and each final run starts from the original checkpoint and source prototypes. Validation labels only score candidates; test labels only score final predictions and optional disjoint oracle diagnostics. The adaptation class accepts no labels. The final script checks checkpoint SHA-256 and validation ID split against the saved selection.
- Hyperparameter search: independently select highest overall prequential validation accuracy for each method, ties keep the first candidate. This is a small one-factor-at-a-time search around a default, not exhaustive optimization. Edit `candidate_configurations` before validation. All settings are saved and reloaded for test. Do not tune after seeing test results.
- BN affine weights/biases are the only default trainable encoder parameters. BN running statistics remain frozen in eval mode for every method, to isolate encoder-parameter drift. `all` is supported but not part of the default search. This differs from conventional Tent's target batch-statistics implementation.

## 4. Methods

| Method identifier | Classifier | Encoder adaptation | Prototype update |
|---|---|---|---|
| source_fc | Original pretrained FC | None | Not used |
| source_ncm | Nearest class mean | None | Frozen P0 |
| linear_entropy | Original FC (frozen) | Entropy | Not used |
| fixed | NCM | Entropy | Frozen P0 |
| iterative | NCM | Entropy | p_t(P_(t-1)), new identity-initialized projector per batch |
| anchored | NCM | Entropy | p_t(P0), warm-started projector mapping frozen source encoder to current encoder |
| anchored_diversity | NCM | Entropy minus beta times marginal entropy | Same anchored map |
| anchored_blend | NCM | Entropy | Anchored projection plus a fixed convex blend with confident pseudo-labelled target means |

The last two variants are independent extensions; they do not combine diversity and blending. The blend is local to each batch, not a full Bayesian estimator or accumulated target mean. Its class-specific correction is reapplied after the anchored projection on each batch.

For the LDC methods, first minimize sample entropy with prototypes frozen. Then fit the projector with detached before/after features of the same unlabelled images, minimizing mean squared Euclidean error (sum over feature coordinates, mean over samples). The default linear map starts at identity and zero bias. The optional residual MLP also initially implements identity. Iterative LDC uses a fresh map and optimizer each batch; anchored LDC keeps a frozen source encoder and warm-starts both projector and optimizer. Both are experimental design choices, not an assumption that LDC necessarily improves accuracy.

This package implements the proposed method and internal controls, not full published Tent, CoTTA, EATA, SAR, ROID, DPCore, T3A or TSD. `linear_entropy` is a simple internal control, not a claim to reproduce Tent. Add and evaluate external baselines under the same protocol before making state-of-the-art comparisons. Independently tuned methods answer performance comparisons; to isolate the causal effect of LDC, also run matched encoder learning rates/temperatures/steps for fixed vs iterative vs anchored (edit the candidate lists to return a single identical common setting, keeping method-specific projector parameters fixed).

## 5. Outputs

- `results/validation/search_results.csv`: every candidate and validation accuracy.
- `results/validation/selected_hyperparameters.json`: exact protocol, selected settings, checkpoint hash and validation image IDs.
- `results/test/summary.csv`: mean and sample standard deviation of accuracy over stream seeds; accuracy values are fractions (0.75 means 75%).
- `results/test/runs.csv`: one row per method and seed.
- `results/test/<method>/seed_<seed>/batches.csv`: pre-update accuracy, cumulative accuracy, predicted class count, and adaptation losses.
- `results/test/<method>/seed_<seed>/segments.csv`: per-corruption accuracy, prediction concentration, optional oracle distance.
- `results/test/run_manifest.json`: exact selected settings and final test/diagnostic IDs.

### Optional oracle diagnostics

Before validation, change `oracle_count` to 500 in `config.py`. This reserves 500 additional original IDs disjoint from both validation and final test; the test pool becomes 9,000 IDs. At the end of every corruption segment, calculate actual target class means with the current encoder on the diagnostic IDs and report average L2 distance from the learned prototypes. Oracle labels and means never enter the method, and are not evaluated during candidate selection. This distance is a proxy for target alignment and does not isolate pure encoder drift from source/target distribution differences. The default is disabled to preserve the requested 5%/95% split.

## 6. Sources and limitations

- Checkpoint: https://github.com/huyvnphan/PyTorch_CIFAR10 (reported clean accuracy 93.07%; not reproduced here). Architecture: https://github.com/huyvnphan/PyTorch_CIFAR10/blob/master/cifar10_models/resnet.py. Original normalization: https://github.com/huyvnphan/PyTorch_CIFAR10/blob/master/data.py. The model retains max-pooling, has a 3x3 stride-1 first convolution, 512 features, and a ten-class FC head. The implementation uses torchvision and recreates these changes rather than requiring the legacy training repository.
- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
- CIFAR-10-C: https://zenodo.org/records/2535967 ; paper https://arxiv.org/abs/1903.12261
- LDC: https://arxiv.org/abs/2407.08536
- Method derives from the supplied group proposal and Adam's feedback.

**Checkpoint-selection caveat:** The checkpoint repository's `data.py` uses the original clean CIFAR-10 test set for validation and testing, and its `train.py` selects checkpoints using validation accuracy. CIFAR-10-C is derived from those same test images. Thus the target split is cleanly disjoint for *our TTA hyperparameter selection*, but the off-the-shelf source checkpoint is not guaranteed to be independent of the underlying test IDs for source-model selection. This is a limitation of the requested pretrained checkpoint. For strict source-model-selection independence, use a verified checkpoint selected only on a held-out portion of the training set, or train one on that protocol.

The code was checked locally with synthetic data and weights; no real dataset or checkpoint was downloaded or evaluated in the generation environment. No measured research results are included. Real download availability and checkpoint compatibility still need confirmation on your machine. PyTorch/GPU kernels may introduce small nondeterminism despite seeded streams.

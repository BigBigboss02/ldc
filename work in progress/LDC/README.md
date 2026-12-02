# Learnable Drift Compensation for Test-Time Adaptation

This repository implements the standalone method and reusable prediction module in *Prototype-Based Test-Time Adaptation with Learnable Drift Compensation* by Manuel Lebron, Zhuangfei Gao, and Melika Jebeli. The standalone LDC V3 benchmark uses a pretrained CIFAR-10 ResNet-18 on a continual CIFAR-10-C stream. The archived experiment reported **78.27% mean accuracy** across three runs (sample standard deviation **0.056 percentage points**). The report treats these results as exploratory because earlier test results informed method development.

## Setup

Use 64-bit Python 3.10–3.12. From the repository root, create a virtual environment with `python -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For GPU runs, install a CUDA build of the matching PyTorch and torchvision pair for your system. The portable environment was tested on Windows with Python 3.12, PyTorch 2.6.0, torchvision 0.21.0, and NumPy 1.26.4. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

The archived benchmark used PyTorch 2.2.1, torchvision 0.17.1, NumPy 1.26.4, and CUDA 12.1. To match that software stack, use a separate environment and the following commands. Use the verified benchmark checkpoint and build the prototype cache in that environment.

```bash
python -m pip install numpy==1.26.4
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
```

Results can vary with the PyTorch build, CUDA kernels, and hardware, including during prototype accumulation.

## Checkpoint and data

1. Get the CIFAR-10 ResNet-18 checkpoint from the checkpoint authors. Their pretrained models section links to the primary archive and its Google Drive backup. Use either the publisher's `state_dicts.zip` or an existing copy of the exact `resnet18.pt` from the benchmark. [PyTorch CIFAR-10 pretrained models](https://github.com/huyvnphan/PyTorch_CIFAR10#how-to-use-pretrained-models).
2. Run one of the following commands. It verifies the checkpoint and retrieves the official CIFAR-10-C arrays when they are missing. The CIFAR-10-C archive is about 2.9 GB, and automatic extraction temporarily needs approximately 5.5 GB for the archive and arrays together. [CIFAR-10-C download](https://zenodo.org/records/2535967).

```bash
python prepare_data.py --data-dir data --weights-archive /path/to/state_dicts.zip
# If you already have the extracted checkpoint:
python prepare_data.py --data-dir data --checkpoint /path/to/resnet18.pt
```

For manual setup, place the verified checkpoint at `data/resnet18.pt` and put `labels.npy` and the 15 corruption arrays under `data/CIFAR-10-C/`. The required checkpoint SHA-256 is `72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0`. This checkpoint uses a 3×3, stride-1 CIFAR stem and retains the ResNet max-pooling layer. The loader removes the linear head to expose 512-dimensional features.

The runner downloads clean CIFAR-10 training data through torchvision when needed. For offline use, put the official extracted `cifar-10-batches-py/` folder under `data/`. Images use channel means `(0.4914, 0.4822, 0.4465)` and standard deviations `(0.2471, 0.2435, 0.2616)`. Initialization takes the raw per-class mean of all 50,000 clean training features in batches of 256.

## Reproduce the standalone experiment

```bash
python run_ldc_v3.py --data-dir data --device cuda:0 --workers 2 --smoke
python run_ldc_v3.py --data-dir data --device cuda:0 --workers 2
```

The smoke run uses two 64-image segments from the validation split and offers a quick check with the real inputs. Use `--device cpu --workers 0` for a CPU smoke run. The first run computes and caches the clean source prototypes. Use `--prepare-only` to do that before opening a target stream. The full command runs all three seeds and writes `outputs/test.json` with per-seed and per-corruption counts, aggregate accuracy, sample standard deviation, final-segment accuracy and run provenance. Set `--output-dir` to select a different location, particularly when switching between CPU and CUDA or changing the software environment.

The fixed split reserves 500 original test-image IDs with split seed 44. All corrupted copies of an ID stay in the same partition. Each of seeds 101, 102 and 103 uses the remaining 9,500 IDs per corruption, with a seeded permutation for each segment. Severity is 5, batch size is 64, and each run contains 142,500 observations in 2,235 batches, including the last 28 images of each segment. The corruption order is Gaussian noise, shot noise, impulse noise, defocus blur, glass blur, motion blur, zoom blur, snow, frost, fog, brightness, contrast, elastic transform, pixelate and JPEG compression. The adapter starts fresh for each seed and carries state across all 15 corruptions. `ldc_v3_protocol_reference.json` records the archived split and protocol. The optional `--validate` and `--validation-only` modes evaluate the same fixed settings on the held-out IDs.

## Algorithm and fixed settings

For each unlabeled batch, the previous prediction snapshot and current encoder process the same images. The current encoder incorporates smoothed BN moments using the mixture variance with the mean-shift term (report Eqs. 3–4). A centered diagonal residual map is fitted to the paired features by coordinate-wise ridge regression, with a shrunk intercept. The fit falls back to identity if its paired-feature MSE increases. The fitted map transports each previous prototype subject to a per-step displacement bound. The implementation floors the norms at `1e-12` for the displacement denominator and `1e-8` for the prototype norm, implementing the numerical safeguard in Eq. 10 via clamping.

The model scores cosine logits with the transported prototypes and saves the prediction encoder state. A single Adam step then updates the current BN affine parameters using mean per-image entropy minus the weighted entropy of the mean posterior. The updated affine parameters affect the following batch. Target labels enter the evaluation after predictions are computed.

| Setting | Value |
| --- | --- |
| Adam learning rate, BN affine parameters only | `5e-6` |
| Gradient updates per batch | `1` |
| Cosine softmax temperature | `0.1` (code logit multiplier `10`) |
| Diversity weight | `0.5` |
| Incoming BN moment weight | `0.2` |
| Projector ridge coefficient | `0.1` |
| Maximum absolute residual slope | `0.02` |
| Maximum absolute shift | `0.02` × previous coordinate RMS with an energy floor |
| Maximum relative prototype displacement per step | `0.01` |

## Reuse the transport or prediction module

`ldc_v3.DriftCompensator(dim, settings, device)` exposes the projector used by both implementations. Call `transport(old_features, new_features, prototypes)` with paired `B × d` features and `C × d` prototypes to obtain new prototypes and fit diagnostics. The caller owns the encoder and maintains the previous prototypes.

`ldc_v3_module.V3Sidecar` maintains its own pre-classifier encoder, smoothed BN moments, snapshot, and prototypes. Initialize it with the source feature encoder and source prototypes. Call its `step` with normalized images and matching pre-update host encoder parameters. The returned prototype logits can be fused with the corresponding native logits using `fuse(native_logits, prototype_logits)`, which averages softmax probabilities with weight 0.5. The host owns the gradient update and continues to use its own objective. See report §3.6.

## Citation

If you use this implementation, cite the report using [CITATION.cff](CITATION.cff). Also cite the repository URL and exact commit or release tag you used. Cite Hendrycks and Dietterich (ICLR 2019) for CIFAR-10-C and Gómez-Villa et al. (ECCV 2024) for learnable drift compensation in continual learning. [CIFAR-10-C benchmark paper](https://arxiv.org/abs/1903.12261) · [Continual learning LDC paper](https://arxiv.org/abs/2407.08536).

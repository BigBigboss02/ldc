# External TTA baselines for the LDC project

Copy the two Python files in this archive into the root of your existing LDC CIFAR-10 project (next to `config.py`, `data.py`, `model.py`, and `test.py`). The scripts import those original files directly. They do not replace them. No prototype cache is needed for these external methods. Use the identical `resnet18.pt` and `CIFAR-10-C` arrays as LDC.

## 1. Set up the benchmark dependency

From the LDC project root on your Ubuntu VM:

```bash
mkdir -p external
git clone https://github.com/mariodoebler/test-time-adaptation.git external/test-time-adaptation
git -C external/test-time-adaptation rev-parse HEAD
```

The upstream repository supplies its own conda environment. In a separate environment (to avoid disrupting LDC):

```bash
conda env create -f external/test-time-adaptation/environment.yml
conda activate tta
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

The original upstream environment targets PyTorch 2.2.1/CUDA 12.1; it may need dependency resolution or a newer compatible environment if its historical packages are unavailable. For reproducibility, save the commit printed above and use exactly that commit on every VM (`git -C external/test-time-adaptation checkout <commit>`). Do not update the repository mid-experiment. The runner records the commit, and rejects a checkout with modified tracked files. These scripts were written against the upstream `main` implementation inspected on 2026-11-30, not a locally executed checkout. You must run the smoke check before the full runs.

If the data files are missing, copy `data/resnet18.pt` and `data/CIFAR-10-C/` from the existing prepared project. EATA also uses 2,000 randomly selected clean CIFAR-10 **training** images per run to compute its Fisher penalty; its source loader downloads these if missing. No target labels are supplied to any adaptation method.

## 2. Smoke check (not research results)

```bash
python run_baselines.py --smoke --workers 2
python summarize_baselines.py --output results/baselines_smoke
```

The original LDC smoke profile runs two corruptions and 64 images per segment. Run every method to verify imports, checkpoint compatibility, data loading, augmentation and adaptation before launching the full jobs. This does not check long-stream numerical behavior. In particular, SAR and ROID should also be monitored for non-finite values; the runner aborts on non-finite returned logits rather than silently reporting them as predictions.

## 3. Full run, no hyperparameter search

```bash
python run_baselines.py --workers 4
python summarize_baselines.py
```

Defaults: all seven methods, seeds 101/102/103, batch size 64, severity 5, 15 canonical corruptions, 500 held-out validation IDs (seed 44), 9,500 test IDs, 142,500 observations per run. Each method/seed starts from the same checkpoint. There is no boundary reset; SAR's own recovery/reset rule is preserved. CoTTA retains stochastic restoration. All method-specific adaptation parameters are loaded directly from the benchmark's `classification/cfgs/cifar10_c/` YAML files and default configuration.

If you already have an LDC `selected_hyperparameters.json`, you can use it to ensure the exact protocol (including any optional oracle split or changed settings) and hash match. This reads protocol information only, not the LDC hyperparameters:

```bash
python run_baselines.py --selected results/validation/selected_hyperparameters.json --workers 4
python summarize_baselines.py
```

You do not have to wait for LDC tuning if you have already frozen the full protocol in `config.py`. Don't change the protocol after baseline testing begins; if you do, run into a different output directory.

### Running subsets on independent GPUs

```bash
CUDA_VISIBLE_DEVICES=0 python run_baselines.py --methods source bn_adapt tent eata sar roid --workers 4
CUDA_VISIBLE_DEVICES=0 python run_baselines.py --methods cotta --workers 4
# Or split by seed on a separate GPU:
CUDA_VISIBLE_DEVICES=1 python run_baselines.py --methods cotta --seeds 102 103 --workers 2
```

Do not run duplicate jobs concurrently. Every job runs an entire continual stream in order. Separate method/seed directories may be copied into one result root and summarized together. Use the same upstream commit and software versions across machines. A completed `run.json` is a marker; rerunning the same command skips compatible completed jobs. If interrupted mid-run, that individual method/seed is restarted from the source checkpoint. This is not midstream checkpoint/resume.

## 4. Configuration and scientific choices

- Source = pretrained FC logits using source BN statistics, no gradient updates. BN Adapt = BN-1/test-batch statistics, no learned parameter updates.
- TENT, EATA, SAR, ROID and CoTTA use the upstream baseline implementations, not new approximations. These are common benchmark implementations, not a claim that every default equals the original paper's exact hyperparameters.
- The upstream CIFAR-10-C configuration files use Adam LR 0.001, one step, beta1 0.9, zero weight decay, and batch size 200. SAR's implementation actually overrides the optimizer to SAM with SGD (momentum 0.9, rho 0.05). Our shared batch size is 64 and backbone is your ResNet-18 instead of upstream `Standard`. LR is intentionally unchanged; no grid or test-based tuning. Consequently these results are not exact reproductions of the upstream benchmark, and the batch size difference could affect relative performance.
- EATA: entropy margin 0.4 ln(10), diversity threshold 0.4, Fisher weight 1.0, 2,000 source training samples. It uses pseudo-labels, not target labels. A small compatibility shim supplies the missing `use_clip=False` keyword in the upstream EATA source loader when needed.
- CoTTA: EMA 0.999, stochastic restore probability 0.01, anchor confidence threshold 0.92, 32 augmentations when applicable.
- SAR: entropy margin 0.4 ln(10), recovery threshold 0.2. Internal recovery remains enabled even though there is no externally imposed corruption-boundary reset.
- ROID: source momentum 0.99, probability momentum 0.9, temperature 1/3, weighting, consistency and prior correction enabled.
- Evaluation: native baseline predictions are calculated before the current optimizer step. They may nevertheless depend on current-batch statistics, teacher augmentations, or prior correction, unlike LDC's frozen-BN predictions. The upstream function performs the step internally before returning the already-computed logits. This is not a strict per-image causal protocol. If you later require strictly past-batch-only statistics, report a separate modified-baseline experiment; don't mislabel it as standard TENT etc.
- Augmentations for CoTTA and ROID require raw pixels in [0,1]. The existing data loader's ID order and batches are reused, and only the image transform is swapped to ToTensor; the same checkpoint normalization is applied inside a model wrapper before each network forward. The source classifier is kept, not replaced by NCM prototypes.
- Float32, no TF32, deterministic cuDNN requested. Exact bitwise equality across GPUs is not guaranteed. Seeds vary stream order and method randomness, not source checkpoint or test IDs. Timing is end-to-end for the stream; setup is measured separately. Compare accuracy across devices, but do not compare runtime across different devices as a method-efficiency metric.
- DPCore is not included: its transformer visual prompt implementation is not directly a ResNet-18 baseline. Do not invent results for it. Revisit it on a common compatible backbone if necessary.
- No new source training is performed. The same source checkpoint provenance caveat documented in the original LDC README remains applicable.

## 5. Output files

```
results/baselines/
  tent/seed_101/
    effective_config.yaml
    batches.csv
    segments.csv
    run.json
  ...
  runs.csv
  summary.csv
  per_corruption.csv
```

`run.json` includes accuracy, protocol, test IDs, checkpoint SHA-256, upstream commit, runner hash, versions, timing and device. `summary.csv` gives mean, sample standard deviation and completion flag across seeds. Accuracy is stored as a fraction, not a percentage. A method with one finished seed is explicitly marked incomplete when the protocol expects three. `per_corruption.csv` averages each domain across completed seeds.

An optional convenience table combines baseline and LDC summaries:

```bash
python summarize_baselines.py --ldc-summary results/test/summary.csv
```

Verify that the original LDC `run_manifest.json` and baseline `run.json` agree on the protocol, checkpoint hash, test IDs and seed set before reporting this combined table. The convenience merger does not certify LDC-side identity.

## References

- Common benchmark: https://github.com/mariodoebler/test-time-adaptation
- CIFAR-10-C YAMLs: https://github.com/mariodoebler/test-time-adaptation/tree/main/classification/cfgs/cifar10_c
- TENT: https://github.com/DequanWang/tent
- CoTTA: https://github.com/qinenergy/cotta
- EATA: https://github.com/mr-eggplant/EATA
- SAR: https://github.com/mr-eggplant/SAR
- ROID: https://arxiv.org/abs/2306.00650

## Verification status

Python syntax checked. No GPU experiment, upstream dependency installation or actual checkpoint/data run was performed in the authoring environment. No numerical results are included. Run the smoke command above before allocating long VM jobs.

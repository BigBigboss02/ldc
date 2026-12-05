# When Better Prototype Alignment Leads to Worse Classification

Standalone research implementation for a controlled study of learnable drift compensation (LDC) in continual test-time adaptation (TTA). No imports, symlinks, configs, or code from earlier numbered experiments are required. The repository implements **one** adaptation engine and five diagnostic studies. It is not a claim that LDC always fails or that the best configuration is state of the art.

## 1. Files

| File | Responsibility |
|---|---|
| `core.py` | Source-anchored dense/diagonal projector, independent optimization and inference references, entropy/diversity, BN smoothing, cancellation and held-out isometry diagnostics |
| `data.py` | CIFAR and ImageNet data/model adapters, disjoint identity splits, class means and checkpoint fingerprints |
| `run.py` | Shared validation, experiment conditions, two-GPU scheduler, per-trajectory results and paired summaries |
| `analyze.py` | Generate diagnostic PDF figures from the resulting CSVs |
| `selfcheck.py` | Synthetic CPU checks including all five modules and aggregation |
| `prepare_imagenet_c.py`, `imagenet_protocol.py` | Optional reproducible local ImageNet corruption generator |
| `cleanup_legacy.sh` | Dry-run-first archive of explicit old code paths, not data/results deletion |
| `paper.tex`, `paper.pdf` | Manuscript with pending result cells |

Python 3.10+ on Linux. Existing `tta` Conda environment with matching PyTorch/torchvision/CUDA is preferred. Do not reinstall working CUDA wheels just to run this project. `requirements.txt` gives dependency ranges; the actual versions are recorded in the data/run manifests. Plotting requires matplotlib. Optional ImageNet corruption generation uses `requirements-generation.txt` in the separate `cccgen` environment.

## 2. One experimental framework

`P0` is the source mean. `P` is the source-anchored transported prototype, optionally blended with confident target means. Optimization uses `(1-lambda)*P0 + lambda*P`; passive inference uses `(1-mu)*P0 + mu*P`. All heads on a given encoder trajectory are evaluated on identical pre-update features. The inference head never enters the loss, pseudo-label correction, BN update, or projector training. Only BN affine parameters are optimized. Current-batch BN smoothing, if enabled, occurs **after** online predictions and before the encoder gradient step; the projector is fitted after this gradient step. Both recipes share this order. The conservative recipe is a new matched implementation, not an exact reproduction of a previous numbered version.

| Study | Design |
|---|---|
| `Plasticity` | Six optimization strengths × six passive inference strengths (0, .1, .25, .5, .75, 1), two recipes; raw recipe also includes a separate blend-on reference with optimization endpoints and all six inference strengths. |
| `Exact` | Both optimization endpoints and inference endpoints, both recipes; exact source means and oracle/FC query probes at corruption boundaries 1, 5, 10, 15. |
| `Cancellation` | Reuses the endpoint trajectories from Plasticity (including raw blend reference). Records pre-update, post-BN, post-gradient, post-projector and post-blend objective, entropy, marginal entropy, margins and label-scored diagnostic accuracies. Fits translation and orthogonal (possibly reflective) transformation on alternating feature pairs and scores the held-out pairs every 50 batches. |
| `Stability` | Raw reference with one change at a time: encoder LR 1e-6/1e-5/1e-4, cosine logits, smoothed BN, diagonal projector, temporal marginal entropy, or blending. Identical settings are deduplicated. Both optimization/inference endpoints. |
| `Scale` | ImageNet pilot, both recipes, optimization/inference endpoints, exact and oracle probes at four selected boundaries. |

Two base recipes: `raw` (squared Euclidean logits; frozen source BN running moments; dense identity-initialized, warm-started source-to-current affine map; batch diversity) and `conservative` (cosine logits; BN moment mixture weight .2; source-anchored diagonal ridge map with held-out reliability and displacement bounds; temporal marginal diversity). Both default to no blending. Temporal history is detached, and used unchanged across all within-step comparisons; no temporal-gradient rescaling. The reference raw LR is 1e-4, temperature 50 for CIFAR-10/ImageNet and 10 for CIFAR-100; diversity 1 for CIFAR-10 and .5 otherwise. Conservative LR 1e-5, logit scale 10, diversity .5, temporal weight .95. Dense projector Adam LR 1e-4, 5 steps. Constrained map ridge .1, slope cap .02, bias cap .02 times fit-source feature RMS, relative prototype displacement cap .5, reliability from held-out MSE improvement and nondecreasing cosine. Blend reference weight .1, confidence .8. These settings are prior-informed reference choices, not independently confirmed optima.

## 3. Data requirements

Existing data are reused, not deleted or overwritten. Default `~/data`:

```
resnet18.pt                    # CIFAR-10, huyvnphan checkpoint, maxpool retained
cifar100_resnet18.pth           # CIFAR-100, CIFAR stem, no maxpool
cifar-10-batches-py/           # can also be under cifar10/ or CIFAR-10/
cifar-100-python/
CIFAR-10-C/{labels.npy,gaussian_noise.npy,...}
CIFAR-100-C/{labels.npy,gaussian_noise.npy,...}
```

The source data/checkpoint are not embedded because of their size. For a new machine, obtain the source data via torchvision's CIFAR10/100 download, official CIFAR-C arrays (CIFAR-10-C Zenodo 2535967; CIFAR-100-C Zenodo 3555552), and the matching pretrained checkpoints from `https://github.com/huyvnphan/PyTorch_CIFAR10` and `https://huggingface.co/ivantv/cifar100-resnet18`. Store the actual state dictionaries at the paths above. Strict loading rejects an incompatible architecture. No source retraining. All 50k clean training images compute the source means. The ImageNet adapter uses torchvision `ResNet50_Weights.IMAGENET1K_V1` (cache or automatic weight download) and 50 labeled training images per synset from `~/data/imagenet/train`; validation synset directories under `~/data/imagenet/val`. It reuses `~/data/imagenet_c_local10/{plan.json,complete.json,<corruption>/5/...}`. A new generation can be done with the bundled script in `cccgen` (new destination recommended), but it is not necessary if the existing manifest and files are present. The pilot is **not** the official ImageNet-C images. `--imagenet-c` changes the pilot path.

### Disjoint identity splits (new protocol)

All 15 standard corruptions, severity 5, canonical order, no reset. CIFAR uses class-stratified identity partitions with seed 44: 500 validation, 1,000 oracle support, 1,000 held-out query and 7,500 online-test identities. Each test trajectory processes 112,500 observations. Oracle support and query never enter the online adaptation stream; no target labels enter encoder or projector updates. Label use for stratified splitting, validation scoring and retrospective diagnostic scoring is explicitly permitted by this research protocol. Query and support are fixed across corruptions and seeds. On the local 10-images-per-class ImageNet pilot, partition 2/2/2/4 images per class (2,000/2,000/2,000/4,000; 60,000 online observations per trajectory). Oracle estimates on the pilot are noisy. Source recomputation on ImageNet is exact on the specified 50k training subset, not the full ImageNet training set. CIFAR oracle means have 100 images/class for CIFAR-10 and 10/class for CIFAR-100. Query observations repeat across corruption types and seeds; they are not independent datasets. This protocol differs from the older 95% test split and cannot be numerically compared without qualification.

## 4. Hyperparameter policy

Do not tune every intervention independently: this would confound the causal comparison. The default search chooses **one shared base setting per dataset and recipe**, using only validation identities. Six one-factor candidates (base, two alternate LRs, two alternate temperatures or cosine scales, one alternate diversity weight) are evaluated at both fixed and coupled endpoints, with three repeated 15-corruption validation cycles, seed 44. Choose the highest arithmetic mean of the two endpoint accuracies, first candidate on ties. Projector parameters remain preset. This balances the endpoints without selecting on test results. All movement strengths, exact diagnostics, cancellation analyses and stability interventions reuse those selections. Validation repetition tests longer adaptation, not independent samples. `--fixed-settings` skips the search and uses the declared reference settings; use a separate root if switching protocols. This is a legitimate controlled exploratory alternative but should not be called validation-selected. For the paper's default protocol, run the search.

Cross-VM: both machines can run the same search in parallel without intervention. Compare the `selected.settings` dictionaries in `selection/*.json` before combining studies. Small numerical differences could select a different candidate. For strict identical settings, run `python run.py --validate-only` on one VM, copy its entire `selection/` directory to the other, then use `--selection-dir /path/to/copied/selection`. The importer checks code fingerprint, dataset identity split, checkpoint/source hashes, target sizes/manifest and batch size. It is not a full cryptographic verification of every CIFAR-C array. If selections differ, use a new output root for the affected reruns, or report separately. Do not cherry-pick test results. The source fingerprint includes versions, code, identity splits and CIFAR-C size/mtime; copying the same data onto a different VM may change mtime, so job caches are local, not portable.

## 5. Run instructions on the two VMs

Upload the ZIP to the home directory of both VMs. Unzip to a new folder; do not replace existing code. `tmux` commands below are intended for Bash, from an SSH terminal. Start `tmux` first (or use the following detached commands). Verify `nvidia-smi`, `tmux ls`, and available disk space before running. Do not launch duplicate jobs against a busy GPU.

```
mkdir -p ~/ldcTTA_Paper
unzip -n ~/ldcTTA_Paper.zip -d ~/ldcTTA_Paper
cd ~/ldcTTA_Paper
conda activate tta
python selfcheck.py
```

On VM 1 (both GPUs), launch Cancellation first, then Plasticity (reuses the endpoint trajectories; this produces endpoint evidence sooner):

```
tmux new -s ldctta_paper_vm1
cd ~/ldcTTA_Paper && conda activate tta && python selfcheck.py && \
python -u run.py --modules Cancellation Plasticity --gpus 0 1 --workers 2 \
  --root ~/results/ldcTTA_Paper_VM1 && \
python analyze.py --root ~/results/ldcTTA_Paper_VM1
```

On VM 2 (both GPUs), launch Exact, then Stability:

```
tmux new -s ldctta_paper_vm2
cd ~/ldcTTA_Paper && conda activate tta && python selfcheck.py && \
python -u run.py --modules Exact Stability --gpus 0 1 --workers 2 \
  --root ~/results/ldcTTA_Paper_VM2 && \
python analyze.py --root ~/results/ldcTTA_Paper_VM2
```

Each runner queues smoke, validation and final jobs automatically; failed jobs stop the phase with a log path. The 84 Plasticity trajectories include 72 primary and 12 raw blend endpoints; Cancellation reuses 36 of these, not additional GPU runs. Exact has 24 trajectories, and Stability has up to 96 after deduplicating the selected learning rate. These are full three-seed experiments. Each CIFAR VM has 8 smoke trajectories and 48 validation trajectories (22,500 observations each); they reuse cached selections/jobs if the same command is resumed. Full execution may be substantially longer than earlier studies; real hardware runtime is unmeasured. Use `--seeds 101` with a *separate* output root for a preregistered single-seed pilot if time is tight; don't treat it as a three-seed result. `--smoke-only` verifies real checkpoint, data, adaptation and held-out query probes; no research scores from smoke. No extensive tuning or method variants beyond the planned controls.

From another SSH terminal, detach and monitor using:

```
tmux detach-client -s ldctta_paper_vm1
tmux capture-pane -p -t ldctta_paper_vm1 -S -40 | tail -40
```

Substitute `ldctta_paper_vm2` on VM 2. Reattach with `tmux attach -t SESSION`. Resume by rerunning the same command after stopped child processes have exited. Completed jobs have atomic `done.json`; incomplete ones restart at the trajectory boundary. The scheduler uses a root lock, and verifies job identity and main output existence. If code, data or version changes, use a new result root; do not bypass the identity checks. Keep source data available during Exact/Scale diagnostics, even though online updates require only source prototypes/encoder and unlabeled target images.

### Scale after priority CIFAR studies (VM 2)

```
tmux new -s ldctta_scale
cd ~/ldcTTA_Paper && conda activate tta && \
python -u run.py --modules Scale --gpus 0 1 --workers 2 \
  --root ~/results/ldcTTA_Paper_Scale && \
python analyze.py --root ~/results/ldcTTA_Paper_Scale
```

If the local pilot is absent, generate it with `conda activate cccgen; python -u prepare_imagenet_c.py --workers 6 --dest ~/data/imagenet_c_paper10` and pass `--imagenet-c ~/data/imagenet_c_paper10`. Use installed generation dependencies; do not overwrite the previous pilot. The prior generator records package versions and per-corruption file manifests. Its real operators and ImageNet CUDA execution are untested here. ImageNet Scale is 12 test encoder trajectories plus validation/smoke; exact source recomputation and ResNet-50 cost make this potentially expensive. If GPU OOM, run **all** Scale conditions with a shared lower `--batch` in a new root, not only one condition.

## 6. Outputs

`<root>/data/` stores initial means, counts and provenance; `<root>/selection/` stores all candidates and selected settings. Per-job `batches.csv` contains sample counts, correct counts, prediction concentration, prototype movement, projector fit error and (endpoint trajectories) cancellation stages; `segments.csv` contains per-corruption accuracy; `oracle.csv` contains held-out query accuracy and distance to target means plus distance to exact source means when available; `oracle_prototypes.pt` contains the actual vectors and support counts. `done.json` contains all per-run scores, seed and configuration, and timing. All scores are fractions, paired contrasts are percentage points. `<root>/<Study>/summary.csv`, `runs.csv`, `oracle.csv`, `paired.csv`, and `Cancellation/cancellation.csv` are aggregate outputs. `<root>/figures/` contains generated plots. The code reports sample SD across seeds, not confidence intervals across independent datasets.

Cancellation ratio uses only batches with encoder objective improvement > 1e-6. The numerator is the change caused by replacing the old optimization reference with the new projected (pre-blend) reference; the denominator is post-BN to post-gradient improvement, isolating the gradient update. Lambda=0 is a zero-reversal control. `ratio_of_sums`, median ratio, full reversal fraction, and excluded count are separate; small or negative gain batches are not treated as meaningful ratios. The optional orthogonal fit is restricted to the joint span of fit pairs, with identity on the complement; scores on held-out pairs assess approximation, not proof of actual global isometry. The projector's reported MSE is training MSE for dense and pre-reliability held-out MSE for constrained; do not compare the two as identical evaluation measures.

To transfer compact results (keep originals on VM), on VM1:

```
cd ~
tar --exclude='*/oracle_prototypes.pt' --exclude='*/source.pt' \
  --exclude='*/Validation_*/batches.csv' -czf ldcTTA_Paper_VM1_results.tar.gz \
  results/ldcTTA_Paper_VM1
```

Repeat with VM2 or Scale paths. Full archive: omit the exclusions. If needed split with `split -b 100M -d -a 3 file.tar.gz file_part_`. These commands don't remove anything.

## 7. Clean old VM code safely

The cleanup script only moves named legacy files/directories into a timestamped folder. It does not touch `~/data`, `~/results`, `~/external`, Conda, raw results archives, or the new repository. Check old sessions/processes first. Run `bash cleanup_legacy.sh --preview`, review the list, then `bash cleanup_legacy.sh --apply`. No blanket `rm -rf`, no broad `killall`, no deletion of research records. Ambiguous home-level files (`model.py`, `data.py`, `config.py`, etc.) are deliberately left alone because they may be shared with other projects. You may inspect and archive them manually if no longer needed. Moving legacy code frees the home-directory listing, not disk space. Keep the archive until the course submission and paper reproducibility checks are complete.

## 8. Verification and limitations

Python syntax checks and synthetic CPU tests of all five modules, aggregation, passivity, immutable prototypes, interpolation and isometry invariance passed during packaging. Actual CIFAR checkpoints, real images, multi-GPU execution, and the long experiments were not available in the creation environment and have not been executed. Mandatory real smoke checks run before validation. The code does not include external TTA implementations because the new paper's core claim uses matched within-framework controls, not a competitive leaderboard; the native source FC/NCM controls are included. If adding external baseline results later, include their code/configuration and matched protocol. The new splits are separate within this protocol but contain identities studied in earlier exploratory work, so they are not a genuinely independent confirmatory dataset. No result or claim of novelty is asserted in the blank manuscript. Preserve the exact final code and manifests when publishing.

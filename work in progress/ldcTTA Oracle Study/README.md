# ldcTTA: oracle prototype diagnostics (CIFAR-10-C and CIFAR-100-C)

## Purpose

This is a diagnostic study, not a proposed test-time adaptation method or a new V5. It isolates the *instantaneous classification effect* of prototype position from differences in encoder trajectories. It uses the archived V3 diagonal iterative projector and V4g source-anchored reliability-gated projector, unchanged. Their full native adaptation objectives are **not** reproduced: both are passive heads on the same encoder. Compare this with the previous matched full-pipeline ablations, which measured total effects including changed gradients.

## Install and queue all experiments on VM 1

Upload `ldcTTA_Oracle_Study.zip` to `/home/manuel/`. Then run:

```bash
mkdir -p ~/ldctta_oracle
unzip -n ~/ldcTTA_Oracle_Study.zip -d ~/ldctta_oracle
cd ~/ldctta_oracle
for f in config.py data.py model.py; do
    ln -sfn "$HOME/$f" "$f"
done
ls -l config.py data.py model.py
```

The original CIFAR-10-C source loader, model and protocol configuration must already exist in the home directory, as in the previous ablation study. These symlinks do not modify them. Check that none are broken. The code checks the previous CIFAR-10 and CIFAR-100 pretrained checkpoint hashes and uses the original source normalization and all 50,000 clean source training images. Existing result folders are not modified.

```bash
tmux new -s ldc_oracle
```

Inside tmux:

```bash
cd ~/ldctta_oracle && \
conda activate tta && \
python selfcheck_oracle.py && \
python -u run_oracle.py --smoke --gpus 0 1 --workers 2 && \
python -u run_oracle.py --gpus 0 1 --workers 2
```

The full run follows the smoke test automatically. From another SSH terminal: `tmux detach-client -s ldc_oracle` or `tmux capture-pane -p -t ldc_oracle -S -40 | tail -40`. If a job fails, inspect `~/results/ldctta_oracle/logs/`. Run the same command to resume completed compatible jobs; interrupted jobs restart. The output root is locked to prevent concurrent schedulers. Do not modify code/data while running; use a fresh root for changes. The new result root is `~/results/ldctta_oracle`.

## Experimental design

- Datasets: CIFAR-10-C and CIFAR-100-C, severity 5, all 15 historical corruptions in the original order, one continual stream, no resets. Default adaptation IDs: original 9,500 IDs, three paired stream seeds 101, 102 and 103. Batch size 64; no use of target labels in adaptation, transport, BN updates or hyperparameter selection. Online labels are read only for reporting after predictions/updates.
- Encoder trajectories per dataset: BN smoothing + BN-affine-only Adam at LR 0, 5e-6, 1e-5, 5e-5, 1e-4; plus LR 0 with source BN moments frozen. Default trajectory uses the original frozen cosine prototype head, scale 10, individual entropy minus 0.5 marginal entropy, smoothing momentum 0.2 (V3 convention). At LR 0 no gradients or optimizer updates are performed. No hyperparameter search: this is a fixed diagnostic sweep. Total 2 datasets x 6 conditions x 3 seeds = 36 full jobs, plus 2 GPU smoke jobs.
- All six classifiers use the same encoder state: frozen P0, passive V3 iterative transport, passive V4g anchored reliability-gated transport, exact source class means recomputed with the current encoder, target class means computed on separate labelled diagnostic support, and original FC head as an additional comparison. The source and target oracle never participate in adaptation. The initial and checkpoint snapshot is pre-gradient after smoothing target BN (at the final batch of the checkpoint segment), matching the feature space where the learned heads were computed. Oracle inference uses frozen BN stats, no updates, no gradients. The last batch's gradient update is accounted for only at the next batch, by design.
- The default diagnostic query is the original 500 reserved validation IDs, never used as adaptation inputs during these jobs. The target support consists of 2,000 distinct stratified image IDs from the 9,500 adaptation IDs (200/class on CIFAR-10-C, 20/class on CIFAR-100-C); their labels are used only to construct the diagnostic target oracle. The support can include images appearing later in the stream: the target oracle is privileged, retrospective, not a deployable online algorithm. Support and query identities never overlap across corruptions. The support can overlap with the unlabelled adaptation stream, but query cannot. Validation IDs have been used for past development; this is exploratory, not a new untouched test set.
- The source oracle re-encodes all 50,000 original training examples at each selected checkpoint (raw mean per class, same normalization as the historical prototype cache). The target oracle uses 2,000 labelled target support observations from the checkpoint's corruption, with the same encoder. At checkpoint zero the source oracle is exactly P0. These oracles are class means, not guaranteed optimal classifiers or theoretical upper bounds.
- Default checkpoints: before adaptation on Gaussian noise, then after segments 1 (Gaussian noise), 5 (glass blur), 10 (fog), 15 (JPEG compression). All 15 segments still produce online accuracy for the frozen/V3/V4g/FC heads and batch projector diagnostics. The initial checkpoint is reported but excluded from aggregate post-adaptation accuracy. Query IDs repeat across checkpoints and seeds, so observations are correlated; the summary SD is across three seeds and is not an independent-sample confidence interval.

## Optional, separately scoped studies

For an alternative strict holdout protocol with **both** support and query excluded from the adaptation stream, 2,000 support and 2,000 query IDs are stratified from the historical 9,500 IDs, leaving 5,500 adaptation IDs (82,500 observations). The original reserved 500 remain unused. This uses labels only to stratify the experimental split, not to adapt the model. Use a new output directory:

```bash
python -u run_oracle.py --strict-holdout --root ~/results/ldctta_oracle_strict --smoke --gpus 0 1 && \
python -u run_oracle.py --strict-holdout --root ~/results/ldctta_oracle_strict --gpus 0 1
```

Other options: `--datasets 10` or `--datasets 100`, `--checkpoints all` (15 post-adaptation source oracle recalculations rather than 4), `--objective fc` (original FC instead of frozen cosine prototypes drives the identical entropy+diversity objective). Supply a new `--root` for a different plan, and use the same flags for smoke and full phases. The FC trajectory is not exact TENT, as it retains smoothed BN and diversity.

## Outputs

- `summary.csv`: each dataset, LR, BN condition, classifier; mean query accuracy across post-adaptation checkpoints, seed SD, paired gain vs frozen.
- `checkpoint_summary.csv`: per checkpoint and head accuracy, source and target prototype MSE/cosine, relative prototype displacement, feature drift, classification margin. Cosine prototype margins use scale 10; FC margins are not directly comparable due to calibration.
- `online_summary.csv`: full stream accuracy for the 4 deployable heads on identical encoder trajectories. Oracle accuracy is not full-stream online accuracy.
- `all_diagnostics.csv`, `all_online_segments.csv`, `runs.csv`: detailed aggregate inputs and elapsed times. Each job has `diagnostics.csv`, `online_segments.csv`, `batch_metrics.csv`, and `run.json` including query/support IDs, checkpoint and code provenance.

```bash
cat ~/results/ldctta_oracle/summary.csv
cat ~/results/ldctta_oracle/online_summary.csv
cd ~
tar -czf ldctta_oracle_results.tar.gz results/ldctta_oracle
```

## Reading the results

- Source oracle vs frozen: does perfect recomputation of the original source class means actually help in this adapted space?
- Target oracle vs source oracle: does repositioning toward the target-domain class distribution provide additional benefit? This is a comparison of empirical class means from different distributions, not an exact additive causal decomposition.
- Learned transport vs source oracle: compare actual prototype MSE, cosine, classification margin and accuracy. Reduced MSE is not equivalent to improved decisions.
- LR 0 + smooth BN vs LR 0 + source BN frozen: separates drift arising from BN moments from gradient updates. Compare higher learning rates with lower rates cautiously; they can change the feature space and classification quality simultaneously.
- All methods at a given checkpoint see the same query features and encoder parameters. These passive heads do not measure the end-to-end effect of allowing transport to change the adaptation gradients. Previous paired full-pipeline ablations address that separate question.

## Verification and runtime

Synthetic CPU tests exercise exact class means, truly frozen source/BN, BN-only drift, paired shared encoder trajectories, diagnostics that leave states unchanged, ID splitting, and aggregation. Python compilation and synthetic checks passed in the build environment; the real CIFAR data, checkpoint loading and CUDA job have not been executed there. Included smoke test checks actual datasets/GPU and must succeed before full run. Default study re-encodes 7.2 million source training observations in full jobs (36 x 4 x 50,000), plus 5.13 million stream observations; checkpoint zero reuses P0. Runtime is uncertain; roughly 1.5–3 hours on two RTX 2080 Ti GPUs, with disk/CPU overhead and GPU contention possibly pushing it higher. All-checkpoint mode is considerably more expensive. Do not confuse these diagnostic timings (including oracle computation) with deployment speed.

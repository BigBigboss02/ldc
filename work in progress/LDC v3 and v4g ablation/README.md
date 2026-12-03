# ldcTTA — CIFAR-10-C component ablation and controlled TENT-style search

This is an exploratory experiment, not a new proposed ldcTTA variant. Its purpose is to determine why V3 reached 78.27% and whether the learned projector helped or hurt. The archived V3 and V4 implementation files are included byte-for-byte. No old code or results need to be overwritten.

## VM 1 setup and single queued command

Upload the ZIP to `/home/manuel/` on `mll-gpu-manuel-2080x2`. Then:

```bash
mkdir -p ~/ldctta_cifar10_ablation
unzip -n ~/ldcTTA_CIFAR10_Ablation.zip -d ~/ldctta_cifar10_ablation
cd ~/ldctta_cifar10_ablation
# Reuse the original authoritative source model and stream generator.
for f in config.py data.py model.py; do
    test -f "$HOME/$f" || { echo "Missing $HOME/$f"; break; }
    ln -sfn "$HOME/$f" "$f"
done
ls -l config.py data.py model.py
```

Start a new tmux session (`tmux new -s ldc_ablation`). Inside it:

```bash
cd ~/ldctta_cifar10_ablation && \
conda activate tta && \
python selfcheck_ablation.py && \
python -u run_ablation.py --smoke --gpus 0 1 --workers 2 && \
python -u run_ablation.py --gpus 0 1 --workers 2
```

No intervention is required between phases. Do not run another scheduler against the same output directory. Completed jobs are checked and reused on restart; partial jobs restart from source. `--root` can select a fresh result directory. Do not change code or inputs mid-run. The smoke test has its own stage-specific job IDs and never contributes to research results.

The code uses `~/data/resnet18.pt`, `~/data/CIFAR-10-C/`, and the original source CIFAR-10 training data. If clean training data is missing, torchvision may download it. Source prototype cache is prepared once in the new output root, using only source training labels, with checked checkpoint and source code provenance.

## Fixed ablations

A: current-batch BN with native FC, no affine updates (same definition as archived BN Adapt).
B: exact V3 smoothed BN with native FC, no affine updates.
C: B with cosine prototype classification (scale 10), no affine updates.
D: C plus entropy minimization using Adam, BN affine only, LR 5e-6.
E: D plus marginal entropy maximization, weight 0.5, no projector.
F: exact original V3 with iterative transport, settings unchanged. The original LDC class is directly invoked.
G: smoothed BN and original FC logits, entropy plus diversity, same LR and weight as E. FC logits are left at their original scale; hence E/G includes any head calibration difference.
V4g transport / no transport: exact archived V4g with selected CIFAR-100-C settings (LR 1e-5, temperature 10, ridge 0.1, temporal momentum 0.95 etc.); no additional tuning for CIFAR-10. Both versions are run on paired streams.

A/B compare immediate vs smoothed target moments. B/C compare classifier heads. C/D compare entropy updates. D/E compare marginal entropy. E/F compare enabling the learned projector under the exact fixed V3 settings. E/G compare the prototype and FC heads under the same adaptation objective. These are conditional effects, not a full factorial design. Enabling transport can change future adaptation gradients, so F/E measures its total effect on the adaptive pipeline rather than a pure instantaneous prediction effect.

## Controlled TENT-style comparison

The local TENT-style adapter uses current-batch BN with disabled running statistics, the source FC head, Adam on BN affine parameters only, one step per batch, no resets. This is a local implementation, not a claim to reproduce every detail of the upstream TENT wrapper. Historical segment-count parity is explicitly reported for the default published LR (1e-3). It is an empirical check rather than exact logit equivalence. The published original configuration archived in the previous runs used Adam, LR 0.001, beta 0.9, zero weight decay, one update. Local implementation uses beta2=0.999.

Run five test configurations: default LR 1e-3 with entropy only; matched fixed LR 5e-6 without/with diversity; separately validation-selected LR for entropy-only and entropy+0.5 marginal entropy. This design separates conservative optimization from diversity at one fixed LR and shows tuned results separately. Each loss gets the same LR candidates: 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3. Screen one cycle on held-out 500 IDs, then carry the two highest-scoring rates and best conservative rate (if distinct) for each loss to extended validation (19 cycles, 142,500 observations, repeated IDs). Highest extended mean accuracy wins, ties favor smaller LR. All fixed ablation settings remain unchanged; no search over ablation components.

## Protocol

The exact original model loader, split and stream generator are required. Checkpoint SHA and full original protocol/validation order are verified against archived reference. Severity 5, 15 original corruption segments, same original 9,500 test IDs, batch size 64, three independent paired seeds 101–103, no reset between segments, 142,500 observations each. Validation uses only reserved 500 IDs (seed 44; reshuffled seed per cycle), labels used only after predictions for selection metrics; no test labels enter model steps or selection. Each full run starts from the source checkpoint. Extended validation repeats image identities, so it measures stability rather than adding independent samples. Final evaluation is exploratory because CIFAR-10-C test results were used in earlier development.

## Output and monitoring

```bash
tmux capture-pane -p -t ldc_ablation -S -40 | tail -40
nvidia-smi
cat ~/results/ldctta_cifar10_ablation/summary.csv
cat ~/results/ldctta_cifar10_ablation/paired_differences.csv
cat ~/results/ldctta_cifar10_ablation/historical_parity.csv
cat ~/results/ldctta_cifar10_ablation/selected_hyperparameters.json
cd ~
tar -czf ldctta_cifar10_ablation_results.tar.gz results/ldctta_cifar10_ablation
```

The result archive includes logs, all batch/segment records, validation results, selected settings, seed results, paired accuracy gains (percentage points), runtime and peak allocated GPU memory, historical per-segment count comparisons for A/F/default-LR TENT-style, and provenance. `run.json` is written last. The timing is end-to-end per stream, with method-specific diagnostics and overhead; not a pure latency benchmark. The ablation class reuses the V3 base (including allocating a frozen snapshot not used by the no-projector paths); peak memory is descriptive, not a minimized implementation comparison.

## Verification / limitations

Synthetic CPU checks exercise all 14 named test configurations and confirm that E produces exactly the same logits and parameter/buffer updates as original V3 with an identity projector over a multi-step toy stream. They verify no convolution updates and no BN affine updates for A/B/C. Source and stream files live on the VM; actual CUDA/data smoke test has not been run in the development environment. Historical counts are archived from previous results, not invented; discrepancies should be investigated rather than silently assumed reproducible. Original V3 test mean elapsed time was ~112.6 seconds across 3 runs. Full experiment is 42 test jobs, 12 short validation jobs, 4–6 extended validation jobs and 11 smoke jobs. On two RTX 2080 Ti GPUs allow roughly 45–90 minutes depending on I/O, process setup and validation loader overhead.

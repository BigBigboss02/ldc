# LDC V3 — fixed-configuration exploratory experiment

## Goal

One integrated prototype-based TTA method, not a comparison of internal variants. V3 targets instability of the iterative transport mechanism and fluctuations of target BN moments. No hyperparameter selection is run by default. The values below are design choices, not validated optima; no accuracy improvement is guaranteed.

## Installation and execution

Extract all five files beside the existing V1 `config.py`, `data.py`, and `model.py` in `/home/manuel/` on VM 2. V3 does not need the V2 Python files. It reuses the V1 model loader and data interface and an exact copy of the V2 protocol reference. Keep `data/resnet18.pt`, `data/CIFAR-10-C/`, and source CIFAR-10 data. Use the same existing `tta` Conda environment. No additional dependencies or baseline reruns are required for this exploratory comparison. Do not overwrite the V1/V2 files or results.

```bash
cd ~
conda activate tta
python selfcheck_ldc_v3.py
python -u run_ldc_v3.py --smoke --gpus 0 1 --workers 2
```

The smoke test prepares a source prototype cache (source CIFAR-10 training labels only). If the source training files are absent, it attempts to download them through torchvision. Smoke uses two tiny streams and does not produce research accuracy. Do not start the full run if either check fails.

Then, in a new tmux session:

```bash
tmux new -s ldc_v3
```

```bash
cd ~
conda activate tta && python -u run_ldc_v3.py --gpus 0 1 --workers 2
```

Detach from a separate SSH terminal with `tmux detach-client -s ldc_v3`. The scheduler launches three independent test runs (101, 102, 103) over two GPUs, then writes a combined summary. There are no validation jobs in the default run. Each seed processes the entire 15-corruption stream in order; there is no reset between segments. Results go in `results/ldc_v3/`. Completed jobs are reused when restarting with the same code, inputs, and output root; interrupted jobs restart from the beginning. The scheduler locks its output directory. Do not run multiple schedulers in that directory. If changing the code/settings, use a fresh `--root` to preserve provenance.

Optional: to evaluate the same fixed configuration on two longer validation streams before automatically testing, use `python -u run_ldc_v3.py --validate --gpus 0 1 --workers 2`. There is no selection even with this option. Add `--no-test` to run only validation. The validation stream deliberately reuses 500 held-out image IDs for all five severities over four cycles. This tests duration but does not create independent observations. The default skips this stage to save time.

## Method

At each batch, the previous snapshot encodes the current unlabeled inputs using the exact parameters and smoothed BN statistics from the previous prediction. The current backbone updates its stored moments with an exponential mixture of target batch moments and encodes the same inputs. Only the BN affine parameters receive gradients, while the stored means/variances are updated manually with no gradient. For an incoming biased variance v_b and mean m_b, current stored mean m and variance v, and target weight w, use:

- m_new = (1-w)m + w*m_b
- v_new = (1-w)v + w*v_b + w*(1-w)*(m_b-m)^2

Each layer updates its own moments once per forward pass, beginning from source checkpoint moments. This is smoothed target BN, not the exact BN Adapt baseline (which uses immediate target-batch statistics). The mean-shift term makes the variance a consistent mixture variance. A previous snapshot is taken before the encoder gradient update; the next transition accounts for that gradient update as well as the changing moments. The same current input batch is used for both feature spaces.

For paired old/current features z and z', let c = mean(z), delta = z'-z. For each feature coordinate, fit a centered diagonal residual map:

`p(u) = u + a * (u-c) + b`

with componentwise multiplication. Fit `a` by ridge regression on centered z against delta (regularizer scaled by coordinate energy plus a small positive floor); estimate `b` by a shrunk mean delta. Clamp slope and shift, reject the fit if its training MSE increases, and cap each transported prototype's actual displacement to 1% of its previous norm per step. This cap is not a bound on total accumulated drift. The map is re-estimated at each transition from unlabeled pairs and applied to the previous prototypes, not source-anchored or pseudo-label blended. There are 2*d fitted coefficients rather than d*d+d (1,024 versus 262,656 at d=512); no projector Adam loop, LR or step count. This trades expressivity for stability and lower computation.

Class predictions use cosine logits scaled by 10 and the transported prototypes. The adaptation loss is mean per-image entropy minus 0.5 times entropy of the batch-averaged soft probabilities (Adam's diversity term). Predictions are recorded before the BN affine optimizer step for the batch; the current target moments and unlabeled transport are already used. This matches V2's pre-gradient prediction timing. Only unlabeled images enter LDC.step. Target labels are read after predictions solely for accuracy and oracle class means (batch-local, at least two examples per class); diagnostic values are never fed back. Oracle alignment is directional cosine, not a proof of semantic alignment.

## Fixed settings

| Setting | Value |
|---|---|
| Encoder optimizer | Adam, BN affine only |
| Encoder LR | 5e-6 (10x smaller than V2 winner) |
| Cosine logit scale | 10 |
| Diversity weight | 0.5 |
| Target BN moment weight | 0.2 |
| Diagonal projector ridge | 0.1 |
| Absolute residual slope cap | 0.02 |
| Shift cap per coordinate | 0.02 times old feature RMS (with floor) |
| Max per-step prototype displacement | 1% of prior norm |

These settings were chosen conservatively based on V2 instability, not by a new grid search. The integrated changes prevent a causal attribution of improvement to any one component; that is intentional for the current development stage.

## Protocol and interpretation

V3 verifies the checkpoint SHA-256, archived original full protocol, and validation ID order using `ldc_v3_protocol_reference.json`. Uses identical data.py stream generator and source model loader; severity 5, 15 corruptions, 9500 held-out original image IDs, batch size 64, 142500 observations per seed, seeds 101/102/103. Prototype initialization uses raw mean feature vectors computed from clean CIFAR-10 training examples (as in V2). Because the old test results guided V3 development, these are exploratory comparisons only, not a fresh confirmatory test. Baseline settings/outputs must still be verified independently before publication.

## Results and progress

```bash
tmux capture-pane -p -t ldc_v3 -S -40 | tail -40
ls -lt ~/results/ldc_v3/logs/
cat ~/results/ldc_v3/summary.csv
cat ~/results/ldc_v3/fixed_hyperparameters.json
```

The summary has an empty validation_accuracy cell if optional validation was not run. `test_runs.csv`, `jobs/*/run.json`, `batches.csv`, `segments.csv` and `logs/` record seed-level metrics, configuration/provenance, per-batch accuracy, prediction imbalance, prototype motion/clipping, projector fitting error, mean pairwise prototype cosine, and oracle alignment. `run.json` is a completion marker. To follow live progress, use `tail -f` with the specific active log filename. To transfer results:

```bash
cd ~
tar -czf ldc_v3_results.tar.gz results/ldc_v3
```

## Verification and limitations

Python syntax compilation and CPU selfchecks were executed on synthetic networks/streams. These check smoothing, affine-only updates, snapshot consistency, identity fit, bounded motion, finite outputs over 50 transitions, smoke/full/long stream logic, and invariance of predictions to oracle diagnostics. The actual original model/data files and CUDA VM were not available in this execution environment, so full GPU execution is unverified; perform the real smoke test. The prior V2 implementation was inspected and reused for loader, protocol and scheduling logic. Smoothed BN and diagonal transport may be insufficient to beat existing baselines; the intended next step is to inspect real accuracy and alignment results rather than claim success in advance.

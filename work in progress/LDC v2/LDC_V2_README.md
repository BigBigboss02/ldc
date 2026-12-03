# LDC V2 — integrated continual test-time adaptation

This package adds a single proposed method. No fixed-prototype, anchored, blended, or entropy-only experiments are scheduled. Each search candidate is a configuration of LDC V2, not a separate competing method. The original V1 scripts and results remain unchanged.

## 1. Deployment

Use your second VM (`mll-gpu-manuel-2080x2b`) with two RTX 2080 Ti GPUs and the existing `tta` Conda environment. Copy the contents of this ZIP to `/home/manuel/` beside the original `config.py`, `data.py`, `model.py`, and `data/` directory. You do NOT need to copy or reinstall the external baseline repository, Conda, PyTorch, or CIFAR-10-C. The scripts deliberately reuse the existing checkpoint and the three original loader/config modules. Do not replace those modules. V2 does not use the old `validate.py` or `test.py`.

Expected paths:

```
/home/manuel/
  config.py                         # existing V1
  data.py                           # existing V1
  model.py                          # existing V1
  data/resnet18.pt                  # existing V1, exact checkpoint required
  data/CIFAR-10-C/                  # existing V1, all 5 severity levels
  ldc_v2.py                         # new
  run_ldc_v2.py                     # new
  ldc_v2_protocol_reference.json    # new, archived V1 protocol and validation IDs
  selfcheck_ldc_v2.py                # new
  LDC_V2_README.md                   # new
```

The checkpoint is verified against SHA-256 `72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0`. V1 protocol and validation ID order are checked against the archived manifest. If verification fails, investigate before changing the check. The model is expected to expose a torchvision-style `.fc` linear layer. The original source checkpoint loader is used to remove uncertainty about checkpoint architecture. A mismatch raises an error.

### Smoke test (do this first)

```bash
cd ~
conda activate tta
python selfcheck_ldc_v2.py
python -u run_ldc_v2.py --smoke --gpus 0 1 --workers 2
```

The CPU selfcheck uses a small synthetic network and mocked V1 stream interfaces. The smoke test runs the real checkpoint/BN/projector on two short validation corruption segments, not the held-out test IDs. It also computes and caches source prototypes once from all 50,000 labeled clean CIFAR-10 **training** examples (source labels are allowed in this initialization). It reuses the original normalization and downloads the clean training dataset only if it cannot find it in the supported locations. The cache is in `results/ldc_v2/source_prototypes.pt`. It is separate from V1's cache because the exact V1 prototype construction was not available for inspection. Never use CIFAR-10 test labels to create source prototypes.

### Full automatic run

After the smoke check succeeds, create a single new tmux session on VM 2:

```bash
tmux new -s ldc_v2
```

Inside it:

```bash
cd ~
conda activate tta && python -u run_ldc_v2.py --gpus 0 1 --workers 2
```

This is the **only** full-run command required. It schedules candidates across both GPUs; every candidate has its own model, optimizer, prototypes, and complete ordered stream. The scheduler waits for both GPUs at every selection boundary, selects one global winner, then automatically runs all three exploratory test seeds. No need to start another tmux session for GPU 1, no manual queue manager, and no communication between VMs. If you want to stop after validation, use `--no-test`. Don't run two schedulers against the same result root. `--gpus 0` works on a single GPU, but is slower. Do not use a GPU that's already occupied by another experiment. No new library installation should be necessary in the existing tta environment.

Open a second SSH terminal to detach (avoids VS Code intercepting Ctrl+B):

```bash
tmux detach-client -s ldc_v2
```

To monitor progress from any SSH terminal on that VM:

```bash
tmux capture-pane -p -t ldc_v2 -S -40 | tail -40
nvidia-smi
ls -lt ~/results/ldc_v2/logs | head
```

Individual child-process stdout and errors go to `results/ldc_v2/logs/*.log`. Inspect the path printed by the scheduler if it says FAILED. On interruption, completed jobs are skipped only if their recorded settings/protocol/data IDs/checkpoint/prototype/code/software identity agrees. An interrupted job starts again from source; there is no mid-stream checkpointing. Failed phases never automatically select a winner or launch the next phase. Rerun the same command to resume. If you edit V2 or original modules, use a new `--root results/ldc_v2_revision2` so that old and new results cannot be silently mixed.

## 2. Method

A single integrated method: source class prototypes, batch-statistics BN, BN affine gradient updates, Adam's entropy/diversity objective, and iterative drift compensation.

### Feature space and batch-normalization drift

With target-batch BN, there is no single fixed representation space: even a frozen encoder can map the same image differently depending on the other batch members. V2 explicitly tracks this shift. On batch t:

1. Compute old features for the current images using the previous pre-gradient encoder snapshot **and the previous batch's frozen BN moments** (initially the source checkpoint's moments). This is the space in which the existing prototypes reside.
2. Compute current features from the same images using the current encoder and current batch BN moments (biased per-channel variance, as in training-mode BN). All convolution parameters are frozen; only BN affine parameters are trainable. No running-statistics EMA, no corruption resets.
3. Fit a linear affine transport from the paired old features to current features using normalized MSE and optional identity regularization. The map is initialized to identity at every step, not accumulated as a global matrix. Transport prototypes iteratively by applying the fitted map to previous prototypes. The projector sees detached unlabeled features, never target labels.
4. Produce logits using `temperature * cosine_similarity(feature, prototype)` (temperature is an inverse-temperature scale). Predict on the current batch **before** the encoder gradient step, but after unlabeled current-batch BN and transport. This is transductive within the batch, not strict past-only inference.
5. Save the current pre-gradient feature space, including exact batch BN moments. Update BN affine parameters with Adam and loss `mean H(q_i) - lambda * H(mean q_i)`. The next transition includes the effect of this gradient update and the next batch's BN statistics. This keeps the prototype state consistent with the space in which the predictions were made. It differs from simply fitting pre/post-update features with BN in train mode, which would miss the batch-to-batch BN drift.

The code separates `DriftCompensator` from `LDC`, so a future adapter can supply paired features from another TTA method. Residual (`I + W`) and identity-initialized direct affine (`W`) projector parameterizations have the same expressivity; their optimizer paths can differ. Both are still iterative LDC. The logit scale, reset-per-transition projector and normalized MSE are explicit V2 design decisions; the V1 adaptation source code was not available to verify exact formulas. There is no guarantee that they improve accuracy. The source prototypes are raw class means; cosine similarity is used for classification, not for the raw-feature transport objective.

### Hyperparameter search (one method only)

| Stage | Jobs | Data |
|---|---:|---|
| 1 | 7 | 1 cycle, encoder LR 1e-7 to 1e-4 |
| 2 | 12 | 1 cycle, one-factor changes around best stage-1 LR |
| 3 | 8 | top 4 short-search configurations, 2 seeds, 4 cycles each |
| 4 | 3 | single global winner, original V1 held-out test IDs/seeds |

Each cycle uses 500 original validation IDs, 15 corruption types, and all five severity levels in ascending severity blocks, with new stream permutations. One cycle = 37,500 observations / 600 batches. Four cycles = 150,000 observations / 2,400 batches, comparable to the original 2,235-batch test horizon. The same 500 identities are repeated; this is a deliberate long-horizon stress test, not 150,000 independent validation images. It is also a mixed-severity stream, unlike the original severity-5-only test. It reduces but does not eliminate validation-to-test distribution mismatch. The model is not reset between blocks or cycles. Selection uses average severity-5 accuracy (across cycles, then seeds), not test results. Only four finalists run the longer expensive stage. The stage-2 search is not exhaustive and can miss hyperparameter interactions. All candidates retain positive diversity weight.

Starting settings: encoder LR 1e-5, cosine scale 10, diversity weight 0.5, projector LR 1e-4, five projector steps, identity penalty 1e-3, residual parameterization. Stage 2 tries scales 5/25/50, diversity 0.25/1, projector LR 1e-5/1e-3, steps 1/10, identity penalty 0/0.01 and direct affine. Encoder optimizer is Adam, one update per batch. The exact chosen settings are saved. The full search processes approximately 30,600 validation batches (plus 6,705 test batches) across two GPUs; timing is not measured. This is much more than the V1 search, deliberately for long-horizon stability. Monitor actual job runtimes instead of assuming an ETA.

### Test protocol and diagnostics

Final exploratory comparison uses the original V1 severity-5 continual stream, 9,500 original test IDs, 15 corruptions, batch size 64, seeds 101/102/103, same pretrained checkpoint and source normalization. No reset at corruption boundaries. The test is labeled **exploratory** because V1 test results informed V2 design; the test identities have already been inspected through aggregate results. It is not an untouched confirmatory set. A new, prespecified dataset or previously unseen corruption benchmark and matching baseline runs are required for final confirmatory claims. The code does not manufacture a new independent test set by reshuffling previously seen IDs. Existing baseline results are reference numbers only until their configurations and protocol are verified.

Test diagnostic: compute batch-local oracle class means from the current features and true labels, only for classes with at least two batch examples; record cosine similarity to the transported prototype, averaged over available batch/class pairs. These are noisy local diagnostic means, not true global target class centers. Because BN is batch-dependent, a global mean across different batch spaces is not automatically well-defined. The labels are never passed to `LDC.step` or used in gradients, transport, model selection on test, or prediction. No oracle diagnostics during selection.

## 3. Results

```
results/ldc_v2/
  source_prototypes.pt
  specs/                          # explicit settings for each job
  logs/                           # terminal output per job
  jobs/<job_id>/batches.csv       # accuracy, entropy, projector MSE, collapse indicator
  jobs/<job_id>/segments.csv      # per-corruption/severity/cycle accuracy and optional oracle diagnostic
  jobs/<job_id>/run.json          # completion marker and provenance
  stage1.csv
  stage2.csv
  stage3.csv
  selected_hyperparameters.json
  test_runs.csv
  summary.csv
```

Accuracy values are fractions. For final results, run:

```bash
cat ~/results/ldc_v2/summary.csv
cat ~/results/ldc_v2/selected_hyperparameters.json
```

Archive when finished:

```bash
cd ~
tar -czf ldc_v2_results.tar.gz results/ldc_v2
```

V2 success criterion: improve upon the established baselines, especially provisional ROID 77.61% and BN Adapt 77.15%, under comparable evaluation. No claim of improvement before testing. Avoid further test-guided tuning on the same benchmark; preserve these exploratory results. The source-prototype initialization and exact original V1 loader interfaces should be verified by the real GPU smoke test. CPU checks do not constitute a real CIFAR-10-C or CUDA test.

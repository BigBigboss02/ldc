# Baselines + LDC V3: modular exploratory experiment

## Quick start (VM 1, the baseline VM)

Keep the existing `tta` environment, `run_baselines.py`, `config.py`, `data.py`, `model.py`, `external/test-time-adaptation/`, `data/` and original `results/baselines/`. Extract the six supplied files beside them (normally `/home/manuel/`). The included `ldc_v3.py` and `ldc_v3_protocol_reference.json` are byte-identical to the previous V3 package, not edits to V3. No new dependencies are required if the previous baseline environment works.

```bash
cd ~
conda activate tta
python selfcheck_baselines_ldc_v3.py
python -u run_baselines_ldc_v3.py --smoke --gpus 0 1 --workers 2
```

Smoke tests all seven host methods, each on two small validation-ID corruption segments, never the full test stream. The scheduler prepares source prototypes once from CIFAR-10 training images. If the source data are not present it uses the same torchvision download mechanism as V3. Do not begin the full run if any smoke test fails. Per-job error logs are in `results/baselines_ldc_v3/logs/`.

```bash
tmux new -s baselines_ldc_v3
```

Inside the session, run:

```bash
cd ~
conda activate tta && python -u run_baselines_ldc_v3.py --gpus 0 1 --workers 2
```

The two GPUs take independent jobs from a queue; CoTTA starts first because its three runs take longest. Default: source, BN Adapt, TENT, EATA, SAR, ROID, CoTTA, each with seeds 101/102/103. There is no HP search. Completed jobs are reused when the exact same command is restarted; interrupted jobs restart from the source model. No old baseline files are changed. Do not run simultaneously with another scheduler writing the same results root. Use a fresh `--root` if changing implementation or inputs. To run only ROID and SAR first, append `--methods roid sar`; subsequently running without `--methods` reuses those completed jobs. One source cache is shared. The `--summary-only` option summarizes available completed jobs, including when other jobs are still running.

Detach from a separate SSH terminal:

```bash
tmux detach-client -s baselines_ldc_v3
```

Progress and results:

```bash
tmux capture-pane -p -t baselines_ldc_v3 -S -40 | tail -40
ls -lt ~/results/baselines_ldc_v3/logs/
cat ~/results/baselines_ldc_v3/summary.csv
```

To inspect partial results: `conda activate tta; python run_baselines_ldc_v3.py --summary-only`. To transfer once complete:

```bash
cd ~
tar -czf baselines_ldc_v3_results.tar.gz results/baselines_ldc_v3
```

## Exact integration

This is a prediction-side module, not a replacement adaptation algorithm. The host receives the same unlabelled pixel inputs as in the original baseline runner. Its classifier, objective, optimizer, BN policy, model reset, teacher, augmentation and prior-correction mechanisms remain unchanged. The module uses the exact V3 `DriftCompensator` class and the V3 cosine logit scale and smoothed BN policy. It owns two separate encoder snapshots with original source BN buffers, initialized from the same source checkpoint, and an initial source class-mean prototype tensor. For each batch:

1. Evaluate current normalized images in the previous sidecar prediction feature space.
2. Copy the host's current **pre-update** encoder parameters (not its linear head or BN buffers) into the current sidecar encoder. For CoTTA use the pre-update EMA teacher's encoder, not the student.
3. Update only the sidecar's BN moments using V3's 0.2 mixture update. Evaluate the same batch in that current sidecar feature space. Estimate and apply V3's constrained diagonal transport to previous prototypes. Save the current sidecar snapshot for the next transition.
4. Independently call the native host adapter once. Its returned native logits (teacher/augmentation average for CoTTA; prior-corrected returned scores for ROID) are retained verbatim. ROID's and other hosts' own loss/updates do not use sidecar predictions.
5. Fuse native softmax probabilities and cosine-prototype softmax probabilities with fixed weight 0.5: `q = 0.5*softmax(native_logits) + 0.5*softmax(prototype_logits)`. Do not feed fusion back to the host. The sidecar does not run V3's own encoder Adam or marginal entropy objective because the host controls adaptation. Its branch uses one unaugmented view; native CoTTA still uses its full teacher-augmentation procedure. Source + LDC includes smoothed BN adaptation despite the native source branch being fixed.
6. After both predictions, read labels for accuracy and batch-local oracle cosine diagnostics only. Neither host nor sidecar receives labels.

This arrangement deliberately keeps the host and sidecar normalization spaces separate; the sidecar does NOT fit maps using features from two inconsistent BN policies. It does not reproduce standalone V3's encoder optimization, and should be called **baseline + V3 transport/prediction module**, not full V3 added to a baseline. Improvements can arise from the combination of smoothed normalization, transported prototypes and fusion; the experiment does not isolate transport alone. Equal-probability weighting is an exploratory design choice, not calibrated or optimized. No tuning on test labels. No guarantee of improvement; weak hosts can still degrade their feature parameters. No separate fixed-prototype experiment is launched.

## Evaluation and files

The full stream matches V3's reference: CIFAR-10-C, 15 standard corruptions, severity 5, 9,500 test identities, batch size 64, same three stream seeds, same checkpoint hash, no corruption-boundary resets other than those intrinsic to each baseline. Native predictions are scored in the SAME runs as the fused predictions; necessary to obtain the host features and drift. This avoids needing a separate rerun of each original baseline. `summary.csv` gives paired native and hybrid mean accuracy, percentage-point gain, sample SDs and completeness. Accuracy columns are fractions, gain is in percentage points. `runs.csv`, `jobs/<method>/seed_<seed>/batches.csv`, `segments.csv`, `effective_config.yaml`, `run.json` preserve provenance and trajectories. Smoke outputs are separate. `run.json` written last marks completion.

The runner verifies the archived V1 split/protocol and checkpoint and records software versions, source prototypes hash, upstream git revision and code hashes. If original `results/baselines/<method>/seed_<seed>/run.json` is available, it checks metadata, compares the effective YAML when present and checks integer correct counts for each corruption. `per_segment_counts_match` is encouraging but not full logits parity. `metadata_mismatch`, `config_mismatch`, `native_count_mismatch`, or `original_missing` must be investigated before claiming equivalence to the earlier baseline; the same-run native result remains the paired reference. Results are exploratory because the old test set guided V3 development. Before publication, verify baseline configs, use fresh independent evaluation, and assess the actual contribution of transport beyond fusion/BN, including inference cost.

## Verification status

Python syntax and synthetic CPU tests passed: sidecar transport, features and logits agree with standalone V3 when supplied the same pre-gradient encoder states; native model state and RNG remain unchanged on the toy deterministic network; alpha endpoints; oracle diagnostic isolation; aggregation. The original baseline runner and V3 source were inspected, and upstream native method interfaces were reviewed. The actual CUDA baseline environment, CIFAR data and exact original model loader are not available in the generation environment; all real GPU smoke tests still need to run. No performance result is fabricated. Native equality on the actual VM must be verified through the saved checks, not assumed from the toy tests.

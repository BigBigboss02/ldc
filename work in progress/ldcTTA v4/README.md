# ldcTTA V4 — CIFAR-100-C development suite

Eight exploratory versions, one shared codebase. This is not eight separately claimed paper methods. The pipeline runs targeted short screening, longer validation, then locked testing for each variant, with matched no-learned-transport controls. It does not rerun native baselines.

## Install and run (VM 1)

Keep the old V3 files and results. Extract this archive into a **new** `~/ldctta_v4/` directory on `mll-gpu-manuel-2080x2`. The Python files should be directly inside that directory. No new dependencies beyond the working `tta` environment for the prior CIFAR-100-C experiments. All existing data and checkpoint paths are reused. The checkpoint must match the SHA-256 from your prior CIFAR-100 run (`bcea223c8de3ad52615002365a801214ee78863351bc77f43eaa42a669e6bbe1`). The clean source data identity is verified as well. If the checkpoint is in a nonstandard location, pass `--checkpoint /path/to/cifar100_resnet18.pth` consistently to both commands. If needed, `--data-dir /path/to/data` changes the dataset directory.

```bash
tmux new -s ldctta_v4
```

Inside tmux, queue everything with a single shell chain (the `&&` prevents full testing from starting if a sanity check or smoke test fails):

```bash
cd ~/ldctta_v4 && conda activate tta && \
python selfcheck_v4.py && \
python -u run_v4.py --smoke --gpus 0 1 --workers 2 && \
python -u run_v4.py --gpus 0 1 --workers 2
```

From another SSH terminal, detach with `tmux detach-client -s ldctta_v4`. Check progress with `tmux capture-pane -p -t ldctta_v4 -S -40 | tail -40`. Detailed logs are at `~/results/ldctta_v4_cifar100/logs/`, and smoke logs are in its `smoke/logs/`. Use `nvidia-smi` to check GPU usage. The scheduler launches two independent jobs, one on each GPU, not distributed training. Stop with Ctrl+C inside tmux; completed jobs are reused if the exact same command is rerun. Incomplete jobs restart from their initial source state. On an error, inspect the named log; the scheduler stops launching new jobs after a failure. Do not run two schedulers in the same root. Changes to code/settings require a separate `--root`. The scheduler verifies a root manifest and per-job completion markers. It will not silently reuse mismatched completed runs.

## Method definitions

Common: original V3 smoothed BN (target weight .2, correct mixture variance), BN affine-only Adam, cosine head, source training class means, entropy plus diversity. The source encoder (original checkpoint moments/affine parameters) is frozen. Current target moments update once per incoming batch, before prototype transport and prediction; the current affine-gradient step comes after prediction. The paired source/current features encode identical images. Source anchoring replaces iterative projection. No target labels are passed into any adaptation method. Predicted and transported prototypes are recomputed relative to immutable P0 for each batch, rather than recursively applying new transformations. The fixed source-relative caps (slope .5, shift .5 times coordinate RMS, prototype displacement .5 times source prototype norm) permit larger cumulative drift than V3's 1% per-step cap. They are experimental choices, not tuned optima.

| Variant | Implementation |
|---|---|
| ldcTTAv4a | Source-anchored diagonal residual ridge regression; reject if fitting MSE worsens. |
| ldcTTAv4b | a plus randomly held-out 25% unlabeled feature pairs, reliability = max(0, 1 - projected MSE / identity MSE), cosine-error safeguard. |
| ldcTTAv4c | a with rolling image buffer; cache source features, re-encode old images using current model with BN updates disabled. |
| ldcTTAv4d | c plus b's holdout and reliability. |
| ldcTTAv4e | d with low-rank residual regression: randomized cross-covariance input subspace, ridge fit in that subspace, residual operator Frobenius cap; default rank 8. |
| ldcTTAv4f | b with soft source cosine-Gram preservation; refine diagonal slope/shift by 5 small Adam steps from ridge fit, minimize normalized fitting MSE + normalized geometry distortion + ridge, retain best feasible objective including identity. Then apply held-out reliability. |
| ldcTTAv4g | b plus running prediction-distribution entropy (EMA, default .95); correct gradient scale by 1/(1-beta) to prevent temporal smoothing from silently shrinking the diversity gradient. |
| ldcTTAv4h | b plus current-batch pseudo-class correction using at least two supporting examples, top-two relative confidence, absolute posterior >= 2/C and count/confidence-weighted prototype blending. No historical pseudo-feature cache. |

All held-out feature pairs are unlabeled; the split is for learning a map at the current time, NOT the outer labeled hyperparameter validation split. It does not guarantee class-center generalization. Prototype displacement is bounded relative to P0; the learned map can still distort geometry, hence controls and diagnostics. Geometry/low-rank choices are specific implementations of the earlier proposed concepts. V4h's confidence threshold is relative top-two posterior (p1/(p1+p2)), not absolute maximum softmax, because the latter can be impractically small with 100 classes and cosine scale 10. Pseudo-label correction uses the current unlabeled batch, allowed by our batch-online protocol. The control for h keeps pseudo-label correction active but disables learned transport; for g it keeps temporal diversity; other controls use fixed P0 and the exact selected encoder settings. Identical controls are deduplicated. These are not new candidate methods.

## Queue and experimental protocol

Fixed: same CIFAR-100 ResNet-18 checkpoint, same 100 class source means from 50,000 source images, same normalization, severity 5, 15 canonical corruptions, batch size 64, no resetting between corruptions/cycles. The 500 validation IDs and 9,500 test IDs are exactly the prior split (NumPy seed 44, independent of labels); the 95% test order matches previous V3 for each of seeds 101, 102, 103. Reserve IDs are the only target images used for screening/selection. Test accuracy has no role in selecting configurations. The test set was already inspected during development, so this is **exploratory**, not a fresh confirmatory benchmark. Each run starts from the source state. Validation cycles reuse the same images with new permutations, not independent observations. They deliberately stress long-term adaptation. All test images are independent of the validation IDs (though repeated corruption observations of a given test image are not independent). Record a fresh benchmark before final publication.

1. **Screen** all 104 one-factor-at-a-time candidates (11–15 per method) on 7,500 severity-5 observations (120 batches), seed 44. Default config plus changes in encoder LR {5e-6, 1e-5, 5e-5, 1e-4}; diversity {0.1,.25,.5,1}; cosine scale {10,20,50}; projector ridge {.01,.1,1}; variant-specific buffer {128,256,512}, rank {4,8,16}, geometry weight {.01,.1,1}, temporal EMA {.9,.95,.99}, pseudo relative confidence {.7,.8,.9}, pseudo blend {.05,.1,.2}. Shared base defaults are listed in `ldctta.py`. No Cartesian grid, no cross-factor joint optimization; this is targeted rather than exhaustive. Config counts a/b/c/d/e/f/g/h: 11/11/13/13/15/13/13/15.
2. **Extended validation**: two candidates per method, 16 total. Retain top short-screening candidate; if it uses an LR above 1e-5, deliberately retain best distinct conservative candidate as the second; otherwise retain second overall. Seed 45, 19 uninterrupted cycles of 15 corruptions, 142,500 observations (2,280 batches) per candidate. Select highest full-stream average validation accuracy per variant, tie-breaking by smaller encoder LR and deterministic ID. The long stage uses a single image-order seed; this is a cost/stability compromise. All chosen configurations are written before test jobs are dispatched.
3. **Test**: one chosen configuration per variant, three seeds (24 runs), plus 9–24 matched no-transport control runs depending on which settings coincide. All 142,500 observations per run (2,235 batches). No test-driven hyperparameter choice. `--long-cycles` can be changed for a separately named experimental root, but the default is recommended. No native baseline reruns.

The actual CUDA and full-data runs are unverified. The package compiles and passed synthetic CPU selfchecks on all eight methods, controls, frozen source state, buffers, identity maps, positive reliability on synthetic drift, displacement cap and exact V3 test ordering. Actual GPU throughput and memory usage (especially buffered and geometry variants) are unknown; the smoke test covers all eight methods. Target file sizes and modification times are recorded; the previous target file byte hashes were not archived, so this does not independently establish byte-for-byte target equality. Keep the same already-used dataset and archive dataset checksums for publication. Previously used CIFAR-100 checkpoint selection provenance still needs independent verification. Prior V3 run 101 took ~127 seconds in its saved results; V4 buffer and geometry overhead can be substantially higher. Roughly several hours on both GPUs, possibly longer, depending on actual V4 throughput.

## Results

```bash
cat ~/results/ldctta_v4_cifar100/summary.csv
cat ~/results/ldctta_v4_cifar100/selected_hyperparameters.json
cd ~ && tar -czf ldctta_v4_cifar100_results.tar.gz results/ldctta_v4_cifar100
```

- `screening.csv`, `extended_validation.csv`: candidate validation scores.
- `finalists.json`, `selected_hyperparameters.json`: selection provenance.
- `summary.csv`: chosen validation accuracy, mean test accuracy, sample SD, final-corruption accuracy, mean paired no-transport control accuracy and `transport_gain_pp` (positive means learned transport helped the matched method).
- `test_runs.csv`: per-seed matched differences and run IDs.
- `jobs/`: per-batch and per-corruption/cycle metrics and completion JSON (including fit/holdout MSE, reliability, cosine error, prototype geometry, prediction concentration, pseudo-label use and oracle diagnostics).
- `manifest.json`: config, source/checkpoint provenance, target inventory and code hashes.

A variant with the highest absolute accuracy may still have a negative transport gain; report both. The prior reference results are standalone V3 49.00%, V3 frozen 51.28%, ROID 58.64%, and ROID + frozen module 59.27%. Beating a prior frozen control is not evidence of transport benefit if other settings changed. No claims of statistical independence or significance based only on three repeated image-order seeds.

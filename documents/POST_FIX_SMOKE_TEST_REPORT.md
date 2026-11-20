# Smoke test report after training fixes

**PASS for the reduced ResNet18 + LwF + LDC workflow.** Verified November 20,
2026 (America/Toronto). Four runs passed **53 check groups and 561 assertion
evaluations each, 2,244 evaluations total**, plus seven supplementary regression
checks. These are execution checks, not a reproduction of the paper's accuracy
or a full training-time benchmark.

[SMOKE_TEST_RESULTS.json](SMOKE_TEST_RESULTS.json) contains configurations,
results, environment details, and SHA-256 hashes of the tested source, config,
and dependency requirements. The new runner is [smoke_test.py](smoke_test.py).

## Changes verified

| Previous issue | Updated behavior and evidence |
| --- | --- |
| CPU selection failed for `[-1]` | Production selection accepts `[-1]`, `["cpu"]`, and CPU device objects. The complete CPU pipeline passes without a selector patch. |
| NCM top-5 could report 500% | NCM returns up to five nearest classes; evaluation counts each example once. Perfect single-candidate predictions now return 100%. Small-class ranking and top-k membership checks pass. |
| Training controls ignored JSON | Epochs, batch size, workers, persistence, learning rates, and milestones are configurable. Tests check actual optimizer-step counts, batch size, workers, and persistence. |
| LDC computed backbone gradients | Both networks run in evaluation mode with gradient-free feature extraction. Detached features, absent backbone gradients, unchanged parameters/buffers, and updated projector weights are verified. |
| LDC assumed 512 features | The projector uses the backbone feature dimension. Full ResNet18 tests cover 512 features; a toy-network check covers eight features. |
| Checkpoints lacked prototype and training state | Version 2 saves prototypes, projector, config, class order, counters, optimizer/scheduler states, and Python/NumPy/PyTorch RNG states. Safe loading with `weights_only=True` and matching logits, prototypes, projector, and NCM predictions pass. |
| Runs could overwrite each other | Fresh runs use run/seed subdirectories, save resolved configs, and reject existing checkpoints. Separate seed paths and unchanged caller config are checked. |
| Resume repeated completed-task compensation | Complete replay restores both tasks without optimizer updates. Partial continuation restores task 0, trains missing task 1, fits LDC once, and saves its checkpoint. Mismatched checkpoint seeds are rejected. |
| Empty groups produced invalid metrics | Empty and sparse groups now produce finite values; regression checks pass. |
| Dependencies and CLI setup were incomplete | Requirements include `timm`, Linux setup is documented, and the CLI default points to the existing `exps/lwf.json`. Dependency consistency and CLI help checks pass. |

The default remains ResNet18/CIFAR100 with ten tasks, 200 initial epochs,
100 epochs per later task, and 20 LDC epochs per later task. The supplied config
uses four training/test workers and zero prototype workers, with persistent
workers when positive. Measure worker counts on the lab VM independently.

## Test scope and results

Each run uses ten classes split into two tasks of five, four training images
and two test images per class, batch size 20, seed 1993, one backbone epoch per
task, and the full 20-epoch LDC loop: 40 training and 20 test images total.
The harness substitutes the tiny dataset and adds instrumentation. Production
device selection, loaders, schedules, metrics, checkpointing, and algorithms
execute directly through `main` and the trainer.

Every invocation includes fresh training, complete checkpoint replay, and
continuation from a directory containing only the first task checkpoint.

| Run | Workers / prototype workers | Result | Total elapsed | Fixed-probe LDC MSE before → after |
| --- | --- | --- | --- | --- |
| Synthetic / CUDA | 0 / 0 | PASS, 561 assertions | 6.13 s | 0.718751 → 0.053246 |
| Synthetic / CPU | 0 / 0 | PASS, 561 assertions | 11.20 s | 0.719899 → 0.053313 |
| CIFAR100 subset / CUDA | 0 / 0 | PASS, 561 assertions | 10.03 s | 0.171418 → 0.018830 |
| Synthetic / CPU, worker process | 1 / 0 | PASS, 561 assertions | 35.53 s | 0.747337 → 0.045955 |

Elapsed includes imports, instrumentation, restoration, and continuation. CPU
and real-data GPU runs overlapped; these timings do not estimate the full
benchmark. The worker-process run verifies production loaders with persistence.
All runs verify zero exemplar memory, finite gradients and losses, compensated
old prototypes, and frozen snapshots. New task checkpoints are approximately
89.5–92.7 MB because they now include optimizer and prototype state.

## Environment

- Windows 11, Python 3.14.7, NVIDIA GeForce RTX 5080.
- PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, CUDA runtime 12.8.
- timm 1.0.31, NumPy 2.5.4, SciPy 1.18.1, Pillow 13.0.0, tqdm 4.70.1.
- Four PyTorch CPU threads for smoke runs.
- All 24 repository Python files and the new runner parsed successfully.
- `pip check`, production CLI help, and `git diff --check` passed.

[requirements-tested-windows.txt](requirements-tested-windows.txt) records the
installed environment; it is not a Linux lockfile. Use
[requirements.txt](requirements.txt) and the
[Linux setup instructions](LDC_supervised/README.md) on the server.

## Rerun and transfer

From the repository root, with the server environment activated:

```bash
python smoke_test.py --device cpu --data synthetic --output-dir smoke_artifacts/linux_cpu
python smoke_test.py --device cuda --data synthetic --output-dir smoke_artifacts/linux_cuda
python smoke_test.py --device cuda --data cifar100 --output-dir smoke_artifacts/linux_cifar100
python smoke_test.py --device cpu --data synthetic --num-workers 1 --output-dir smoke_artifacts/linux_workers1
```

Choose a fresh output directory each time. Locally in PowerShell, replace
`python` with `.\.venv-smoke\Scripts\python.exe`. Generated configs describe
training controls; the tiny dataset is supplied by the runner, so running those
configs directly does not reproduce its fixture.

Previous smoke outputs, checkpoints, timing probes, report, and dependency lock
were removed and replaced. The dependency environment was reused; the CIFAR100
download was retained under `.cache/cifar100`. New logs/checkpoints live under
`smoke_artifacts/`; these, environments, and caches are ignored by Git.
Commit the updated source, runner, report, JSON evidence, dependency files, and
`.gitignore` to the repository that the server will clone.

## Limits

The full benchmark, published accuracy, multi-seed training, multi-GPU execution,
other datasets, ADC/SDC, and Linux execution remain untested. Linux requires
server reruns and GPU visibility inside the VM.

Continuation operates at completed task boundaries and requires preceding task
checkpoints. An interrupted task restarts. Optimizer/scheduler states are saved
for inspection; each new task creates its optimizer. Exact mid-epoch or bitwise
continuation is not provided: worker state is not saved, and replay evaluation
consumes loader RNG. Legacy weight-only compatibility exists in code but was
not exercised by this new suite.

The eight-feature toy check validates projector sizing only. ViT's existing
`timm` branch still needs integration with this project's feature-output
interface and device handling before a ViT experiment; it is not validated here.

## Follow-up audit

On November 20, the tested source hashes were checked against the current files: all matched. Fresh synthetic CPU and CUDA runs each passed 561 assertions, including complete checkpoint replay and missing-task continuation. These 1,122 additional assertion evaluations are recorded under `reaudit` in the JSON evidence. The old `SMOKE_TEST_REPORT.md` path was removed; this report now has an explicit post-fix filename. The scope limits above still apply.

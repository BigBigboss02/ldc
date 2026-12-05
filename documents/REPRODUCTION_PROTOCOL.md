# CIFAR-100 supervised reproduction

The suite targets the CIFAR-100 columns of Table 1 in Gomez-Villa et al., ECCV 2024. It schedules 15 independent runs, one for each combination of method and seed. Each run starts with an untrained ResNet-18 and uses all 50,000 training and 10,000 test images across ten tasks of ten classes. Exemplar memory is zero. [Paper, §4.2 and Table 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192.pdf)

| Method | NCM | SDC | LDC | ADC | Table 1 final accuracy | Table 1 average incremental accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LwF+NCM | true | false | false | false | 40.5 ± 2.7% | 56.2 ± 3.6% |
| LwF+SDC | true | true | false | false | 40.6 ± 1.8% | 56.2 ± 3.0% |
| LwF+LDC | true | false | true | false | 45.4 ± 2.8% | 59.5 ± 3.9% |

NCM ranks all seen-class prototypes by squared Euclidean distance after L2 normalization of the prototypes and test features. Final accuracy is the NCM top-1 percentage on the full 100-class test set after task 10. Average incremental accuracy is the arithmetic mean of the ten post-task NCM top-1 percentages. The table above contains published values. [Upstream NCM implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/base.py)

## Training protocol

| Setting | Initial task | Incremental tasks |
| --- | --- | --- |
| Epochs | 200 | 100 |
| Batch size | 128 | 128 |
| Optimizer | SGD | SGD |
| Learning rate | 0.1 | 0.05 |
| Momentum | 0.9 | 0.9 |
| Weight decay | 0.0005 | 0.0002 |
| MultiStepLR milestones | 60, 120, 160 | 45, 90 |
| MultiStepLR decay factor | 0.1 | 0.1 |
| LwF distillation | First-task cross-entropy | Old-class distillation weight 10 and temperature 2, plus new-class cross-entropy |

All three methods use the upstream CIFAR-100 training pipeline with a padded random crop, random horizontal flip, brightness jitter, CIFAR-10 AutoAugment policy, tensor conversion, and CIFAR-100 normalization. New-class prototypes are computed on current-task training images using the evaluation transform. The same evaluation transform is used for the official test images. Hyperparameters are fixed before the test set is evaluated. [Supplement, §1.1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192-supp.pdf) · [Upstream training implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/lwf.py) · [Upstream CIFAR-100 data implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/utils/data.py)

LDC fits a bias-free linear projector with Adam at learning rate 0.001 for 20 epochs per increment. Both feature extractors are in evaluation mode and run without gradients. Each old prototype is projected once at the task boundary. SDC uses the upstream Gaussian kernel with σ = 0.3 and the upstream additive weight floor of 0.00001. The baseline carries forward old prototypes as stored. [Paper, §4.2 and Table 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192.pdf) · [Supplement, Algorithm 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192-supp.pdf) · [Upstream training implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/lwf.py)

## Differences among the sources and this suite

- The main paper and upstream training code use epoch 160 for the third initial-task learning-rate decay. The supplement lists epoch 180. The suite follows the main paper, upstream code, and requested epoch 160. [Paper, §4.2](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192.pdf) · [Supplement, §1.1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192-supp.pdf) · [Upstream training implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/lwf.py)
- Table 1 reports five seeds and class sequences. The paper gives no exact seed IDs or standard-deviation denominator, and the released configuration supplies seed 1993. The suite uses the requested seeds 1993–1997. A seed determines the NumPy permutation of canonical CIFAR-100 class IDs, and the same permutation is used across methods. The analysis states its standard-deviation convention. [Paper, §4.2 and Table 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192.pdf) · [Upstream experiment configuration](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/exps/lwf.json) · [Upstream class-order implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/utils/data_manager.py)
- The supplement describes applying NCM and SDC to trained LwF models. The suite independently trains all three methods for each seed as requested. Each individual run captures its own timing and checkpoint history. [Supplement, §1.1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192-supp.pdf)
- The upstream SDC implementation extracts old and new features on separate passes over a shuffled, randomly augmented loader. The suite evaluates both feature extractors on the same augmented minibatch so each drift vector compares the same image. It computes squared Euclidean distances and weighted sums directly, avoiding the upstream three-dimensional tiled arrays while preserving its kernel and weight floor. [Upstream SDC implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/lwf.py)
- The upstream LDC optimizer updates only the projector, while the current backbone's forward pass still builds a gradient graph. The local implementation freezes both feature extractors during projector fitting as specified in the supplement. The local NCM evaluation also fixes the upstream top-5 calculation. Table 1 comparisons use top-1. [Supplement, Algorithm 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192-supp.pdf) · [Upstream training implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/lwf.py) · [Upstream NCM implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/base.py)
- The upstream trainer uses eight workers for the main loaders and four for prototype loaders. The local config uses four main workers and zero prototype workers, with persistent workers for the main loaders. The local trainer also seeds Python and NumPy in addition to PyTorch. These differences and the installed package versions can affect numerical reproduction of published results. [Upstream training implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/models/lwf.py) · [Upstream seed implementation](https://github.com/alviur/ldc/blob/e3ea3e9f81ed698e97b3b108b814128297cb11a3/LDC_supervised/trainer.py)

## Server setup

The checkout is `/home/student/ldc` on `SCS-GPU-Gao-COMP5116`. The GPU environment is `/home/student/ldc/.venv-gpu/bin/python` with Python 3.13.7, PyTorch 2.11.0+cu128, and torchvision 0.26.0+cu128. The server exposes one 12 GiB NVIDIA RTX 3060 outside the Codex shell sandbox, which hides its device nodes. The suite runs sequentially on one GPU. A detached `tmux` launch of the runner with `--dry-run` printed all 15 planned runs and exited successfully. Common scheduler commands, a Slurm configuration, and repository-specific lab resource rules were absent from the inspected environment.

The official University of Toronto CIFAR-100 archive is cached at `/home/student/ldc/LDC_supervised/data`. Its MD5 matches the published value `eb9058c3a382ffc7106e4002c42a8d85`. Torchvision validated both extracted splits. The production data loader was checked with all five seeds and yields five distinct class orders, 5,000 training examples per task, and 1,000 test examples per ten seen classes. This check did not train a model. [CIFAR dataset and checksums](https://cave.cs.toronto.edu/kriz/cifar.html)

The runner writes batch logs, status, and summaries under `outputs/reproduction/`. Run outputs are separated by method and seed under `outputs/reproduction/runs/`. A compatible resume restores completed task boundaries and restarts the next unfinished task from its beginning. Keep the run directory and the same source and environment for resume.

## Run and monitor

Use a normal login shell on the GPU server. The dry run lists the 15 configurations before training.

```bash
cd /home/student/ldc
./scripts/run_reproduction.sh --dry-run
tmux new-session -d -s ldc-reproduction -c /home/student/ldc '/home/student/ldc/scripts/run_reproduction.sh'
```

The detached session continues after SSH closes. Check progress or follow the batch log after reconnecting.

```bash
/home/student/ldc/scripts/status_reproduction.sh
tail -F /home/student/ldc/outputs/reproduction/batch.log
```

After the original runner exits, resume restores compatible task checkpoints and skips verified completed runs.

```bash
tmux new-session -d -s ldc-reproduction -c /home/student/ldc '/home/student/ldc/scripts/run_reproduction.sh --resume'
```

The runner rebuilds the analysis after all 15 runs succeed. The standalone script also produces a progress report during an incomplete batch.

```bash
/home/student/ldc/.venv-gpu/bin/python /home/student/ldc/scripts/analyze_reproduction.py
```

The analysis uses sample standard deviation with denominator `n - 1`. Runtime comparisons sum task times through NCM evaluation, excluding checkpoint writes and interrupted work. Batch and run-attempt wall times are recorded separately, and status timestamps use UTC.

## Source-anchored LDC comparison

The source-anchored variant tests Adam’s direct projection in the same supervised CIFAR-100 protocol. It uses the same five seeds (1993–1997), class orders, ResNet-18 trained from scratch, LwF schedule, LDC projector architecture and optimizer, and NCM metrics as iterative LDC.

The variant freezes the task-1 encoder. When a class first appears, its prototype for immediate evaluation is computed with the current encoder, as in iterative LDC. The same images also give it an immutable class mean in the task-1 feature space. For later tasks, a freshly initialized projector fits the task-1-to-current feature mapping on current-task images and applies it to the saved source means of old classes. Task checkpoints store the frozen encoder and source means for resume. This experiment measures the effect of the projection rule under supervised LwF training. The proposed unlabeled test-time adaptation experiment uses a different protocol. [Adam’s feedback, p. 3](Research_Proposal_Feedback_Explained.pdf)

```bash
./scripts/run_reproduction.sh --source-anchored --dry-run
./scripts/run_reproduction.sh --source-anchored
./scripts/status_reproduction.sh --source-anchored
./scripts/run_reproduction.sh --source-anchored --resume
```

Before training, the runner checks that the saved iterative LDC results match the five seeds, class orders, dataset hashes, and training settings. The variant writes checkpoints and metrics to `outputs/reproduction/runs/ldc_source_anchored/`. Its report compares the new runs with the existing iterative LDC results seed by seed in `outputs/reproduction/source_anchored/analysis/report.md`.

## Bounded validation

Two-task CUDA smoke tests used 40 real CIFAR-100 training images and 20 test images with four workers. All three methods passed checks for class mappings, finite NCM results, prototype behavior, and full and partial task-boundary restore. A separate incremental update with batch size 128 used 0.81 GiB of peak PyTorch GPU allocation. The runner's failure, interruption, duplicate launch, resume, and analysis paths were exercised with temporary fixture runs. The full benchmark was unstarted at handoff.

To rerun the smoke tests with fresh output paths after signing in to the GPU server:

```bash
cd /home/student/ldc
smoke_dir="$(mktemp -d /home/student/ldc/smoke_artifacts/reproduction_check.XXXXXX)"
for method in baseline sdc ldc; do
  .venv-gpu/bin/python smoke_test.py --device cuda --data cifar100 --method "$method" \
    --num-workers 4 --data-root /home/student/ldc/LDC_supervised/data \
    --output-dir "$smoke_dir/$method" || break
done
```

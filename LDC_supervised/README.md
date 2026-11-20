# Exemplar-free Continual Representation Learning via Learnable Drift Compensation


## Implementation for Supervised Continual Learning

The code framework is taken from [PyCIL](https://github.com/G-U-N/PyCIL).

### Dependencies and Linux setup

Create an environment on the server; do not copy a Windows virtual environment.
From the repository root:

```bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# First install a matching torch/torchvision pair for the lab's GPU driver,
# using the lab's approved PyTorch wheel source. Then install the other dependencies:
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python smoke_test.py --device cpu --data synthetic --output-dir smoke_artifacts/linux_cpu
python smoke_test.py --device cuda --data synthetic --output-dir smoke_artifacts/linux_cuda
```

The CUDA smoke test requires the VM to expose an NVIDIA GPU. The requirements
include `timm`, which the network module imports. The local verification platform
and exact installed versions are recorded in the root smoke-test report; Linux
must be checked independently. No pretrained ResNet weights are downloaded for
the default CIFAR100 experiment.

### Datasets

We performed experiments for `CIFAR100`, `ImageNet100,`, `TinyImageNet`. When training on `CIFAR100`, this framework will automatically download it.  When training on other datasets, you should specify the folder of your dataset in `utils/data.py`.

```python
    def download_data(self):
        train_dir = '[DATA-PATH]/train/'
        test_dir = '[DATA-PATH]/val/'
```
To download ImageNet-Subset dataset: [Link](https://www.kaggle.com/datasets/arjunashok33/imagenet-subset-for-inc-learn)

### Run experiments

The code for LDC (Learnable Drift Compensation) can be found in [models/lwf.py](https://github.com/alviur/ldc/blob/main/LDC_supervised/models/lwf.py). The code for implementing [ADC](https://openaccess.thecvf.com/content/CVPR2024/papers/Goswami_Resurrecting_Old_Classes_with_New_Data_for_Exemplar-Free_Continual_Learning_CVPR_2024_paper.pdf) (Adversarial Drift Compensation) and [SDC](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_Semantic_Drift_Compensation_for_Class-Incremental_Learning_CVPR_2020_paper.pdf) (Semantic Drift Compensation) is also available at [models/lwf.py](https://github.com/alviur/ldc/blob/main/LDC_supervised/models/lwf.py).

To use LDC with LwF, run

   ```
    python main.py --config=exps/lwf.json
   ```

The configs can be modified in [exps/lwf.json](https://github.com/alviur/ldc/blob/main/LDC_supervised/exps/lwf.json).

The default remains ResNet18 with 10 CIFAR100 tasks and no exemplar memory.
`init_epochs`, `epochs`, and `ldc_epochs` default to 200, 100, and 20.
`batch_size`, `num_workers`, `prototype_num_workers`, `persistent_workers`,
`init_lr`, `lrate`, `ldc_lr`, `init_milestones`, and `milestones` are read from
the JSON config. Persistent workers are used only when the worker count is
positive. Compare worker counts on the server rather than assuming Windows
timings apply. The supplied config uses four workers for training/testing and
zero for the short per-class prototype loaders.

Run from `LDC_supervised/` so relative data paths resolve as intended:

```bash
cd LDC_supervised
python main.py --config exps/lwf.json
```

Each fresh invocation writes logs and checkpoints into its own run and seed
directories. The resolved configuration is saved with the run. To continue an
interrupted experiment, copy that resolved config, set `resume` to `true`, and
set `model_dir` to the exact existing seed checkpoint directory. Completed task
checkpoints are restored with their compensated prototypes, without fitting
LDC again; missing tasks are trained and saved. Keep the original dataset,
class split, backbone, and seed. Continuation requires the preceding task
checkpoints, not just the most recent file.

Checkpoints include network weights, prototypes, projector, configuration,
optimizer/scheduler state, task counters, and random generator states. They are
written at completed task boundaries: interruption inside a task restarts that
task. Exact mid-epoch or cross-platform numerical reproduction is not provided.
Legacy weight-only checkpoints can be replayed with prototype reconstruction.

NCM evaluation now ranks up to five nearest prototypes, and top-5 accuracy counts
each example at most once. LDC fits its projector using features computed without
backbone gradients; its width follows the backbone's feature dimension.
The smoke tests cover ResNet18; ViT and other backbones need separate validation.


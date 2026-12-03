# LDC V3: CIFAR-100-C and CCC-Hard

Independent benchmark transfer package. `ldc_v3.py` and `ldc_v3_module.py` are byte-identical to the supplied V3 archives (the standalone core's SHA256 is `31ce5de258affa2b020714c2a4a8484ffa7fc5f5147d032bb16475b609586fd2`). Their legacy CIFAR-10-specific CLIs are not used here. All new runs use `run_benchmarks.py`. No changes to your original project or results are needed. Unzip into a new folder `~/ldc_new_benchmarks` on each VM. Use the existing `tta` environment.

## Methods and scientific protocol

- LDC V3 uses the original fixed settings (BN affine Adam LR 5e-6, cosine scale 10, diversity weight 0.5, target BN moment weight 0.2, ridge 0.1, slope cap 0.02, shift cap 0.02 times coordinate RMS, prototype movement cap 1%). No hyperparameter selection. Class prototypes are raw feature means from **source training data only**.
- `ldc_frozen` is the identical standalone method with transport disabled, including the same BN smoothing, cosine head and adaptation objective. Run this control to determine the projector's incremental benefit; it is not a competing method.
- Each native baseline runs once per batch: the original native predictions, V3 sidecar-only predictions, and 50/50 probability fusion are scored simultaneously. No auxiliary encoder gradient update in the sidecar. Also report a matched fusion with frozen source prototypes using the very same sidecar features and native predictions. This controls for BN smoothing and fusion. CoTTA uses its EMA teacher's pre-call encoder; the native CoTTA output can also include augmentations. For RDumb and SAR native resets remain enabled; the sidecar observes the native encoder just before each call and retains its own state, so a reset inside a host call will first be observed on the next call. This is a specific integration policy, not a claim of exact internal timing equivalence.
- Methods: source, bn_adapt, tent, eata, sar, roid, cotta, plus rdumb on CCC (upstream EATA with reset config). Upstream dataset-specific YAML is loaded for all adaptive methods, with common batch size 64, backbone override, no external shift-boundary resets, mixed precision off, one update per batch. Upstream default batch size on CIFAR-100-C can be 200, so report the override and consider a separately predeclared baseline-sensitivity evaluation for publication. The EATA Fisher source loader is explicitly supplied with source training data, matching the configured sample count; no target information is used to initialize Fisher. Same pixel normalization for all methods on the same dataset. Native prediction timing is unchanged, while LDC uses the current batch's smoothed BN/transport before its gradient step. This is batch-online, not strictly past-only.
- CIFAR-100-C: canonical 15 corruptions, severity 5, seed-44 image-ID partition 500 reserve / 9500 test IDs, three independent ordering seeds (101/102/103), no resets at corruption boundaries. 142500 observations per seed (same scale as prior CIFAR-10-C). Reserve IDs used only by smoke, not tuning. `--full-cifar` is a separate 150000-observation protocol with a separate result root; choose in advance and do not mix.
- CCC-Hard: official locally generated CCC shards, baseline=0, transition speed 2000 by default, stream seeds 43/44/45. Official ImageNet preprocessing, 224x224, no shuffling, no reordering between shards, no reset. `--ccc-images 150000` is only a prefix pilot; 7500000 is the full length. The whole benchmark has 3 speeds x 3 seeds; run 1000, 2000, 5000 separately to cover all 9. No hyperparameter tuning on these streams. All methods must consume the same locally generated shards. Do not claim a prefix is the full CCC-Hard benchmark.
- Labeled target samples used only for accuracy and oracle diagnostics after predictions. At 100/1000 classes, a batch of 64 often has few classes with >=2 observations, so batch-local oracle coverage can be sparse. Report coverage and do not overinterpret this metric. CIFAR-100-C and CCC results may be considered new transfer evaluations only if settings are fixed before looking at them; any subsequent changes need independent confirmation.

## 1. CIFAR-100-C on VM 1

The package can download the CIFAR-100 source training data and a public ResNet-18 checkpoint from https://huggingface.co/ivantv/cifar100-resnet18 (documented 32x32 CIFAR stem, CIFAR-100 normalization, 75.84% reported test accuracy). The checkpoint is mapped from `shortcut`/`linear` names to torchvision `downsample`/`fc` and loaded strictly. The checkpoint file itself has not been fetched or executed in this environment; verify its source-training provenance and reported clean accuracy before publication. If it was selected using the CIFAR-100 test labels, use an independently source-trained checkpoint selected using only held-out source training images instead. Pass `--checkpoint /path/to/weights.pth` for a compatible CIFAR-stem torchvision ResNet-18 using the same normalization. Do not silently substitute a different architecture. The runner records checkpoint SHA-256, model code and stream identifiers. The public checkpoint is a convenience for initial research; it is not the standard RobustBench CIFAR-100-C model, so comparisons to published absolute numbers are not exact.

Download official corruption data (2.9 GB archive; keep enough room for extraction):

```bash
mkdir -p ~/data
cd ~/data
wget -c -O CIFAR-100-C.tar 'https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1'
echo '11f0ed0f1191edbf9fa23466ae6021d3  CIFAR-100-C.tar' | md5sum -c && tar -xf CIFAR-100-C.tar
cd ~/ldc_new_benchmarks
conda activate tta
python selfcheck.py
python -u run_benchmarks.py --dataset cifar100_c --smoke --gpus 0 1 --workers 2
```

Once smoke succeeds:

```bash
tmux new -s cifar100_ldc
cd ~/ldc_new_benchmarks
conda activate tta
python -u run_benchmarks.py --dataset cifar100_c --methods ldc ldc_frozen roid sar bn_adapt source --gpus 0 1 --workers 2
```

Later, the full set (all 7 native+sidecar pairs, 2 standalone methods) is:

```bash
python -u run_benchmarks.py --dataset cifar100_c --gpus 0 1 --workers 2
```

Completed compatible runs are reused. Summary is regenerated for the requested methods/seeds; use the full command with `--summarize-only` for a complete table. Output: `~/results/cifar100_c_95pct_b64/summary.csv`. Native and enhanced accuracy in the same run avoid separate baseline reruns. Optional `--methods ldc` is standalone only. No new dependencies if your VM1 `tta` environment still works. If needed use the exact previous upstream commit:

```bash
mkdir -p ~/external
# only if not already present:
git clone https://github.com/mariodoebler/test-time-adaptation ~/external/test-time-adaptation
git -C ~/external/test-time-adaptation checkout 8b2ed63255d906b6b0afaefc6ae630b9ec4bdaa1
```

The runner expects this commit from your previous results, and rejects tracked edits. `--allow-new-upstream` is an explicit protocol change; record and test it, do not mix commits across compared experiments. VM2 may require the same baseline dependencies as VM1; install compatible versions rather than blindly upgrading working PyTorch/timm. If your older commit lacks any YAML or has differing APIs, stop and inspect its smoke log rather than substituting a different method.

## 2. CCC-Hard on VM 2 — data prerequisite

Official repository https://github.com/oripress/CCC states that its hosted stream endpoint was retired. You must have licensed ImageNet-1K validation data arranged into 1000 synset directories, for official generation. The original clean ImageNet **training** images (or a preselected training-only subset, all 1000 classes, at least 50 images/class by default) are needed for source prototypes. Do not use ImageNet validation data as source prototypes. Full ImageNet train plus all 9 full CCC streams likely exceed the available VM disks. Use mounted storage, or stage a deterministic training-only subset and one CCC stream at a time. Default source sample is 50/class, selected by seed 44 independently of target data; this is a documented change from CIFAR's all-source examples, not a target-driven selection. The source sample count and provenance are saved. Use a shared source cache or identical source subset and checkpoint for all methods.

Expected directories (change command paths as needed):

```
~/data/imagenet/train/n01440764/*.JPEG  # and all other 999 training class folders
~/data/imagenet/val/n01440764/*.JPEG    # and all other 999 validation class folders
~/data/ccc_pilot/baseline_0_transition+speed_2000_seed_44/serial_00000.tar
```

Install generation dependencies in a separate environment to avoid destabilizing the working TTA installation. Example environment (dependency resolution and the official generator have not been executed here):

```bash
mkdir -p ~/external
git clone https://github.com/oripress/CCC ~/external/CCC
conda create -n cccgen python=3.10 -y
conda activate cccgen
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy<2' 'scipy<1.13' 'numba==0.59.1' 'scikit-image==0.22.0' 'opencv-python-headless==4.9.0.80' wand pandas requests 'webdataset==0.2.86' pillow
# Wand also needs ImageMagick runtime libraries; ask the VM administrator if missing.
```

The official generator may depend on its remote calibration pickle and auxiliary assets; their current availability is not verified. If it fails, retain the error and obtain official assets, not a fabricated corruption sequence. The wrapper changes only the official `cutoff=7500000` for prefix generation, without editing tracked files; writes a generation manifest. To prevent corrupt partially regenerated streams, it refuses a nonempty stream directory. A prefix is generated in whole official shards (at speed 2000, 26k observations per shard), so a 150k pilot may generate 156k and evaluation uses the first 150k. Official generator local reproducibility can depend on file enumeration, versions and RNG state. Archive/share the exact shards used by all methods; do not independently regenerate them for each method.

```bash
cd ~/ldc_new_benchmarks
conda activate cccgen
python -u generate_ccc.py --repo ~/external/CCC \
  --imagenet-val ~/data/imagenet/val --dest ~/data/ccc_pilot \
  --speed 2000 --seed 44 --images 150000
```

If `webdataset` is missing in your existing tta env, install the same version as above. Switch back to `tta` for evaluation. ImageNet ResNet-50 (torchvision V1 weights, checkpoint SHA256 recorded; matches official evaluator's `pretrained=True`) is downloaded automatically. A different model would constitute a new protocol. Confirm all native methods using the smoke run.

```bash
conda activate tta
python -u run_benchmarks.py --dataset ccc_hard --ccc-root ~/data/ccc_pilot \
  --imagenet-train ~/data/imagenet/train --seeds 44 --speed 2000 \
  --ccc-images 150000 --methods ldc ldc_frozen source bn_adapt roid sar rdumb --smoke --gpus 0 1
```

Then use the same command without `--smoke` in a tmux session `ccc_ldc`. A 150,000-observation run is a pilot; it is not independent of its full-stream extension. For full official-length runs use a **new** generation destination and `--images 7500000` for each seed and transition speed. Evaluate using `--ccc-images 7500000`, `--ccc-root` pointing to the full root, and `--seeds 43 44 45 --speed 2000` (repeat for 1000 and 5000). Check disk space first: generate/store/measure a prefix before estimating the full storage. Avoid independently generating shards on both VMs; they should use identical bytes, e.g. a mounted common read-only directory. If disk is limited, complete one stream before deleting or archiving it and proceeding to the next. Full runs can take days. CoTTA may be very slow or exceed 11 GB on 224x224 inputs; default CCC methods exclude it and TENT/EATA, but `--methods` can request them. If a native method does not fit, report the constraint or use a shared smaller batch size in a separate result root for all methods; do not silently drop samples or compare different batching.

The default CCC result root includes speed, prefix length, source count, and batch size, e.g. `~/results/ccc_hard_s2000_n150000_p50_b64/summary.csv`. If running separate seed sets, run `--summarize-only` with all seeds once finished. No midstream resume: a job interrupted halfway is restarted from its source state; all completed jobs remain intact. If changing code, checkpoint or data, use `--root` to point to a new directory. `--gpus 0 1` allocates independent jobs to each device; it is not multi-GPU model parallelism. Each VM's scheduler has a lock; use separate output roots for concurrent schedulers. Logs are under each root's `logs/` and summaries contain `complete` flags. `run.json` is written last as completion marker. The source cache validates checkpoint and source ID metadata; CCC file identity records filenames and sizes (not hashes). For final publication, additionally archive SHA256 manifests of source and target datasets/checkpoint and package versions.

## 3. Interpret results

- `standalone_mean`: LDC or matched standalone fixed prototype control.
- `native_mean`: original baseline output.
- `module_mean`: sidecar head alone.
- `combined_mean`: native + V3 50/50 prediction fusion.
- `frozen_combined_mean`: matched fusion, same smoothed features but no prototype transport.
- `improvement_pp`: combined minus native, in percentage points.
- `transport_gain_over_frozen_pp`: combined minus frozen-combined, in percentage points. This is more directly relevant to the contribution of the projector.
- `*_std`: sample standard deviations across stream seeds, in fractions, not percentage points. Seed streams are not necessarily independent image datasets. `batches.csv` contains correct counts, cumulative accuracy, oracle cosine and coverage, and projector diagnostics. `segments.csv` contains CIFAR corruption metrics or approximately 50k-image CCC windows (batch boundaries remain continuous). No artificial CCC segments or resets.

## 4. Tests and limitations

Executed `python selfcheck.py` with synthetic CPU data: verified 100/1000-class forward/backward adaptation, standalone/sidecar parity, fixed prototypes remain fixed, alpha-zero parity, strict CIFAR checkpoint name conversion using a synthetic state dict, reproducible split/disjoint smoke IDs and missing CCC shard detection. All Python files compiled successfully. Real checkpoint download, official generator, actual CIFAR/CCC streams, native upstream import/forward, and CUDA execution have not been run here. Run GPU smoke checks before large jobs. Source data and ImageNet licensing/access must be handled by you. Public checkpoint selection provenance needs independent verification. The LDC core is unchanged; baseline source loader, new dataset adapters, prefix evaluation, model choice and source sample count are new explicit design choices.

## Sources
- CIFAR-100-C: https://zenodo.org/records/3555552
- CIFAR-100 ResNet-18: https://huggingface.co/ivantv/cifar100-resnet18
- CCC generation and evaluation: https://github.com/oripress/CCC (NeurIPS 2023 RDumb paper)
- Native TTA implementations: https://github.com/mariodoebler/test-time-adaptation

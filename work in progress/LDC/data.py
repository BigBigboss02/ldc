"""Clean CIFAR-10 source data and the continual CIFAR-10-C stream."""

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2471, 0.2435, 0.2616)
NUM_CLASSES = 10
NUM_ORIGINAL_TEST_IMAGES = 10_000


def image_transform():
    """Convert RGB bytes to [0, 1] and apply the checkpoint's normalization."""
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def source_loader(data_directory, batch_size=256, workers=0):
    root = Path(data_directory)
    candidates = (root, root / "cifar10", root / "CIFAR-10", root / "cifar-10")
    root = next((p for p in candidates if (p / "cifar-10-batches-py").is_dir()), root)
    source = datasets.CIFAR10(root=str(root), train=True, download=True,
                              transform=image_transform())
    return DataLoader(source, batch_size=batch_size, shuffle=False, num_workers=workers)


def split_image_ids(protocol):
    """Reproduce the archived split for all corruptions and stream seeds."""
    rng = np.random.default_rng(protocol.split_seed)
    ids = rng.permutation(NUM_ORIGINAL_TEST_IMAGES)
    validation_end = protocol.validation_count
    oracle_end = validation_end + protocol.oracle_count
    if not 0 < validation_end <= oracle_end < len(ids):
        raise ValueError("Invalid validation/oracle split sizes.")
    return {
        "validation": ids[:validation_end],
        "oracle": ids[validation_end:oracle_end],
        "test": ids[oracle_end:],
    }


class CorruptedImages(Dataset):
    """One corruption/severity. Each worker memory-maps its input arrays."""

    def __init__(self, directory, corruption, severity, image_ids):
        if not 1 <= severity <= 5:
            raise ValueError("Severity must be between 1 and 5.")
        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        if self.image_ids.ndim != 1 or np.any((self.image_ids < 0) |
                                              (self.image_ids >= NUM_ORIGINAL_TEST_IMAGES)):
            raise ValueError("Expected original CIFAR-10 image IDs in [0, 10000).")
        self.image_path = Path(directory) / f"{corruption}.npy"
        self.label_path = Path(directory) / "labels.npy"
        self.offset = (severity - 1) * NUM_ORIGINAL_TEST_IMAGES
        self.transform = image_transform()
        self._open_arrays()

    def _open_arrays(self):
        self.images = np.load(self.image_path, mmap_mode="r", allow_pickle=False)
        self.labels = np.load(self.label_path, mmap_mode="r", allow_pickle=False)
        if self.images.shape != (50_000, 32, 32, 3) or self.images.dtype != np.uint8:
            raise ValueError(f"Expected 50000 RGB byte images in {self.image_path}.")
        if self.labels.shape not in ((10_000,), (50_000,)):
            raise ValueError(f"Unexpected label shape {self.labels.shape}.")

    def __getstate__(self):
        # Spawned DataLoader workers reopen the maps instead of copying 150 MB.
        state = vars(self).copy()
        del state["images"], state["labels"]
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        self._open_arrays()

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = int(self.image_ids[index])
        row = self.offset + image_id
        image = np.array(self.images[row], copy=True)
        label_index = row if len(self.labels) == 50_000 else image_id
        return self.transform(image), int(self.labels[label_index])


def stream_segments(directory, protocol, image_ids, stream_seed, workers=0):
    """One RNG per stream, one fresh permutation per segment in canonical order."""
    rng = np.random.default_rng(stream_seed)
    ids = np.asarray(image_ids)
    if protocol.image_cap is not None:
        ids = ids[:protocol.image_cap]
    for severity in protocol.severities:
        for corruption in protocol.corruptions:
            shuffled_ids = rng.permutation(ids)
            dataset = CorruptedImages(directory, corruption, severity, shuffled_ids)
            loader = DataLoader(dataset, batch_size=protocol.batch_size,
                                shuffle=False, num_workers=workers)
            yield corruption, severity, loader

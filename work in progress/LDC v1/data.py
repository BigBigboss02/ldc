"""CIFAR-10 source data and a deterministic, continual CIFAR-10-C stream."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# Use the exact normalization specified by the checkpoint authors.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2471, 0.2435, 0.2616)
NUM_CLASSES = 10
NUM_ORIGINAL_TEST_IMAGES = 10_000


def image_transform():
    # No random crop, flip, or resize at inference time.
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def source_loader(data_directory, batch_size, workers=0):
    """Only the clean, labelled training set is used to initialize prototypes."""
    dataset = datasets.CIFAR10(
        root=str(data_directory),
        train=True,
        download=True,
        transform=image_transform(),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=workers)


def split_image_ids(protocol):
    """All corruptions and severities reuse these exact disjoint ID splits."""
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
    """One corruption and severity, indexed by original image ID.

    Memory mapping avoids loading all 50,000 images into RAM.
    """
    def __init__(self, directory, corruption, severity, image_ids):
        if not 1 <= severity <= 5:
            raise ValueError("Severity must be between 1 and 5.")

        directory = Path(directory)
        self.images = np.load(directory / f"{corruption}.npy", mmap_mode="r")
        self.labels = np.load(directory / "labels.npy", mmap_mode="r")
        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        self.offset = (severity - 1) * NUM_ORIGINAL_TEST_IMAGES
        self.transform = image_transform()

        if self.images.shape != (50_000, 32, 32, 3):
            raise ValueError(f"Unexpected image shape: {self.images.shape}")
        if self.labels.shape not in ((10_000,), (50_000,)):
            raise ValueError(f"Unexpected label shape: {self.labels.shape}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = int(self.image_ids[index])
        row = self.offset + image_id
        image = np.array(self.images[row], copy=True)

        # Official files repeat labels for each severity. Also accept 10k labels.
        label_index = row if len(self.labels) == 50_000 else image_id
        label = int(self.labels[label_index])
        image = self.transform(image)
        return image, label


def stream_segments(directory, protocol, image_ids, stream_seed, workers=0):
    """Yield one DataLoader per domain; the model is never reset here.

    Use the canonical corruption order, with an independent deterministic
    image shuffle within each segment. All methods see identical ordering.
    """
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

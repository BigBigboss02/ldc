"""Fixed CIFAR-10-C evaluation protocol."""

from dataclasses import dataclass


CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
    "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)


@dataclass(frozen=True)
class Protocol:
    """Image identities are split once, before constructing any corrupted stream."""

    split_seed: int = 44
    validation_count: int = 500
    oracle_count: int = 0
    batch_size: int = 64
    corruptions: tuple[str, ...] = CORRUPTIONS
    severities: tuple[int, ...] = (5,)
    validation_stream_seed: int = 44
    test_stream_seeds: tuple[int, ...] = (101, 102, 103)
    image_cap: int | None = None
    profile: str = "full"

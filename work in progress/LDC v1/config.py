"""Experiment settings. Edit this file BEFORE running validation.

The final test reads the settings saved by validation, not this file's defaults.
"""
from dataclasses import dataclass, asdict, replace


CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
    "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)


@dataclass(frozen=True)
class Protocol:
    # Split by original CIFAR-10 test image ID, not by corrupted image row.
    split_seed: int = 44
    validation_count: int = 500

    # Optional disjoint diagnostic IDs, taken out of the test pool.
    # Set to 500 to compute target oracle class means at each domain boundary.
    oracle_count: int = 0

    batch_size: int = 64
    corruptions: tuple = CORRUPTIONS
    severities: tuple = (5,)
    validation_stream_seed: int = 44
    test_stream_seeds: tuple = (101, 102, 103)

    # None means use every image in the split, for each corruption/severity.
    # Only the smoke profile below uses a cap.
    image_cap: int | None = None
    profile: str = "full"


@dataclass(frozen=True)
class Hyperparameters:
    method: str
    encoder_lr: float = 0.0001
    temperature: float = 50.0
    encoder_steps: int = 1
    projector_lr: float = 0.0001
    projector_steps: int = 5
    projector_type: str = "linear"  # linear or residual_mlp
    update_parameters: str = "bn_affine"  # bn_affine or all
    diversity_weight: float = 0.0
    blend_weight: float = 0.0
    confidence_threshold: float = 0.8


METHODS = (
    "source_fc", "source_ncm", "linear_entropy", "fixed", "iterative",
    "anchored", "anchored_diversity", "anchored_blend",
)


def get_protocol(profile):
    """The smoke profile is only for verifying that the pipeline runs."""
    if profile == "full":
        return Protocol()
    if profile == "smoke":
        return Protocol(
            corruptions=CORRUPTIONS[:2],
            image_cap=64,
            test_stream_seeds=(101,),
            profile="smoke",
        )
    raise ValueError(f"Unknown profile: {profile}")


def candidate_configurations(method, profile):
    """Small, explicit search space. Each method is tuned independently.

    These are starting values, not claims of optimal hyperparameters.
    Add candidates here before validation to expand the search.
    """
    base = Hyperparameters(method=method)

    if method == "anchored_diversity":
        base = replace(base, diversity_weight=0.5)
    if method == "anchored_blend":
        base = replace(base, blend_weight=0.1)

    if profile == "smoke" or method in ("source_fc", "source_ncm"):
        return [base]

    if method == "linear_entropy":
        # The pretrained FC logits do not use NCM temperature.
        return [replace(base, encoder_lr=lr) for lr in (1e-5, 1e-4, 1e-3)]

    candidates = [
        base,
        replace(base, encoder_lr=1e-5),
        replace(base, encoder_lr=1e-3),
        replace(base, temperature=10.0),
        replace(base, temperature=100.0),
    ]

    if method in ("iterative", "anchored", "anchored_diversity", "anchored_blend"):
        candidates.append(replace(base, projector_lr=1e-3))
        candidates.append(replace(base, projector_steps=1))
        candidates.append(replace(base, projector_type="residual_mlp"))

    if method == "anchored_diversity":
        candidates.append(replace(base, diversity_weight=0.1))
        candidates.append(replace(base, diversity_weight=1.0))
    if method == "anchored_blend":
        candidates.append(replace(base, blend_weight=0.25))
        candidates.append(replace(base, confidence_threshold=0.9))

    return candidates

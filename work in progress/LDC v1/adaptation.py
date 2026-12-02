"""Core research methodology. No target labels enter this module.

One adaptation step: predict first (in runner.py), update the encoder using
unlabelled images, then optionally fit a projector and update prototypes.
"""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from model import FEATURE_DIMENSION


PROJECTOR_METHODS = {"iterative", "anchored", "anchored_diversity", "anchored_blend"}
FROZEN_METHODS = {"source_fc", "source_ncm"}
LINEAR_HEAD_METHODS = {"source_fc", "linear_entropy"}


def prototype_logits(features, prototypes, temperature):
    """Equation (8): negative squared Euclidean distance / temperature."""
    differences = features.unsqueeze(1) - prototypes.unsqueeze(0)
    squared_distances = differences.square().sum(dim=2)
    return -squared_distances / temperature


def entropy_loss(logits, diversity_weight=0.0):
    """Minimize sample entropy, optionally maximize marginal batch entropy."""
    log_probabilities = F.log_softmax(logits, dim=1)
    probabilities = log_probabilities.exp()

    sample_entropies = -(probabilities * log_probabilities).sum(dim=1)
    mean_sample_entropy = sample_entropies.mean()

    marginal = probabilities.mean(dim=0)
    marginal_entropy = -(marginal * marginal.clamp_min(1e-12).log()).sum()

    # Minimization of H(Y|X) - beta * H(Y) encourages confident but diverse
    # predictions. This assumption may be bad for class-imbalanced batches.
    loss = mean_sample_entropy - diversity_weight * marginal_entropy
    return loss


def configure_encoder(encoder, update_parameters):
    """Keep BN running statistics frozen; update only selected parameters.

    eval() does not disable gradient calculation. Keeping BN in eval mode
    isolates learned parameter drift from changing batch statistics.
    """
    encoder.eval()
    encoder.requires_grad_(False)

    if update_parameters == "all":
        encoder.requires_grad_(True)
    elif update_parameters == "bn_affine":
        for layer in encoder.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.weight.requires_grad_(True)
                layer.bias.requires_grad_(True)
    else:
        raise ValueError(f"Unknown encoder parameter selection: {update_parameters}")

    return [parameter for parameter in encoder.parameters() if parameter.requires_grad]


class ResidualProjector(nn.Module):
    """An MLP with an exact identity map at initialization: p(x) = x + MLP(x)."""
    def __init__(self, dimension):
        super().__init__()
        self.hidden = nn.Linear(dimension, dimension)
        self.output = nn.Linear(dimension, dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        hidden = F.relu(self.hidden(features))
        return features + self.output(hidden)


def make_projector(projector_type, device):
    if projector_type == "linear":
        projector = nn.Linear(FEATURE_DIMENSION, FEATURE_DIMENSION)
        nn.init.eye_(projector.weight)
        nn.init.zeros_(projector.bias)
    elif projector_type == "residual_mlp":
        projector = ResidualProjector(FEATURE_DIMENSION)
    else:
        raise ValueError(f"Unknown projector type: {projector_type}")
    return projector.to(device)


def fit_projector(projector, optimizer, old_features, new_features, steps):
    """Equation (6): average of squared L2 errors across samples.

    Both encoder feature tensors are detached. Only the projector is trained.
    """
    for _ in range(steps):
        projected_features = projector(old_features)
        squared_errors = (projected_features - new_features).square().sum(dim=1)
        loss = squared_errors.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_errors = (projector(old_features) - new_features).square().sum(dim=1)
        return final_errors.mean().item()


@torch.no_grad()
def blend_with_confident_means(prototypes, features, temperature, weight, threshold):
    """Adam's suggested class-specific correction, using only pseudo-labels.

    A fixed convex blend is a simple approximation, not a fitted Gaussian
    posterior. A class with no confident examples retains its projection.
    """
    logits = prototype_logits(features, prototypes, temperature)
    probabilities = logits.softmax(dim=1)
    confidence, predicted_class = probabilities.max(dim=1)
    result = prototypes.clone()

    for class_id in range(len(prototypes)):
        mask = (predicted_class == class_id) & (confidence >= threshold)
        if mask.any():
            target_mean = features[mask].mean(dim=0)
            result[class_id] = (1.0 - weight) * prototypes[class_id] + weight * target_mean

    return result


class AdaptationModel:
    """One fresh model instance for one candidate or final stream."""
    def __init__(self, encoder, classifier, prototypes, settings, device):
        self.encoder = encoder
        self.classifier = classifier
        self.initial_prototypes = prototypes.detach().clone()
        self.prototypes = prototypes.detach().clone()
        self.settings = settings
        self.device = device
        self.method = settings.method

        self.source_encoder = None
        self.projector = None
        self.projector_optimizer = None
        self.encoder_optimizer = None

        if self.method in FROZEN_METHODS:
            self.encoder.requires_grad_(False)
            return

        # Anchored variants retain an immutable copy of f_theta0.
        if self.method.startswith("anchored"):
            self.source_encoder = deepcopy(encoder)
            self.source_encoder.requires_grad_(False)
            self.source_encoder.eval()
            self.initialize_projector()

        parameters = configure_encoder(encoder, settings.update_parameters)
        self.encoder_optimizer = torch.optim.Adam(parameters, lr=settings.encoder_lr)

    def initialize_projector(self):
        self.projector = make_projector(self.settings.projector_type, self.device)
        self.projector_optimizer = torch.optim.Adam(
            self.projector.parameters(), lr=self.settings.projector_lr,
        )

    def logits_from_features(self, features):
        if self.method in LINEAR_HEAD_METHODS:
            return self.classifier(features)
        return prototype_logits(features, self.prototypes, self.settings.temperature)

    @torch.no_grad()
    def predict(self, images):
        """Predictions from the state BEFORE adapting to these images."""
        features = self.encoder(images)
        logits = self.logits_from_features(features)
        return logits.argmax(dim=1)

    def update_encoder(self, images):
        """Equation (13): prototypes stay fixed during entropy minimization."""
        for _ in range(self.settings.encoder_steps):
            features = self.encoder(images)
            logits = self.logits_from_features(features)
            loss = entropy_loss(logits, self.settings.diversity_weight)

            self.encoder_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.encoder_optimizer.step()

        return loss.item()

    def adapt(self, images):
        """Update using ONLY images, never the corresponding true labels."""
        if self.method in FROZEN_METHODS:
            return None, None

        previous_features = None
        if self.method == "iterative":
            with torch.no_grad():
                previous_features = self.encoder(images)

        if self.source_encoder is not None:
            with torch.no_grad():
                previous_features = self.source_encoder(images)

        loss = self.update_encoder(images)
        if self.method not in PROJECTOR_METHODS:
            return loss, None

        with torch.no_grad():
            updated_features = self.encoder(images)

        if self.method == "iterative":
            # Fresh identity initialization every step: the map is local.
            self.initialize_projector()
            base_prototypes = self.prototypes
        else:
            # Warm-start the same map, always mapping source space to current space.
            base_prototypes = self.initial_prototypes

        projector_error = fit_projector(
            self.projector, self.projector_optimizer, previous_features,
            updated_features, self.settings.projector_steps,
        )

        with torch.no_grad():
            self.prototypes = self.projector(base_prototypes).detach()

            if self.method == "anchored_blend":
                self.prototypes = blend_with_confident_means(
                    self.prototypes, updated_features, self.settings.temperature,
                    self.settings.blend_weight, self.settings.confidence_threshold,
                )

        if not torch.isfinite(self.prototypes).all():
            raise FloatingPointError("Non-finite prototypes. Try smaller learning rates.")

        return loss, projector_error

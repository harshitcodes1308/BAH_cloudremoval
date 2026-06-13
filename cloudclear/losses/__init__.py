"""Loss functions for cloud removal training."""
from .spectral import spectral_angle_mapper_loss
from .adversarial import hinge_generator_loss, hinge_discriminator_loss

__all__ = [
    "spectral_angle_mapper_loss",
    "hinge_generator_loss",
    "hinge_discriminator_loss",
]

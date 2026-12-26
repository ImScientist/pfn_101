"""Binomial prior with a constant success probability per dataset, for training a `BetaBinomialTransformerModel`.

`get_batch` / `DataLoader` sample datasets of counts `(k, n)`:
    1. success probabilities, one per dataset (`sample_constant_p`):
           base_rate = sigmoid(offset),  p ~ Beta(concentration * base_rate, concentration * (1 - base_rate))
    2. counts, for every point (`sample_counts`):
           n ~ log-uniform on {min_total_count, ..., max_total_count},  k ~ Binomial(n, p)

`offset` and `concentration` are fixed numbers or distributions (one value per dataset). The offset sets the base rate
(-4.6 -> 1%, -3.9 -> 2%, 0 -> 50%), the concentration how closely p follows it. The inputs x carry no information.

For a fixed offset and concentration, i.e. `p ~ Beta(a, b)` with known a and b, the exact posterior predictive is
`BetaBinomial(n, a + sum(k_i), b + sum(n_i - k_i))` (sums over the context points). With random hyperparameters it is
a mixture of such distributions over the hyperparameters.

Step 2 works for any p of shape (seq_len, batch_size), so other priors only have to replace step 1.
"""
import math
from typing import Self

import torch
from pydantic import model_validator

from src.config import Distribution, Hyperparameter, _bounds, _Config
from src.prior import sample_hyperparameters
from src.utils import default_device, make_dataloader_class


class ConstantPHyperparameters(_Config):
    """Hyperparameters of the constant-p prior. Each is a fixed number or a `Distribution`."""
    # logit of the base rate; default: base rates between 1% and 50%
    offset: Hyperparameter = Distribution(dist='uniform', low=-4.6, high=0.)
    # certainty of p given the base rate m: std(p) = sqrt(m (1 - m) / (concentration + 1)); must be > 0
    concentration: Hyperparameter = 100.

    @model_validator(mode='after')
    def _check(self) -> Self:
        if _bounds(self.concentration)[0] <= 0:
            raise ValueError('concentration must be > 0')
        return self


def sample_constant_p(batch_size, seq_len, hyperparameters: ConstantPHyperparameters, device=None):
    """Draw one success probability per dataset.

    :return: p, shape (seq_len, batch_size), constant along the sequence
    """
    hp = sample_hyperparameters(hyperparameters, batch_size, device=device)
    a = hp['concentration'] * torch.sigmoid(hp['offset'])
    b = hp['concentration'] * torch.sigmoid(-hp['offset'])
    p = torch.distributions.Beta(a, b).sample()
    return p.expand(seq_len, batch_size)


def sample_counts(p, min_total_count=1, max_total_count=10_000):
    """Draw `n` (log-uniform integers, independent of p) and `k ~ Binomial(n, p)` for every point.

    :param p: success probabilities, any shape
    :return: float tensor `(k, n)` of shape (*p.shape, 2), the observation layout of `BetaBinomialTransformerModel`
    """
    if not 1 <= min_total_count <= max_total_count:
        raise ValueError(f'required: 1 <= min_total_count <= max_total_count, got {min_total_count}, {max_total_count}')
    # Rounding down values in [min, max + 1) gives P(n) proportional to log((n + 1) / n) for every integer n.
    log_low, log_high = math.log(min_total_count), math.log(max_total_count + 1)
    n = torch.exp(log_low + (log_high - log_low) * torch.rand_like(p)).floor()
    n = n.clamp(min_total_count, max_total_count)  # round-off at the boundaries
    k = torch.binomial(n, p)
    return torch.stack([k, n], dim=-1)


@torch.no_grad()
def get_batch(
        batch_size,
        seq_len: int,
        num_features: int,
        device: str | torch.device | None = None,
        hyperparameters: ConstantPHyperparameters | dict | None = None,
        min_total_count: int = 1,
        max_total_count: int = 10_000
):
    """Sample `batch_size` datasets from the constant-p prior (see the module docstring).

    :param device: device for sampling; `None` = `default_device` (CUDA, MPS, then CPU)
    :param hyperparameters: `ConstantPHyperparameters`, or a dict validated into one (missing keys take the defaults,
        unknown keys and invalid values raise); `None` = all defaults
    :return: x (uniform in [0, 1], independent of the counts): (seq_len, batch_size, num_features),
        y and target_y (identical), the counts `(k, n)`: (seq_len, batch_size, 2)
    """
    if device is None:
        device = default_device
    if not isinstance(hyperparameters, ConstantPHyperparameters):
        hyperparameters = ConstantPHyperparameters.model_validate(hyperparameters or {})

    x = torch.rand(seq_len, batch_size, num_features, device=device)
    p = sample_constant_p(batch_size, seq_len, hyperparameters, device=device)
    y = sample_counts(p, min_total_count, max_total_count)
    return x, y, y


DataLoader = make_dataloader_class(get_batch)

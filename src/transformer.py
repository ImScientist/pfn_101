"""PFN Transformer model.

Copied from `transformer.py` of github.com/automl/TransformersCanDoBayesianInference (Apache-2.0) and modified.
The legacy `fuse_x_y` option was removed: the input is always an
`(x, y)` tuple and `single_eval_pos` is always required. Removing that option also removed
the code paths for `single_eval_pos=None` (causal mask, interleaved x/y tokens). They could
not be reached anyway. There is no positional encoding: the model must not depend on the order of the
context points (all tokens are treated as a set; the attention mask alone separates context and queries).
"""
import math

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

from .utils import SeqBN


class BaseTransformerModel(nn.Module):
    """PFN Transformer backbone shared by all output heads.

    Encodes the `(x, y)` context and the `x` queries, runs the transformer and decodes the query positions
    into `n_out` raw values each. Subclasses define how these values are turned into a prediction and
    which loss is used:

    - `postprocess(output)`: maps the raw decoder output `(num_queries, batch_size, n_out)` to the
      model prediction returned by `forward`
    - attribute `criterion`: loss module matching that prediction
    - `preprocess_y(y)` (optional): maps the observations to the input features of `y_encoder`; default: scalar y

    :param n_out: number of raw outputs of the decoder (MLP `ninp -> nhid -> n_out`) per query point
    """

    def __init__(
            self,
            encoder, ninp, nhead, nhid, nlayers, n_out,
            dropout=0.0,
            y_encoder=None,
            input_normalization=False
    ):
        super().__init__()
        self.model_type = 'Transformer'
        encoder_layers = TransformerEncoderLayer(ninp, nhead, nhid, dropout, activation='gelu')
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        self.ninp = ninp
        self.n_out = n_out
        self.encoder = encoder
        self.y_encoder = y_encoder
        self.decoder = nn.Sequential(nn.Linear(ninp, nhid), nn.GELU(), nn.Linear(nhid, n_out))
        self.input_norm = SeqBN(ninp) if input_normalization else None
        self.criterion = None  # set by subclasses

        self.init_weights()

    def postprocess(self, output):
        """Map the raw decoder output (num_queries, batch_size, n_out) to the model prediction."""
        raise NotImplementedError

    def preprocess_y(self, y):
        """Map the observations y (seq_len, batch_size) to the features (seq_len, batch_size, 1) of `y_encoder`.

        Also called on the ignored y values at query and padded positions (e.g. 0), where it must be finite."""
        return y.unsqueeze(-1)

    @staticmethod
    def context_attention_mask(seq_len, num_queries):
        """Attention mask: every position attends to all training (context) positions and to itself;
        query positions do not attend to each other. 0 = allowed, -inf = masked."""
        num_context = seq_len - num_queries
        mask = torch.zeros(seq_len, seq_len) == 0
        mask[:, num_context:].zero_()
        mask |= torch.eye(seq_len) == 1
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    @staticmethod
    def add_padding_to_mask(src_mask, src_key_padding_mask, nhead):
        """Combine the shared attention mask with a per-sample padding mask.

        No token attends to a padded token, so every real token's output equals the one of the same dataset
        without padding. Padded tokens may still attend to themselves; this keeps every attention row
        finite (a fully masked row gives NaN, and NaN values leak into other rows even with weight 0).

        :param src_mask: float mask (seq_len, seq_len), 0 = allowed, -inf = masked
        :param src_key_padding_mask: bool (batch_size, seq_len), True = padding
        :param nhead: number of attention heads
        :return: float mask (batch_size * nhead, seq_len, seq_len), the layout expected by `nn.TransformerEncoder`
        """
        batch_size, seq_len = src_key_padding_mask.shape
        mask = src_mask.expand(batch_size, seq_len, seq_len).masked_fill(
            src_key_padding_mask[:, None, :], float('-inf'))
        mask.diagonal(dim1=1, dim2=2).masked_fill_(src_key_padding_mask, 0.)
        return mask.repeat_interleave(nhead, dim=0)

    def init_weights(self):
        # Zero the residual-branch outputs so every encoder layer starts as the identity.
        for layer in self.transformer_encoder.layers:
            nn.init.zeros_(layer.linear2.weight)
            nn.init.zeros_(layer.linear2.bias)
            nn.init.zeros_(layer.self_attn.out_proj.weight)
            nn.init.zeros_(layer.self_attn.out_proj.bias)

    def forward(self, src, src_mask=None, single_eval_pos=None, src_key_padding_mask=None):
        """
        :param src: tuple `(x, y)` with x: (seq_len, batch_size, num_features), y: (seq_len, batch_size)
            (or the shape expected by `preprocess_y` of the subclass)
        :param src_mask: optional attention mask (seq_len, seq_len); defaults to `context_attention_mask`
        :param single_eval_pos: number of training (context) positions; positions from here on are queries
        :param src_key_padding_mask: optional bool (batch_size, seq_len), True = padded position. Lets datasets
            with different numbers of context / query points share a batch (see `add_padding_to_mask`).
            Padded inputs must be finite (e.g. 0); outputs at padded query positions are meaningless.
            With `input_normalization` use eval mode, otherwise padding enters the batch-norm statistics.
        :return: `self.postprocess(output)` of the decoder output at the query positions,
            output shape: (seq_len - single_eval_pos, batch_size, n_out)
        """
        assert single_eval_pos is not None, 'single_eval_pos is required.'
        assert isinstance(src, tuple), 'src must be a tuple (x, y).'
        x_src, y_src = src
        dtype = x_src.dtype

        if src_mask is None:
            src_mask = self.context_attention_mask(len(x_src), len(x_src) - single_eval_pos).to(x_src.device)

        if src_key_padding_mask is not None:
            assert src_key_padding_mask.dtype == torch.bool, 'src_key_padding_mask must be a bool tensor.'
            assert src_key_padding_mask.shape == x_src.shape[1::-1], \
                f'src_key_padding_mask must have shape (batch_size, seq_len) = {tuple(x_src.shape[1::-1])}.'
            nhead = self.transformer_encoder.layers[0].self_attn.num_heads
            src_mask = self.add_padding_to_mask(src_mask, src_key_padding_mask.to(src_mask.device), nhead)

        x_src = self.encoder(x_src)
        y_src = self.y_encoder(self.preprocess_y(y_src))
        train_x = x_src[:single_eval_pos] + y_src[:single_eval_pos]
        src = torch.cat([train_x, x_src[single_eval_pos:]], 0)

        if self.input_norm is not None:
            src = self.input_norm(src)

        output = self.transformer_encoder(src, src_mask)
        # The (small) decoder and `postprocess` run in the input dtype even under autocast: bf16 has ~3 significant
        # digits, too few for the predicted mean (compare with noise std down to 0.01) and for `min_var`.
        with torch.autocast(device_type=output.device.type, enabled=False):
            output = self.decoder(output[single_eval_pos:].to(dtype))
            return self.postprocess(output)


class GaussianTransformerModel(BaseTransformerModel):
    """PFN predicting a Gaussian `N(mean, var)` for every query point.

    The decoder produces two raw values per query point: the mean and an unconstrained value that is
    mapped to the variance via `softplus(raw) + min_var` (smooth, positive, ~0.69 at init).

    :param min_var: lower bound added to the predicted variance for numerical stability
    Other parameters: see `BaseTransformerModel` (`n_out` is fixed to 2).

    Attribute `criterion`: `nn.GaussianNLLLoss(reduction='none', full=True)`, called as
    `criterion(mean, target, var=var)`.
    """

    def __init__(self, encoder, ninp, nhead, nhid, nlayers, min_var=1e-6, **kwargs):
        super().__init__(encoder, ninp, nhead, nhid, nlayers, n_out=2, **kwargs)
        self.min_var = min_var
        # Loss matching the predicted Gaussian; per-element losses, incl. the constant term.
        self.criterion = nn.GaussianNLLLoss(reduction='none', full=True)

    def postprocess(self, output):
        """:return: `(mean, var)`, each of shape (num_queries, batch_size)"""
        mean = output[..., 0]
        var = nn.functional.softplus(output[..., 1]) + self.min_var
        return mean, var


class BetaBinomialNLLLoss(nn.Module):
    """Negative log-likelihood of a Beta-Binomial distribution (no reduction).

    `k ~ BetaBinomial(n, alpha, beta)`, i.e. `p ~ Beta(alpha, beta)`, `k ~ Binomial(n, p)`:

        log P(k) = log C(n, k) + lbeta(k + alpha, n - k + beta) - lbeta(alpha, beta)

    with `lbeta(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b)`.
    Called as `criterion(alpha, beta, target, total_count)`; all arguments broadcast against each other,
    `target` (k) and `total_count` (n) may be float tensors holding integer values with `0 <= k <= n`.

    Computed and returned in float64: for large `alpha + beta` the `lgamma` terms are large and nearly cancel, which
    loses too many digits in float32. Gradients are converted back to the dtype of `alpha` and `beta` by autograd.
    Not supported on MPS (no float64).
    """

    @staticmethod
    def _lbeta(a, b):
        return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)

    def forward(self, alpha, beta, target, total_count):
        alpha, beta = alpha.double(), beta.double()
        k = torch.as_tensor(target, dtype=alpha.dtype, device=alpha.device)
        n = torch.as_tensor(total_count, dtype=alpha.dtype, device=alpha.device)
        log_binom = torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
        log_prob = log_binom + self._lbeta(k + alpha, n - k + beta) - self._lbeta(alpha, beta)
        return -log_prob


class BetaBinomialTransformerModel(BaseTransformerModel):
    """PFN predicting a Beta-Binomial distribution `BetaBinomial(n, alpha, beta)` for every query point.

    The decoder produces two raw values per query point: `logit(p)` of the mean success probability
    `p = alpha / (alpha + beta)` and `log(v)` of the total concentration `v = alpha + beta` (the certainty about p),
    mapped to `alpha = v * p + min_concentration`, `beta = v * (1 - p) + min_concentration`.
    `log(v)` is clamped to [-5, 15] (v in about [0.007, 3.3e6]): `exp` cannot overflow, and v stays finite for purely
    binomial data, where the loss favours v -> infinity. Outside these bounds the gradient w.r.t. `log(v)` is 0.
    The number of trials `n` is not predicted; it is passed to the loss together with the target.

    The observations y passed to `forward` are raw counts of shape (seq_len, batch_size, 2) with `y[..., 0] = k` and
    `y[..., 1] = n` (1 <= n, 0 <= k <= n for context points; remove points with n = 0 beforehand). `preprocess_y` turns
    them into 2 features, so `y_encoder` must accept 2 inputs, e.g. `nn.Linear(2, ninp)`.

    :param min_concentration: lower bound added to alpha and beta for numerical stability
    Other parameters: see `BaseTransformerModel` (`n_out` is fixed to 2).

    Attribute `criterion`: `BetaBinomialNLLLoss()`, called as `criterion(alpha, beta, target, total_count)`.
    """

    LOG_N_SCALE = math.log(10_000)  # n in [1, 10000] -> log(n) / LOG_N_SCALE in [0, 1]

    def __init__(self, encoder, ninp, nhead, nhid, nlayers, min_concentration=1e-6, **kwargs):
        super().__init__(encoder, ninp, nhead, nhid, nlayers, n_out=2, **kwargs)
        self.min_concentration = min_concentration
        self.criterion = BetaBinomialNLLLoss()

    def preprocess_y(self, y):
        """:param y: counts `(k, n)`, shape (seq_len, batch_size, 2)
        :return: `(log((k + 0.5) / (n - k + 0.5)), log(n) / LOG_N_SCALE)`, shape (seq_len, batch_size, 2)

        The first feature is the smoothed empirical logit of the success rate (finite for k = 0 and k = n)."""
        assert y.ndim == 3 and y.shape[-1] == 2, \
            f'y must hold the counts (k, n), shape (seq_len, batch_size, 2), got {tuple(y.shape)}.'
        k, n = y.unbind(-1)
        logit_rate = torch.log((k + .5) / (n - k + .5))
        log_n = torch.log(n.clamp(min=1)) / self.LOG_N_SCALE  # clamp: k = n = 0 at query / padded positions
        return torch.stack([logit_rate, log_n], dim=-1)

    def postprocess(self, output):
        """:return: `(alpha, beta)`, each of shape (num_queries, batch_size)"""
        logit_p = output[..., 0]
        v = torch.exp(output[..., 1].clamp(-5., 15.))
        alpha = v * torch.sigmoid(logit_p) + self.min_concentration
        beta = v * torch.sigmoid(-logit_p) + self.min_concentration  # more accurate than 1 - p for p close to 1
        return alpha, beta

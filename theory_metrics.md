# Metrics of `gaussian_metrics`

`gaussian_metrics` (in `src/gp_benchmark.py`) compares two Gaussian predictive distributions for every query point:
the one predicted by the PFN and the exact GP posterior predictive (see `theory_gp_posterior.md`). It also scores both
against the true value $y$. This file explains each metric, how the metrics relate to each other and how to read them.

## Notation

Take one query point $i$, which is one pair (dataset, query position $j \ge n$) for a context size $n$. Its two
predictive distributions are

$$
P_i = \mathcal{N}\!\left(\mu^{P}_i,\; v^{P}_i\right) \quad (\texttt{mean_pfn},\ \texttt{var_pfn}),
\qquad
G_i = \mathcal{N}\!\left(\mu^{G}_i,\; v^{G}_i\right) \quad (\texttt{mean_gp},\ \texttt{var_gp}),
$$

and $y_i$ is the true value stored in the benchmark. All inputs have shape `(num_datasets, seq_len - n)`. Every metric
is a mean over all $N = \texttt{num_datasets} \cdot (\text{seq_len} - n)$ entries:

$$
\langle a \rangle = \frac{1}{N} \sum_{i=1}^{N} a_i .
$$

Two quantities come up repeatedly below:

$$
z_i = \frac{\mu^{P}_i - \mu^{G}_i}{\sqrt{v^{G}_i}} \quad \text{(mean error in GP standard deviations)},
\qquad
\rho_i = \frac{v^{P}_i}{v^{G}_i} \quad \text{(variance ratio)} .
$$

All logarithms are natural, so the KL and NLL values are in nats.

## `nll_pfn` and `nll_gp`: negative log-likelihood

The NLL of $y_i$ under a Gaussian $\mathcal{N}(\mu, v)$ is

$$
\mathrm{NLL}(y \mid \mu, v) = -\log \mathcal{N}(y \mid \mu, v)
= \frac{1}{2}\left[\log v + \frac{(y - \mu)^2}{v} + \log 2\pi\right] .
$$

The code computes it for both distributions:

$$
\texttt{nll_pfn} = \left\langle \mathrm{NLL}\!\left(y_i \mid \mu^{P}_i, v^{P}_i\right) \right\rangle,
\qquad
\texttt{nll_gp} = \left\langle \mathrm{NLL}\!\left(y_i \mid \mu^{G}_i, v^{G}_i\right) \right\rangle .
$$

- `nll_pfn` is the PFN's training loss on these data. `src/train.py` uses `nn.GaussianNLLLoss(full=True)`, which is the
  same formula including the $\log 2\pi$ term.
- `nll_gp` is the Bayes-optimal value: no predictor that has access only to the context can have a lower expected NLL
  for these data. That holds because the benchmark's $y$ really were sampled from that GP.
- The NLL depends on the scale of $y$. If $y$ is multiplied by $c$, the NLL shifts by $\log c$. NLL values are therefore
  comparable between models on the same subset, but not between subsets. For example, a nearly noise-free subset can
  have a negative NLL: with $v = 10^{-4}$ and a typical squared residual $(y - \mu)^2 \approx v$,

$$
\mathrm{NLL} \approx \tfrac{1}{2}\left(\log 10^{-4} + 1 + \log 2\pi\right) \approx -3.2 .
$$

## `nll_gap`

$$
\texttt{nll_gap} = \texttt{nll_pfn} - \texttt{nll_gp}
= \left\langle \mathrm{NLL}\!\left(y_i \mid \mu^{P}_i, v^{P}_i\right) - \mathrm{NLL}\!\left(y_i \mid \mu^{G}_i, v^{G}_i\right) \right\rangle .
$$

This is how much worse the PFN's loss is than the best possible loss. It is an estimate of the KL divergence below,
computed from samples: if $y_i \sim G_i$, then

$$
\mathbb{E}_{y_i \sim G_i}\!\left[\mathrm{NLL}\!\left(y_i \mid \mu^{P}_i, v^{P}_i\right)\right]
= \frac{1}{2}\left[\log 2\pi v^{P}_i + \frac{v^{G}_i + \left(\mu^{G}_i - \mu^{P}_i\right)^2}{v^{P}_i}\right],
$$

$$
\mathbb{E}_{y_i \sim G_i}\!\left[\mathrm{NLL}\!\left(y_i \mid \mu^{G}_i, v^{G}_i\right)\right]
= \frac{1}{2}\left[\log 2\pi v^{G}_i + 1\right] = H(G_i) \quad \text{(the entropy of } G_i\text{)} .
$$

Their difference is exactly $\mathrm{KL}(G_i \,\|\, P_i)$, so

$$
\mathbb{E}\left[\texttt{nll_gap}\right] = \texttt{kl} .
$$

The two metrics carry the same information. `nll_gap` has sampling noise from the particular $y$ values, which matters
most for small benchmarks. `kl` averages that noise out analytically. A large difference between `nll_gap` and `kl`
means the number of datasets is too small for the noise to average out.

## `kl`: KL divergence (the main metric)

For two univariate Gaussians,

$$
\mathrm{KL}(G_i \,\|\, P_i)
= \int G_i(y)\, \log \frac{G_i(y)}{P_i(y)}\, dy
= \frac{1}{2}\left[\log \frac{v^{P}_i}{v^{G}_i} + \frac{v^{G}_i + \left(\mu^{G}_i - \mu^{P}_i\right)^2}{v^{P}_i} - 1\right],
$$

and the code reports $\texttt{kl} = \langle \mathrm{KL}(G_i \,\|\, P_i) \rangle$.

**Splitting it into a variance part and a mean part.** Substitute $\rho_i$ and $z_i$:

$$
\mathrm{KL}(G_i \,\|\, P_i)
= \underbrace{\frac{1}{2}\left[\log \rho_i + \frac{1}{\rho_i} - 1\right]}_{\text{wrong variance}}
\; + \; \underbrace{\frac{z_i^2}{2\rho_i}}_{\text{wrong mean}} .
$$

- Both parts are $\ge 0$, and $\mathrm{KL} = 0$ exactly when $\rho_i = 1$ and $z_i = 0$.
- The mean part is measured in units of the PFN's own variance. The same mean error costs less when the PFN is more
  uncertain.
- The variance part is not symmetric in $\rho$. With $g(\rho) = \frac{1}{2}(\log\rho + 1/\rho - 1)$:
  - **Overconfident**, $\rho \to 0$: $g(\rho) \approx \frac{1}{2\rho}$ grows like $1/\rho$.
  - **Too uncertain**, $\rho \to \infty$: $g(\rho) \approx \frac{1}{2}\log\rho$ grows only logarithmically.

  For example, $g(1/4) \approx 0.81$ but $g(4) \approx 0.32$. Predicting a variance that is too small by a factor of
  4 costs about 2.5 times as much as predicting one that is too large by the same factor. Overconfident errors also
  multiply the mean part by $1/\rho$.

**Why this direction, $\mathrm{KL}(G \,\|\, P)$?** The expectation is taken under the exact GP, which is the
distribution the data come from. This is the direction the NLL training objective minimises, as shown in the
`nll_gap` section. It is also well defined at every point, and it is invariant under affine transformations
$y \mapsto a y + b$ (with $a \neq 0$) applied to both distributions. That makes `kl` comparable across subsets, unlike
the NLL.

## `mean_z`: error of the predicted mean

$$
\texttt{mean_z} = \sqrt{\left\langle z_i^2 \right\rangle}
= \sqrt{\left\langle \frac{\left(\mu^{P}_i - \mu^{G}_i\right)^2}{v^{G}_i} \right\rangle} .
$$

This is the root mean square of the mean error, measured in units of the exact posterior standard deviation.

- $0$ means the means are identical.
- $\approx 1$ means the PFN's mean is typically off by as much as the true posterior uncertainty. That error is as large
  as the irreducible uncertainty of the prediction, so it is a bad result.
- It is the square root of the mean of $z_i^2$, not the mean of $|z_i|$. A few large errors therefore dominate it.
- Dividing by $v^{G}$ makes it scale-free. It also makes errors count for more where the GP is confident, such as near
  context points or in low-noise subsets.

It ignores the PFN's own variance. That is the difference from the mean part of the KL, which divides by
$v^{P}_i$ instead.

## `log_var_ratio`: calibration of the predicted variance

$$
\texttt{log_var_ratio} = \left\langle \log \rho_i \right\rangle
= \left\langle \log \frac{v^{P}_i}{v^{G}_i} \right\rangle .
$$

- $> 0$: the PFN is too uncertain on average. For example, $\log 2 \approx 0.69$ means its variances are about twice
  too large.
- $< 0$: the PFN is overconfident.
- $= 0$: the variances are right on average.

This is a signed mean, so errors in opposite directions cancel. A PFN that is too uncertain in some places and
overconfident in others can still score $\approx 0$. `kl` catches that case, because both directions increase it.
$e^{\texttt{log_var_ratio}}$ is the geometric mean of the variance ratio.

## How the metrics are averaged

1. `gaussian_metrics`: a flat mean over all datasets and query points, for one subset and one context size $n$.
2. `evaluate`, `'mean'`: an unweighted mean over context sizes. Every $n$ counts the same, even though small $n$ has
   more query points. For `mean_z` this is a mean of per-$n$ RMS values, not one RMS over all points.
3. `summarize`: an unweighted mean over subsets.

## What to expect

- **A perfect PFN for one subset**, trained on exactly its fixed hyperparameters:
  $\texttt{kl} = 0$, $\mathbb{E}[\texttt{nll_gap}] = 0$, $\texttt{mean_z} = 0$ and
  $\texttt{log_var_ratio} = 0$.
- **A PFN trained with a hyperprior** approximates the posterior predictive averaged over the hyperprior. That is wider
  than $G_i$, which uses the true hyperparameters. Expect $\texttt{kl} > 0$ and $\texttt{log_var_ratio} > 0$, most
  clearly at small $n$. At $n = 0$, $P$ should be the hyperprior's prior predictive. Compare these numbers between
  models rather than against 0.
- **Checking the benchmark itself:** because $y_i \sim G_i$, the standardised residuals satisfy
  $\mathbb{E}\!\left[(y_i - \mu^{G}_i)^2 / v^{G}_i\right] = 1$, and so

$$
\texttt{nll_gp} \approx \frac{1}{2}\left(1 + \log 2\pi\right) + \frac{1}{2}\left\langle \log v^{G}_i \right\rangle .
$$

  A clear deviation from this would point to a bug in `prior_covariance` or `gp_posterior`.

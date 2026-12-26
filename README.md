# Training a Prior-Fitted Network (PFN) on a Gaussian-process prior

In this project we train a transformer to do **approximate Bayesian inference for regression in a single forward
pass**. The approach comes from *Transformers Can Do Bayesian Inference* (Müller et al., ICLR 2022,
[arXiv:2112.10510](https://arxiv.org/abs/2112.10510)). The code started as a minimal, refactored subset of the
paper's code ([automl/TransformersCanDoBayesianInference](https://github.com/automl/TransformersCanDoBayesianInference),
Apache-2.0), restricted to 1D regression with Gaussian-process priors and a Gaussian output. See
"Origin, license and citation" at the end.

## Table of contents

- [Quickstart](#quickstart)
- [Create a benchmark dataset](#create-a-benchmark-dataset)
- [Hyperparameter tuning with Optuna](#hyperparameter-tuning-with-optuna)
- [Configuration](#configuration)
    - [Sections](#sections)
    - [GP hyperparameters](#gp-hyperparameters-priorhyperparameters)
- [Origin, license and citation](#origin-license-and-citation)

## Quickstart

One can train a PFN by using data generated from a Gaussian process with fixed kernel parameters. All available settings
can be modified from a config file, like `configs/linear_gp.yaml` or `configs/gp_hyperprior.yaml` and, optionally be
overwritten with command line
arguments as demonstrated in the example below where the training epochs were changed from 50 to 20:

```shell
docker buildx build --platform linux/amd64 -t pfn-train .

docker run --rm --gpus all \
    -v "$PWD/configs:/app/configs:ro" \
    -v "$PWD/outputs:/app/outputs" \
    pfn-train src.train \
      --config configs/linear_gp.yaml training.epochs=20 training.batch_size=500 training.amp=false \
      --output_dir outputs/test_run
```

The file `configs/linear_gp.yaml` is used to generate training data from a Gaussian process with fixed kernel. On the
other hand, the `configs/gp_hyperprior.yaml` generates training data from a Gaussian process whose parameters vary from
sample to sample within a predefined range.

To see the relevant training metrics through TensorBoard, execute:

```shell
tensorboard --logdir outputs                        # all runs; open http://localhost:6006
tensorboard --logdir outputs/test_run/tensorboard   # a single run
```

To run a Jupyter Notebook, execute:

```shell
mkdir -p notebooks

docker run --rm -it --gpus all \
    -v "$PWD/configs:/app/configs:ro" \
    -v "$PWD/outputs:/app/outputs" \
    -v "$PWD/notebooks:/app/notebooks" \
    -v "$PWD/src:/app/src:ro" \
    -e PYTHONPATH=/app \
    -p 8888:8888 \
    --entrypoint jupyter \
    pfn-train notebook --ip=0.0.0.0 --port=8888 --no-browser --notebook-dir=/app
```

To resume a training after an interruption execute:

```shell
docker run --rm --gpus all \
    -v "$PWD/configs:/app/configs:ro" \
    -v "$PWD/benchmarks:/app/benchmarks:ro" \
    -v "$PWD/outputs:/app/outputs" \
    pfn-train src.train \
    --resume outputs/test_run
```

## Create a benchmark dataset

One can create a benchmark dataset that can be used to evaluate the model performance during training or to compare
models. To use the benchmark during training update the `training.gp_benchmark` and `training.gp_benchmark_every`
elements in the config file.

```shell
# Create a benchmark dataset
docker run --rm \
    -v "$PWD/benchmarks:/app/benchmarks" \
    pfn-train src.gp_benchmark create \
    --output benchmarks/gp/gp_benchmark_len256.npz \
    --seq_len 256 \
    --context_sizes 4 8 16 32 64 128 192 240
```

During training, context sizes smaller than `training.min_eval_pos` are skipped, so an older benchmark file that
contains them can still be used.

| Argument          | Default                          | Description                                                                                                               |
|-------------------|----------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| `--output`        | `benchmarks/gp_benchmark_v2.npz` | Path of the benchmark file. Missing folders are created; an existing file is overwritten.                                 |
| `--seed`          | `0`                              | Random seed used to sample the datasets.                                                                                  |
| `--seq_len`       | `64`                             | Points per sequence (context + queries).                                                                                  |
| `--num_datasets`  | `256`                            | Sequences per subset (there are 16 subsets: 8 hyperparameter settings x 2 tasks).                                         |
| `--context_sizes` | `0 1 2 4 8 16 32 48`             | Space-separated context sizes, each in `[0, seq_len)`. Stored in the file and used by `evaluate` unless overridden there. |

## Hyperparameter tuning with Optuna

We need a benchmark dataset that can be used to compare the performance of the different models. First, we will
tune the learning rate and batch size. After narrowing down these two parameters we start tuning the model size.
To run the first task execute the following command:

```shell
docker run --rm --gpus all \
    -v "$PWD/configs:/app/configs:ro" \
    -v "$PWD/benchmarks:/app/benchmarks:ro" \
    -v "$PWD/outputs:/app/outputs" \
    pfn-train src.hpo \
    --study_dir outputs/hpo_run \
    --config configs/gp_hyperprior.yaml \
    --space configs/hpo/lr_batch_size.yaml \
    --n_trials 20 \
    --equal_datasets \
    training.batch_size=1000 \
    training.gp_benchmark="benchmarks/gp/gp_benchmark_len256.npz" \
    training.epochs=50


# Compare all trials in TensorBoard
# Check the HPARAMS tab in http://localhost:6006
tensorboard --logdir outputs/hpo_run
```

- The option `--equal_datasets` modifies the `steps_per_epoch` (the number of batches per epoch) such that all
  candidates see the same number of training datasets. For example, higher `batch_size` leads to a lower
  `steps_per_epoch`.
- To tune the model size use `--space configs/hpo/model_size.yaml` and a different value for `--study_dir`.

## Configuration

A configuration is assembled as follows in `src/config.py` (later wins):

1. YAML files given with `--config` (they only need the values that differ from the defaults),
2. dotted overrides `key.sub=value`.

Pydantic then validates the result and fills in the defaults of `TrainConfig` for anything missing.
Unknown keys, wrong types and violated constraints raise a `pydantic.ValidationError` that names every problem with its
path, e.g. `model.emsize (100) must be divisible by nhead (3)`.

```python
from src.config import load_config, save_config, TrainConfig

cfg = load_config('configs/gp_hyperprior.yaml', overrides=['training.epochs=5'])
cfg.model.emsize = 256  # assignments are validated too; invalid values are rolled back
default = TrainConfig()  # all defaults
save_config(cfg, 'my_config.yaml')
```

Constraints that span two sections, such as `training.steps_per_epoch % optim.aggregate_k_gradients == 0`,
are not checked on assignment. They are checked by `load_config`, `config_from_dict` and at the start of
`train`.

### Sections

| Section    | Field                   | Default   | Meaning                                                                                                                                                                                                                                 |
|------------|-------------------------|-----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `prior`    | `num_features`          | 1         | Dimension of `x`.                                                                                                                                                                                                                       |
|            | `equidistant_x`         | false     | `x` on an equidistant grid in [0, 1] instead of uniform random; requires `num_features == 1`.                                                                                                                                           |
|            | `device`                | null      | Device for sampling the prior (null = automatic).                                                                                                                                                                                       |
|            | `sampling_method`       | auto      | `basis` (only for `num_features == 1`), `cholesky` (exact, any `num_features`), `auto` = `basis` if `num_features == 1`, else `cholesky`.                                                                                  |
|            | `basis_tol`             | 1e-4      | Accuracy of the `basis` method, in [1e-6, 0.1].                                                                                                                                                                                         |
|            | `forecast_prob`         | 0         | Fraction of datasets whose `x` is sorted, so that the context holds the smallest and the queries the largest `x` (forecasting instead of interpolation); requires `num_features == 1`; no effect with `equidistant_x` (already sorted). |
|            | `hyperparameters`       | see below | GP hyperparameters.                                                                                                                                                                                                                     |
| `model`    | `emsize`                | 512       | Embedding size; must be divisible by `nhead`.                                                                                                                                                                                           |
|            | `nhid`                  | null      | Hidden size of the feed-forward layers and the decoder MLP (null = `2 * emsize`).                                                                                                                                                       |
|            | `nlayers`               | 6         | Number of transformer layers.                                                                                                                                                                                                           |
|            | `nhead`                 | 4         | Number of attention heads.                                                                                                                                                                                                              |
|            | `dropout`               | 0.0       | In [0, 1).                                                                                                                                                                                                                              |
|            | `input_normalization`   | false     | Batch-normalise the input tokens (`SeqBN`).                                                                                                                                                                                             |
|            | `min_var`               | 1e-6      | Lower bound of the predicted variance.                                                                                                                                                                                                  |
| `optim`    | `lr`                    | 0.001     | Adam learning rate (null = heuristic `lr_from_model_size` based on the model size).                                                                                                                                                     |
|            | `warmup_epochs`         | 50        | Linear warm-up, then cosine decay (stepped once per epoch).                                                                                                                                                                             |
|            | `aggregate_k_gradients` | 1         | Gradient accumulation over this many steps.                                                                                                                                                                                             |
| `training` | `epochs`                | 200       |                                                                                                                                                                                                                                         |
|            | `steps_per_epoch`       | 10        | Batches per epoch (each is freshly sampled from the prior).                                                                                                                                                                             |
|            | `batch_size`            | 1000      | Datasets (sequences) per batch.                                                                                                                                                                                                         |
|            | `bptt`                  | 10        | Sequence length = number of context + query points per dataset; >= 2.                                                                                                                                                                   |
|            | `min_eval_pos`          | 0         | Smallest context size used in training (`single_eval_pos`). `gp_benchmark` skips smaller context sizes during training.                                                                                                                 |
|            | `max_eval_pos`          | null      | `single_eval_pos` is drawn from `range(min_eval_pos, max_eval_pos)` (null = `bptt`).                                                                                                                                                    |
|            | `eval_pos_sampling`     | weighted  | `weighted`: position `i` has weight `1 / (max_eval_pos - i)`, so every query point is equally likely to be seen with any context size. `uniform`: all positions equally likely.                                                         |
|            | `seed`                  | null      | null = a random seed is drawn and written into the saved config.                                                                                                                                                                        |
|            | `device`                | null      | Device for the model (null = automatic).                                                                                                                                                                                                |
|            | `amp`                   | false     | bf16 mixed precision (autocast) for the transformer in training steps; CUDA only (about 2x faster on an RTX 3090 for `bptt=256`). The embeddings, the decoder and the loss stay in float32, the benchmark evaluation runs in float32.                   |
|            | `checkpoint_every`      | null      | Save `checkpoints/model_epoch_XXXX.pt` in the run folder every n epochs. null = `epochs`, i.e. only the final `model.pt`.                                                                                                               |
|            | `tensorboard`           | true      | Write TensorBoard logs (losses, learning rate, config) to `<output_dir>/tensorboard/`.                                                                                                                                                  |
|            | `gp_benchmark`          | null      | Path of an exact-GP benchmark file (e.g. `benchmarks/gp_benchmark_v2.npz`) evaluated during training; the results are logged (train.log) and written to TensorBoard. null = no evaluation.                                              |
|            | `gp_benchmark_every`    | null      | Evaluate `gp_benchmark` every n epochs and after the last epoch. null = `epochs`, i.e. only after the last epoch.                                                                                                                       |

### GP hyperparameters (`prior.hyperparameters`)

The kernel of the prior is

```
k(x, x') = bias
         + linear_variance      * x^T x'                                           (random linear trend)
         + rbf_outputscale      * exp(-||x - x'||^2 / (2 rbf_lengthscale^2))       (smooth deviations)
         + periodic_outputscale * exp(-2 sum_i sin^2(pi |x_i - x'_i| / period) / periodic_lengthscale^2)
                                * [exp(-||x - x'||^2 / (2 periodic_decay^2))]      (optional factor)
```

and `y = f(x) + eps` with `eps ~ N(0, noise)`. The GP has zero mean.

| Field                  | Default | Meaning / constraint                                                                                                                                                                                         |
|------------------------|---------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `noise`                | 0.1     | Observation noise variance; > 0.                                                                                                                                                                             |
| `linear_variance`      | 0.1     | Variance of the slopes of the linear part; >= 0.                                                                                                                                                             |
| `bias`                 | 0       | Variance of the constant offset; >= 0 (0 = none).                                                                                                                                                            |
| `rbf_outputscale`      | 0.1     | Amplitude² of the RBF part; >= 0 (0 = no RBF part).                                                                                                                                                          |
| `rbf_lengthscale`      | 0.1     | > 0 if `rbf_outputscale` can be > 0.                                                                                                                                                                         |
| `periodic_outputscale` | 0       | Amplitude² of the periodic part; >= 0 (0 = no periodic part).                                                                                                                                                |
| `period`               | null    | > 0 if `periodic_outputscale` can be > 0.                                                                                                                                                                    |
| `periodic_lengthscale` | null    | Smoothness within one period (small = more harmonics); > 0 if the periodic part is on. Note: gpytorch's `PeriodicKernel` does not square its lengthscale, so its lengthscale equals `periodic_lengthscale²`. |
| `periodic_decay`       | null    | Lengthscale of the optional RBF factor that makes the periodic part *locally* periodic; null = exactly periodic.                                                                                             |

Every hyperparameter is either a fixed number or a distribution that is sampled **independently for every dataset** in a
batch, so the PFN learns to infer the hyperparameters from the
context points. At the moment, only (zero-inflated) uniform and log-uniform distributions are supported:

```yaml
noise: { dist: log_uniform, low: 1.e-4, high: 0.1 }
bias: { dist: uniform, low: 0.0, high: 1.0 }
linear_variance: { dist: log_uniform, low: 0.1, high: 10.0, zero_prob: 0.2 } # zero-inflated
```

With `zero_prob = p` the value is exactly 0 with probability `p`, and drawn from `dist` otherwise. This
switches a kernel part off for a fraction of the datasets. It is allowed for `linear_variance`, `bias`,
`rbf_outputscale` and `periodic_outputscale`. Fields that must be positive (`noise`, lengthscales,
`period`, `periodic_decay`) reject it.

## Origin, license and citation

The code started as a minimal, refactored subset of
[automl/TransformersCanDoBayesianInference](https://github.com/automl/TransformersCanDoBayesianInference),
which is licensed under the Apache License 2.0. This project is distributed under the same license.

| File             | Origin                                                                                                                                    |
|------------------|-------------------------------------------------------------------------------------------------------------------------------------------|
| `transformer.py` | Copied from the original `transformer.py` and modified (positional encodings removed, Gaussian head).                                     |
| `train.py`       | Refactored from the original `train.py` (configs, run folders, checkpoints, resume, TensorBoard).                                         |
| `utils.py`       | Parts copied and simplified from the original `utils.py` (LR schedule, `SeqBN`, `get_batch_to_dataloader`, here `make_dataloader_class`). |
| `prior.py`       | New, but follows the `get_batch` interface of the original `priors/fast_gp.py`.                                                           |

Apache-2.0 obligations when redistributing: keep the license text (`LICENSE`), keep the attribution notes (this section
and the module docstrings of the derived files) and state that the derived files were modified.
The original repository has no NOTICE file, so there is no NOTICE to carry over.

If you use this code, please cite the original paper:

```bibtex
@inproceedings{muller2022transformers,
  title     = {Transformers Can Do Bayesian Inference},
  author    = {M{\"u}ller, Samuel and Hollmann, Noah and Pineda Arango, Sebastian and Grabocka, Josif and Hutter, Frank},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
  url       = {https://arxiv.org/abs/2112.10510}
}
```

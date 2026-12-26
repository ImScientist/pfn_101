"""Minimal PFN training on the GP prior (`src/prior.py`).

Refactored copy of `train.py` of github.com/automl/TransformersCanDoBayesianInference (Apache-2.0), with fixed
choices:
    encoder:      nn.Linear(num_features, emsize)
    y_encoder:    nn.Linear(1, emsize)
    (no positional encoding: the model is invariant to the order of the context points)
    criterion:    `model.criterion` = nn.GaussianNLLLoss(reduction='none', full=True); the model returns
                  (mean, variance) for every query point (variance mapped to be positive inside the model)

All settings are defined in `src/config.py` (`TrainConfig`, the single source of default values).
Run from the repository root, e.g.:
    python -m src.train --config configs/linear_gp.yaml training.epochs=10 model.emsize=128 --output_dir outputs/run1
    python -m src.train --config configs/linear_gp.yaml --print_config   # show the resolved config and exit

The run folder `--output_dir` (required) contains `config.yaml` (resolved config, reusable with `--config`;
written at the start),
`metadata.yaml` (git commit, library versions, final losses and gp_benchmark summary), `model.pt`
(see `load_checkpoint`) and
`tensorboard/` (view with `tensorboard --logdir outputs`; disable with `training.tensorboard=false`).
With `training.checkpoint_every=n`, `checkpoints/model_epoch_XXXX.pt` is also written every n epochs (same format).
With `training.gp_benchmark=FILE`, the exact-GP benchmark (`src/gp_benchmark.py`) is evaluated every
`training.gp_benchmark_every` epochs and after the last one, and logged to TensorBoard.
While training, `checkpoints/last.pt` holds the full training state after the last completed epoch; continue an
interrupted run with `python -m src.train --resume outputs/run1` (deleted when the run finishes).
From Python (e.g. `src/hpo.py`), `run(output_dir, config)` does the same as the CLI and returns the final results.
"""
import argparse
import datetime
import logging
import os
import platform
import random
import subprocess
import time

import gpytorch
import torch
import yaml
from torch import nn

from src import gp_benchmark, prior
from src.config import TrainConfig, config_from_dict, config_to_dict, load_config, save_config
from src.logging_setup import setup_logging
from src.transformer import GaussianTransformerModel
from src.utils import (
    default_device,
    get_cosine_schedule_with_warmup,
    lr_from_model_size,
    get_uniform_single_eval_pos_sampler,
    get_weighted_single_eval_pos_sampler,
)

logger = logging.getLogger(__name__)


def build_model(config: TrainConfig):
    """Create the (untrained) `GaussianTransformerModel` described by `config`."""
    m = config.model

    return GaussianTransformerModel(
        encoder=nn.Linear(config.prior.num_features, m.emsize),
        ninp=m.emsize,
        nhead=m.nhead,
        nhid=m.nhid or 2 * m.emsize,
        nlayers=m.nlayers,
        dropout=m.dropout,
        y_encoder=nn.Linear(1, m.emsize),
        input_normalization=m.input_normalization,
        min_var=m.min_var)


def check_amp(device):
    """`training.amp` (bf16 autocast) needs a CUDA device with bfloat16 support."""
    if torch.device(device).type != 'cuda':
        raise ValueError(f'training.amp requires a CUDA device, got {device}')
    if not torch.cuda.is_bf16_supported():
        raise ValueError('training.amp: this GPU does not support bfloat16')


def ensure_seed(config):
    """Draw a random `config.training.seed` (in place) if it is None."""
    if config.training.seed is None:
        config.training.seed = random.SystemRandom().randrange(2 ** 31)


def get_rng_state():
    """Random number generator states used in training: python `random` (single_eval_pos), torch CPU, CUDA, MPS."""
    state = {'python': random.getstate(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    return state


def set_rng_state(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'])


def train(
        config: TrainConfig | None = None,
        priordataloader_class=prior.DataLoader,
        scheduler=get_cosine_schedule_with_warmup,
        load_weights_from_this_state_dict=None,
        checkpoint_fn=None,
        epoch_fn=None,
        state_fn=None,
        resume_state=None
):
    """Train a PFN with Gaussian NLL loss.

    :param config: all (serializable) settings, see `src/config.py`; default `TrainConfig()`.
        If `config.training.seed` is None, a random seed is drawn and written into `config` (in place),
        so the config always records the seed that was used.
    :param priordataloader_class: DataLoader class of the prior, constructed with `config.prior`
        (default: GP prior from `src/prior.py`)
    :param scheduler: factory `scheduler(optimizer, warmup_epochs, epochs)`, stepped once per epoch
    Progress (seed, device, one line per epoch, benchmark results) is logged with level INFO, warnings with
    WARNING (logger `src.train`; see `src.logging_setup.setup_logging`).

    :param checkpoint_fn: optional `checkpoint_fn(epoch, model, total_loss)`, called
        after every `config.training.checkpoint_every` epochs except the last one (the returned model is final)
    :param epoch_fn: optional `epoch_fn(epoch, metrics)` called after every epoch, e.g. `TensorBoardLogger.log_epoch`;
        `metrics`: `loss`, `lr`, `epoch_time`, `grad_norm_mean`, `grad_norm_max` (total gradient norm before
        clipping, over the optimizer steps of the epoch) and `gp_benchmark`
        (results of `src.gp_benchmark.evaluate`) in the epochs in which `config.training.gp_benchmark` is evaluated
    :param state_fn: optional `state_fn(epoch, state)` called after every epoch with the full training state
        (`epoch`, `model`, `optimizer`, `scheduler`, `rng`, `total_loss`); the CLI
        saves it as `checkpoints/last.pt` (see `save_training_state`)
    :param resume_state: such a state (with the same `config`) to continue training after its `epoch`; the
        continuation is identical to an uninterrupted run up to non-deterministic GPU/MPS kernels
    :return: (mean loss of the last epoch, model on CPU)
    """
    config = config or TrainConfig()
    config_from_dict(config_to_dict(config))  # re-check all constraints (incl. cross-section) after in-place edits
    p, o, t = config.prior, config.optim, config.training

    ensure_seed(config)
    # The single_eval_pos samplers use python's `random`, everything else uses torch.
    random.seed(t.seed)
    torch.manual_seed(t.seed)
    logger.info(f'Using seed {t.seed}')

    device = t.device or default_device
    logger.info(f'Using {device} device')
    if t.amp:
        check_amp(device)
        logger.info('Using bf16 mixed precision (training.amp)')

    benchmark = None
    if t.gp_benchmark is not None:  # fail before training rather than after the first epochs
        if not os.path.isfile(t.gp_benchmark):
            raise FileNotFoundError(f'training.gp_benchmark: no such file: {t.gp_benchmark}')
        # The exact GP part does not depend on the model: computed once here, reused in every evaluation.
        before_prepare = time.time()
        # Context sizes that never occur in training (< min_eval_pos) are skipped.
        benchmark = gp_benchmark.prepare(t.gp_benchmark, min_context_size=t.min_eval_pos)
        logger.info(f'Prepared gp_benchmark in {time.time() - before_prepare:.1f}s '
                    f'(context sizes {benchmark.context_sizes})')
        benchmark_seq_len = benchmark.metadata['seq_len']
        if t.bptt < benchmark_seq_len:
            logger.warning(f'training.bptt={t.bptt} < {benchmark_seq_len} (gp_benchmark seq_len); the benchmark '
                           f'contains sequences longer than those seen in training.')

    bptt = t.bptt
    steps_per_epoch = t.steps_per_epoch
    epochs = t.epochs
    aggregate_k_gradients = o.aggregate_k_gradients
    get_sampler = {'weighted': get_weighted_single_eval_pos_sampler,
                   'uniform': get_uniform_single_eval_pos_sampler}[t.eval_pos_sampling]
    single_eval_pos_gen = get_sampler(t.max_eval_pos or bptt, t.min_eval_pos)

    # All fields of `PriorConfig` (shallow: `hyperparameters` stays a `GPHyperparameters`); device None = default
    dl = priordataloader_class(
        num_steps=steps_per_epoch,
        batch_size=t.batch_size,
        seq_len=bptt,
        **dict(p))

    model = build_model(config)

    if load_weights_from_this_state_dict is not None:
        model.load_state_dict(load_weights_from_this_state_dict)
    model.to(device)

    lr = o.lr
    if lr is None:
        lr = lr_from_model_size(model)
        logger.info(f'Using OpenAI max lr of {lr}.')

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = scheduler(optimizer, o.warmup_epochs, epochs)

    start_epoch, total_loss = 1, float('inf')
    if resume_state is not None:
        # After building the model and the prior (which consume random numbers), so the RNG state is the saved one.
        model.load_state_dict(resume_state['model'])
        optimizer.load_state_dict(resume_state['optimizer'])
        scheduler.load_state_dict(resume_state['scheduler'])
        set_rng_state(resume_state['rng'])
        start_epoch = resume_state['epoch'] + 1
        total_loss = resume_state['total_loss']
        logger.info(f'Resuming after epoch {resume_state["epoch"]}')

    def train_epoch():
        model.train()
        total_loss = 0.
        grad_norms = []  # one (GPU) scalar per optimizer step, before clipping
        assert len(dl) % aggregate_k_gradients == 0, \
            'Please set the number of steps per epoch s.t. `aggregate_k_gradients` divides it.'

        for batch, ((x, y), targets) in enumerate(dl):
            single_eval_pos = single_eval_pos_gen()
            assert t.min_eval_pos <= single_eval_pos < bptt, \
                f'single_eval_pos must be in [{t.min_eval_pos}, {bptt}), got {single_eval_pos}.'

            # each (bptt - single_eval_pos, batch_size); float32 also with amp (the decoder runs in float32)
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=t.amp):
                mean_pred, var_pred = model((x.to(device), y.to(device)), single_eval_pos=single_eval_pos)

            targets = targets[single_eval_pos:].to(device)
            losses = model.criterion(mean_pred, targets, var=var_pred)  # (num_queries, batch_size)

            loss = losses.mean()
            # Divided by k: the k accumulated gradients add up to the gradient of one batch of k * batch_size.
            (loss / aggregate_k_gradients).backward()
            if batch % aggregate_k_gradients == aggregate_k_gradients - 1:
                grad_norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.).detach())
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item()

        grad_norms = torch.stack(grad_norms)
        return total_loss / steps_per_epoch, grad_norms.mean().item(), grad_norms.max().item()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.time()
        total_loss, grad_norm_mean, grad_norm_max = train_epoch()
        epoch_time = time.time() - epoch_start_time
        lr_epoch = scheduler.get_last_lr()[0]

        logger.info(f'| end of epoch {epoch:3d} | time: {epoch_time:5.2f}s | mean loss {total_loss:5.2f} | '
                    f'lr {lr_epoch:.6f}')

        metrics = {'loss': total_loss, 'lr': lr_epoch, 'epoch_time': epoch_time,
                   'grad_norm_mean': grad_norm_mean, 'grad_norm_max': grad_norm_max}
        if t.gp_benchmark is not None and (epoch % (t.gp_benchmark_every or epochs) == 0 or epoch == epochs):
            model.eval()
            metrics['gp_benchmark'] = gp_benchmark.evaluate(model, benchmark)
            model.train()
            summary = gp_benchmark.summarize(metrics['gp_benchmark'])
            logger.info(f"| gp benchmark (epoch {epoch}) | kl {summary['kl']:.4f} | nll_gap {summary['nll_gap']:.4f}")

        if epoch_fn is not None:
            epoch_fn(epoch, metrics)

        scheduler.step()

        checkpoint_every = t.checkpoint_every or epochs
        if checkpoint_fn is not None and epoch % checkpoint_every == 0 and epoch < epochs:
            checkpoint_fn(epoch, model, total_loss)

        if state_fn is not None:
            state_fn(epoch, {'epoch': epoch,
                             'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                             'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(),
                             'rng': get_rng_state(),
                             'total_loss': total_loss})

    return total_loss, model.to('cpu')


def run_metadata():
    """Information about the environment of a run (for reproducibility)."""

    def git(*args):
        try:
            out = subprocess.run(['git', *args], capture_output=True, text=True, timeout=10,
                                 cwd=os.path.dirname(os.path.abspath(__file__)))
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None  # e.g. no git / no repository (Docker image)

    status = git('status', '--porcelain')
    return {
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'git_commit': git('rev-parse', 'HEAD'),
        'git_dirty': None if status is None else bool(status),
        'python': platform.python_version(),
        'torch': str(torch.__version__),  # TorchVersion (str subclass) is not YAML-serializable
        'gpytorch': str(gpytorch.__version__),
        'cuda': torch.version.cuda,
    }


def flatten_config(config):
    """Flat `{'prior.hyperparameters.noise.low': 1e-4, ...}` with TensorBoard-compatible values (None -> 'null')."""

    def walk(value, prefix):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from walk(v, f'{prefix}.{k}' if prefix else k)
        else:
            yield prefix, 'null' if value is None else value

    return dict(walk(config_to_dict(config), ''))


class TensorBoardLogger:
    """Write the config (Text and HParams tabs) and the per-epoch losses (Scalars tab) of a run to `log_dir`.

    View with `tensorboard --logdir outputs` (all runs) or `--logdir outputs/run5/tensorboard` (one run).
    """

    def __init__(self, log_dir, config, metadata=None, resume_epoch=None):
        """:param resume_epoch: last completed epoch of a resumed run: logged values of later epochs (from the
        interrupted session) are discarded, and the config/HParams (already in `log_dir`) are not written again."""
        from torch.utils.tensorboard import SummaryWriter
        from torch.utils.tensorboard.summary import hparams

        self.writer = SummaryWriter(log_dir=log_dir, purge_step=None if resume_epoch is None else resume_epoch + 1)

        def as_text(data):  # markdown code block (indented)
            return '\n'.join('    ' + line for line in yaml.safe_dump(data, sort_keys=False).splitlines())

        # Session start now and end in `close`, so running (or interrupted) runs appear in the HParams tab too;
        # the metric columns show the latest values of these scalars.
        metric_tags = {'loss/mean': None}
        if config.training.gp_benchmark is not None:
            metric_tags.update({'gp_benchmark/kl': None, 'gp_benchmark/nll_gap': None})
        exp, ssi, self._sei = hparams(flatten_config(config), metric_tags)
        if resume_epoch is None:
            self.writer.add_text('config', as_text(config_to_dict(config)))
            if metadata:
                self.writer.add_text('metadata', as_text(metadata))
            self.writer.file_writer.add_summary(exp)
            self.writer.file_writer.add_summary(ssi)
        self.writer.flush()

    def log_epoch(self, epoch, metrics):
        w = self.writer
        w.add_scalar('loss/mean', metrics['loss'], epoch)
        w.add_scalar('optim/lr', metrics['lr'], epoch)
        w.add_scalar('optim/grad_norm_mean', metrics['grad_norm_mean'], epoch)
        w.add_scalar('optim/grad_norm_max', metrics['grad_norm_max'], epoch)
        w.add_scalar('time/epoch_time', metrics['epoch_time'], epoch)
        if 'gp_benchmark' in metrics:
            self.log_gp_benchmark(epoch, metrics['gp_benchmark'])
        w.flush()

    def log_gp_benchmark(self, epoch, results):
        """`gp_benchmark/<metric>` (all subsets), `gp_benchmark_<metric>/<subset>/<task>` and
        `gp_benchmark_kl_by_context_size/XXXX` (averaged over subsets) for `kl` and `nll_gap`."""
        w = self.writer
        for metric, value in gp_benchmark.summarize(results).items():
            w.add_scalar(f'gp_benchmark/{metric}', value, epoch)
        for metric in ('kl', 'nll_gap'):
            for key, r in results.items():
                w.add_scalar(f'gp_benchmark_{metric}/{key}', r['mean'][metric], epoch)
        for n in next(iter(results.values()))['by_context_size']:
            kl = sum(r['by_context_size'][n]['kl'] for r in results.values()) / len(results)
            w.add_scalar(f'gp_benchmark_kl_by_context_size/{n:04d}', kl, epoch)

    def close(self):
        self.writer.file_writer.add_summary(self._sei)
        self.writer.close()


def save_checkpoint(path, config, model, metadata):
    """Write model weights (on CPU), config and metadata to `path` (readable by `load_checkpoint`)."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'config': config_to_dict(config),
                'metadata': metadata}, path)


def save_intermediate_checkpoint(output_dir, config, metadata, epoch, model, total_loss):
    """Write `output_dir/checkpoints/model_epoch_XXXX.pt` (same format as the final `model.pt`)."""
    path = os.path.join(output_dir, 'checkpoints', f'model_epoch_{epoch:04d}.pt')
    save_checkpoint(path, config, model, {**metadata, 'epoch': epoch, 'total_loss': total_loss})
    logger.info(f'Saved checkpoint to {path}')


def training_state_path(output_dir):
    return os.path.join(output_dir, 'checkpoints', 'last.pt')


def save_training_state(output_dir, state, metadata):
    """Write `state` (see `train(state_fn=...)`) and `metadata` to `checkpoints/last.pt`, atomically (temporary file
    + rename), so an interruption while writing leaves the previous state intact."""
    path = training_state_path(output_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({**state, 'metadata': metadata}, path + '.tmp')
    os.replace(path + '.tmp', path)


def load_training_state(output_dir):
    return torch.load(training_state_path(output_dir), map_location='cpu', weights_only=True)


def save_run(output_dir, config, model, total_loss, metadata):
    """Write `config.yaml`, `metadata.yaml` and `model.pt` to `output_dir`."""
    os.makedirs(output_dir, exist_ok=True)
    metadata = {**metadata, 'epoch': config.training.epochs, 'total_loss': total_loss}
    # model.pt first: it is the most valuable file if anything below fails.
    save_checkpoint(os.path.join(output_dir, 'model.pt'), config, model, metadata)
    save_config(config, os.path.join(output_dir, 'config.yaml'))
    with open(os.path.join(output_dir, 'metadata.yaml'), 'w') as f:
        yaml.safe_dump(metadata, f, sort_keys=False)
    logger.info(f'Saved run to {output_dir}')


def load_checkpoint(path, device='cpu'):
    """Load a model saved by `save_run` (`path`: run folder or its `model.pt`).

    :return: (model in eval mode, `TrainConfig`, metadata dict)
    """
    if os.path.isdir(path):
        path = os.path.join(path, 'model.pt')
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = config_from_dict(checkpoint['config'])
    model = build_model(config)
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), config, checkpoint['metadata']


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Train a PFN on the GP prior. Settings: defaults in src/config.py <- --config files '
                    '<- dotted overrides.')
    parser.add_argument('--config', action='append', default=[],
                        help='YAML config file; can be given several times (merged in order).')
    parser.add_argument('--output_dir',
                        help='Run folder for config.yaml, metadata.yaml, model.pt, checkpoints/ and tensorboard/; '
                             'must not contain a model.pt or an interrupted run. Required unless --resume or '
                             '--print_config is given.')
    parser.add_argument('--resume', metavar='RUN_DIR',
                        help='Continue the interrupted run in RUN_DIR (from checkpoints/last.pt, with its '
                             'config.yaml); no --config, overrides or --output_dir.')
    parser.add_argument('--print_config', action='store_true', help='Print the resolved config and exit.')
    parser.add_argument('overrides', nargs='*', metavar='key.sub=value',
                        help='Override single values, e.g. model.emsize=256 prior.hyperparameters.noise=0.01')
    args = parser.parse_intermixed_args(argv)
    if args.resume is not None:
        if args.config or args.overrides or args.output_dir is not None:
            parser.error('--resume cannot be combined with --config, overrides or --output_dir '
                         '(the run continues with its own config.yaml)')
        args.output_dir = args.resume
    elif args.output_dir is None and not args.print_config:
        parser.error('the following arguments are required: --output_dir (or --resume)')
    return args


def run(output_dir, config=None, resume=False, epoch_fn=None):
    """Train with the run folder bookkeeping of the CLI (see the module docstring): `config.yaml`, `train.log`,
    TensorBoard, checkpoints, `checkpoints/last.pt` while training and `model.pt`/`metadata.yaml` at the end.

    :param output_dir: run folder; must not contain a finished run (`model.pt`) or, unless `resume`, an interrupted one
    :param config: resolved `TrainConfig` of a new run; None with `resume` (the run's `config.yaml` is used)
    :param resume: continue the interrupted run in `output_dir` from `checkpoints/last.pt`
    :param epoch_fn: optional `epoch_fn(epoch, metrics)` (see `train`), called after the TensorBoard logging of the
        epoch; an exception raised in it stops training, leaving `output_dir` as an interrupted run
    :return: (model on CPU, results): `results['loss']` = mean loss of the last epoch, `results['gp_benchmark']` =
        `gp_benchmark.summarize` of the last evaluation (after the last epoch) or None without `training.gp_benchmark`;
        both are also written to `metadata.yaml`
    """
    if resume == (config is not None):
        raise ValueError('give either a config (new run) or resume=True (the run continues with its own config)')
    if resume:
        if not os.path.isfile(training_state_path(output_dir)):
            finished = os.path.exists(os.path.join(output_dir, 'model.pt'))
            raise FileNotFoundError(f'{training_state_path(output_dir)} not found: nothing to resume'
                                    + (' (the run is finished: model.pt exists).' if finished else '.'))
        config = load_config(os.path.join(output_dir, 'config.yaml'))

    # Fail before training rather than after it.
    if os.path.exists(os.path.join(output_dir, 'model.pt')):
        raise FileExistsError(f'{output_dir} already contains a model.pt (finished run); choose another --output_dir.')
    if config.training.gp_benchmark is not None and not os.path.isfile(config.training.gp_benchmark):
        raise FileNotFoundError(f'training.gp_benchmark: no such file: {config.training.gp_benchmark}')
    if config.training.amp:
        check_amp(config.training.device or default_device)

    resume_state = None
    if resume:
        resume_state = load_training_state(output_dir)
        metadata = resume_state.pop('metadata')
        new_session = run_metadata()
        metadata['resumed'] = metadata.get('resumed', []) + [
            {'after_epoch': resume_state['epoch'], 'timestamp': new_session['timestamp'],
             'git_commit': new_session['git_commit'], 'git_dirty': new_session['git_dirty']}]
    else:
        if os.path.exists(training_state_path(output_dir)):
            raise FileExistsError(f'{output_dir} contains an interrupted run; continue it with --resume '
                                  f'{output_dir} or choose another --output_dir.')
        ensure_seed(config)  # the saved config.yaml records the seed (needed by --resume)
        os.makedirs(output_dir, exist_ok=True)
        save_config(config, os.path.join(output_dir, 'config.yaml'))
        metadata = run_metadata()

    # Appended on --resume, so train.log holds the history of all sessions.
    setup_logging(os.path.join(output_dir, 'train.log'))
    if resume:
        logger.info(f'Resuming {output_dir}')
    logger.info('Config:\n' + yaml.safe_dump(config_to_dict(config), sort_keys=False))

    def checkpoint_fn(epoch, model, total_loss):
        save_intermediate_checkpoint(output_dir, config, metadata, epoch, model, total_loss)

    def state_fn(epoch, state):
        save_training_state(output_dir, state, metadata)

    tb_logger = None
    if config.training.tensorboard:
        tb_logger = TensorBoardLogger(os.path.join(output_dir, 'tensorboard'), config, metadata,
                                      resume_epoch=resume_state and resume_state['epoch'])
    last_benchmark = None

    def all_epoch_fns(epoch, metrics):
        nonlocal last_benchmark
        if 'gp_benchmark' in metrics:
            last_benchmark = gp_benchmark.summarize(metrics['gp_benchmark'])
        if tb_logger is not None:
            tb_logger.log_epoch(epoch, metrics)
        if epoch_fn is not None:
            epoch_fn(epoch, metrics)

    try:
        total_loss, model = train(
            config, checkpoint_fn=checkpoint_fn, epoch_fn=all_epoch_fns, state_fn=state_fn,
            resume_state=resume_state)
    except KeyboardInterrupt:
        logger.warning(f'Interrupted; continue with --resume {output_dir}')
        raise
    finally:
        if tb_logger is not None:
            tb_logger.close()

    if last_benchmark is not None:
        metadata['gp_benchmark'] = last_benchmark
    save_run(output_dir, config, model, total_loss, metadata)
    os.remove(training_state_path(output_dir))  # the run is finished; model.pt is the final result
    if not os.listdir(os.path.dirname(training_state_path(output_dir))):
        os.rmdir(os.path.dirname(training_state_path(output_dir)))  # no intermediate checkpoints
    return model, {'loss': total_loss, 'gp_benchmark': last_benchmark}


def main(argv=None):
    args = parse_args(argv)
    if args.resume is not None:
        run(args.resume, resume=True)
        return

    config = load_config(*args.config, overrides=args.overrides)
    if args.print_config:
        print(yaml.safe_dump(config_to_dict(config), sort_keys=False), end='')
        return
    run(args.output_dir, config)


if __name__ == '__main__':
    main()

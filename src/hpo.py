"""Hyperparameter optimization of PFN training with Optuna (install with `uv sync --extra hpo`).

Every trial is a normal training run (`src.train.run`) in its own folder, so it can be inspected, evaluated and
loaded like any other run:

    <study_dir>/
      hpo.yaml        settings of the study: base config (resolved), search space, metric, equal_datasets
      study.db        Optuna storage (SQLite): continue the study, or view it with `optuna-dashboard sqlite:///...`
      trials.csv      one row per trial (parameters, state, value, output_dir), rewritten after every trial
      trial_0000/     config.yaml, train.log, tensorboard/, model.pt, metadata.yaml, trial.yaml (params, state, value)
      trial_0001/
      ...

Compare all trials in TensorBoard with `tensorboard --logdir <study_dir>` (HParams tab: config and final metrics).

The search space is a YAML file `{dotted config key: distribution}`, the keys as in the dotted overrides of
`src.train`; see `configs/hpo/lr_batch_size.yaml`. Distributions:
    {type: float, low: a, high: b[, log: true][, step: s]}
    {type: int, low: a, high: b[, log: true][, step: s]}
    {type: categorical, choices: [...]}

The objective is minimized: by default the gp_benchmark `kl` after the last epoch (needs `training.gp_benchmark`),
or any other metric of `gp_benchmark.summarize` (`nll_gap`, `nll_pfn`, ...), or `loss` (mean training loss of the
last epoch: noisy, but needs no benchmark). The same metric is reported to the pruner whenever it is evaluated
(every `training.gp_benchmark_every` epochs; every epoch for `loss`). A pruned trial keeps its folder (config,
log, TensorBoard) but not `checkpoints/last.pt`.

New study (writes <study_dir>/hpo.yaml):
    python -m src.hpo \
        --study_dir outputs/hpo_lr_bs \
        --config configs/gp_hyperprior.yaml \
        --space configs/hpo/lr_batch_size.yaml \
        --equal_datasets \
        --enqueue_base --n_trials 20 training.epochs=30

Continue it (more trials, same settings; also several processes in parallel, e.g. one per GPU):
    python -m src.hpo --study_dir outputs/hpo_lr_bs --n_trials 20

With `--equal_datasets`, `training.steps_per_epoch` is set per trial such that every trial sees (about) as many
datasets as the base config (`batch_size * steps_per_epoch` constant), so batch sizes are compared at equal data.

An interrupted trial (Ctrl+C, crash) stays `RUNNING`/`FAIL` in the study and is not resumed by `src.hpo`;
its folder can still be continued with `python -m src.train --resume <study_dir>/trial_XXXX`.
"""
import argparse
import gc
import logging
import math
import os
import shutil

import torch
import yaml

from src import gp_benchmark
from src.config import config_from_dict, config_to_dict, load_config
from src.logging_setup import setup_logging
from src.train import run, training_state_path

logger = logging.getLogger(__name__)

SETTINGS_FILE = 'hpo.yaml'
DISTRIBUTION_KEYS = {'float': {'low', 'high', 'log', 'step'}, 'int': {'low', 'high', 'log', 'step'},
                     'categorical': {'choices'}}


def get_nested(d, key):
    for part in key.split('.'):
        if not isinstance(d, dict) or part not in d:
            raise KeyError(f'unknown config key: {key}')
        d = d[part]
    return d


def set_nested(d, key, value):
    *parents, last = key.split('.')
    for part in parents:
        d = d[part]
    d[last] = value


def check_space(space, base_config):
    if not space:
        raise ValueError('the search space is empty')
    for key, spec in space.items():
        get_nested(base_config, key)  # unknown keys fail now, not in the first trial
        kind = spec.get('type')
        if kind not in DISTRIBUTION_KEYS:
            raise ValueError(f'{key}: type must be one of {sorted(DISTRIBUTION_KEYS)}, got {kind!r}')
        unknown = set(spec) - DISTRIBUTION_KEYS[kind] - {'type'}
        if unknown:
            raise ValueError(f'{key}: unknown fields {sorted(unknown)} for type {kind}')
        if kind == 'categorical' and not spec.get('choices'):
            raise ValueError(f'{key}: categorical needs a non-empty list `choices`')
        if kind != 'categorical' and ('low' not in spec or 'high' not in spec):
            raise ValueError(f'{key}: {kind} needs `low` and `high`')


def suggest(trial, key, spec):
    kind = spec['type']
    if kind == 'categorical':
        return trial.suggest_categorical(key, spec['choices'])
    suggest_fn = trial.suggest_float if kind == 'float' else trial.suggest_int
    kwargs = {k: spec[k] for k in ('log', 'step') if k in spec}
    return suggest_fn(key, spec['low'], spec['high'], **kwargs)


def in_space(value, spec):
    if spec['type'] == 'categorical':
        return value in spec['choices']
    return isinstance(value, (int, float)) and spec['low'] <= value <= spec['high']


def trial_config(base_config, params, equal_datasets):
    """Resolved `TrainConfig` of a trial: the base config (dict) with the sampled `params` (dotted keys)."""
    d = yaml.safe_load(yaml.safe_dump(base_config))  # deep copy
    for key, value in params.items():
        set_nested(d, key, value)
    if equal_datasets:
        t, base_t = d['training'], base_config['training']
        k = d['optim']['aggregate_k_gradients']
        datasets_per_epoch = base_t['batch_size'] * base_t['steps_per_epoch']
        # Nearest multiple of k (steps_per_epoch must be divisible by aggregate_k_gradients).
        t['steps_per_epoch'] = max(k, k * round(datasets_per_epoch / (t['batch_size'] * k)))
    return config_from_dict(d)


def metric_value(metric, metrics):
    """The objective's metric from `train`'s per-epoch `metrics`, or None if not evaluated in this epoch."""
    if metric == 'loss':
        return metrics['loss']
    if 'gp_benchmark' in metrics:
        return gp_benchmark.summarize(metrics['gp_benchmark'])[metric]
    return None


def remove_training_state(output_dir):
    path = training_state_path(output_dir)
    if os.path.exists(path):
        os.remove(path)
    if os.path.isdir(os.path.dirname(path)) and not os.listdir(os.path.dirname(path)):
        os.rmdir(os.path.dirname(path))


def write_trial_summary(output_dir, trial, state, value=None, results=None):
    summary = {'trial': trial.number, 'state': state, 'value': value, 'params': trial.params}
    if results is not None:
        summary['results'] = results
    with open(os.path.join(output_dir, 'trial.yaml'), 'w') as f:
        yaml.safe_dump(summary, f, sort_keys=False)


def make_objective(study_dir, settings):
    import optuna

    base_config, space, metric = settings['base_config'], settings['search_space'], settings['metric']

    def objective(trial):
        params = {key: suggest(trial, key, spec) for key, spec in space.items()}
        config = trial_config(base_config, params, settings['equal_datasets'])  # invalid config: trial fails here
        output_dir = os.path.join(study_dir, f'trial_{trial.number:04d}')
        trial.set_user_attr('output_dir', output_dir)
        logger.info(f'Trial {trial.number}: {params} -> {output_dir}')

        def epoch_fn(epoch, metrics):
            value = metric_value(metric, metrics)
            if value is None:
                return
            if not math.isfinite(value):
                raise optuna.TrialPruned(f'{metric} = {value} after epoch {epoch}')
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f'{metric} = {value:.4f} after epoch {epoch}')

        try:
            _, results = run(output_dir, config, epoch_fn=epoch_fn)
        except optuna.TrialPruned as e:
            logger.info(f'Trial {trial.number} pruned: {e}')
            remove_training_state(output_dir)  # not needed to analyse the trial; large (model + optimizer state)
            write_trial_summary(output_dir, trial, 'PRUNED')
            raise
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if metric == 'loss':
            value = results['loss']
        else:
            if results['gp_benchmark'] is None:
                raise RuntimeError(f'metric {metric} needs training.gp_benchmark')
            value = results['gp_benchmark'][metric]
        trial.set_user_attr('loss', results['loss'])
        for name, v in (results['gp_benchmark'] or {}).items():
            trial.set_user_attr(f'gp_benchmark_{name}', v)
        write_trial_summary(output_dir, trial, 'COMPLETE', value, results)
        return value

    return objective


def write_trials_csv(study, study_dir):
    try:
        df = study.trials_dataframe()
    except ImportError:  # needs pandas
        return
    df.to_csv(os.path.join(study_dir, 'trials.csv'), index=False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Optuna hyperparameter search over src.train runs (one run folder per trial).')
    parser.add_argument('--study_dir', required=True,
                        help=f'Folder of the study; continued if it contains a {SETTINGS_FILE}.')
    new = parser.add_argument_group(f'new study (stored in {SETTINGS_FILE}; not allowed when continuing)')
    new.add_argument('--config', action='append', default=[],
                     help='Base YAML config of every trial; can be given several times (merged in order).')
    new.add_argument('--space', help='YAML search space (see the module docstring).')
    new.add_argument('--metric', default='kl',
                     help="Minimized: 'loss' or a gp_benchmark summary metric (kl, nll_gap, ...); default kl.")
    new.add_argument('--equal_datasets', action='store_true',
                     help='Adapt training.steps_per_epoch so that every trial sees as many datasets as the base config.')
    new.add_argument('--enqueue_base', action='store_true',
                     help='Make the first trial use the base config values of the searched keys (a baseline).')
    new.add_argument('overrides', nargs='*', metavar='key.sub=value', help='Overrides of the base config.')
    session = parser.add_argument_group('this session')
    session.add_argument('--n_trials', type=int, default=None, help='Trials run by this process.')
    session.add_argument('--timeout', type=float, default=None, help='Stop starting new trials after this many seconds.')
    session.add_argument('--pruner', choices=['median', 'none'], default='median')
    session.add_argument('--prune_after', type=int, default=10,
                         help='Median pruner: no pruning before this epoch; default 10.')
    session.add_argument('--prune_startup_trials', type=int, default=5,
                         help='Median pruner: no pruning until this many trials are complete; default 5.')
    session.add_argument('--sampler_seed', type=int, default=None,
                         help='Seed of the TPE sampler (use different seeds, or none, for parallel processes).')
    args = parser.parse_intermixed_args(argv)
    if args.n_trials is None and args.timeout is None:
        parser.error('give --n_trials and/or --timeout')
    return args


def load_or_create_settings(args):
    path = os.path.join(args.study_dir, SETTINGS_FILE)
    if os.path.exists(path):
        given = [name for name, value in (('--config', args.config), ('--space', args.space),
                                          ('overrides', args.overrides), ('--equal_datasets', args.equal_datasets),
                                          ('--enqueue_base', args.enqueue_base)) if value]
        if args.metric != 'kl':
            given.append('--metric')
        if given:
            raise SystemExit(f'{path} exists: continuing the study with its settings; {", ".join(given)} not allowed '
                             f'(start a new --study_dir to change them).')
        with open(path) as f:
            return yaml.safe_load(f)

    if not args.config or not args.space:
        raise SystemExit(f'new study ({path} does not exist): --config and --space are required')
    base_config = config_to_dict(load_config(*args.config, overrides=args.overrides))
    with open(args.space) as f:
        space = yaml.safe_load(f)
    check_space(space, base_config)
    if args.metric != 'loss':
        if base_config['training']['gp_benchmark'] is None:
            raise SystemExit(f'--metric {args.metric} needs training.gp_benchmark (or use --metric loss)')
        if args.metric not in ('kl', 'nll_pfn', 'nll_gp', 'nll_gap', 'mean_z', 'log_var_ratio'):
            raise SystemExit(f'unknown --metric {args.metric}')
    if args.equal_datasets and 'training.steps_per_epoch' in space:
        raise SystemExit('--equal_datasets sets training.steps_per_epoch: remove it from the search space')
    settings = {'metric': args.metric, 'equal_datasets': args.equal_datasets, 'search_space': space,
                'base_config': base_config}
    os.makedirs(args.study_dir, exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(settings, f, sort_keys=False)
    return settings


def main(argv=None):
    import optuna

    args = parse_args(argv)
    setup_logging()
    settings = load_or_create_settings(args)
    study_dir = args.study_dir
    space = settings['search_space']

    pruner = (optuna.pruners.MedianPruner(n_startup_trials=args.prune_startup_trials, n_warmup_steps=args.prune_after)
              if args.pruner == 'median' else optuna.pruners.NopPruner())
    study = optuna.create_study(
        study_name=os.path.basename(os.path.normpath(study_dir)),
        storage=f'sqlite:///{os.path.abspath(os.path.join(study_dir, "study.db"))}',
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
        pruner=pruner, direction='minimize', load_if_exists=True)

    if args.enqueue_base and not study.trials:
        base = {key: get_nested(settings['base_config'], key) for key in space}
        base = {key: value for key, value in base.items() if in_space(value, space[key])}
        if base:
            study.enqueue_trial(base)
            logger.info(f'Enqueued the base config as the first trial: {base}')

    def after_trial(study, trial):
        write_trials_csv(study, study_dir)
        setup_logging()  # the run's train.log is closed; log to stderr only until the next trial

    study.optimize(make_objective(study_dir, settings), n_trials=args.n_trials, timeout=args.timeout,
                   callbacks=[after_trial],
                   # A failing trial (invalid config, out of memory, ...) is recorded as FAIL; the study goes on.
                   catch=(ValueError, RuntimeError, torch.OutOfMemoryError))

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        best = study.best_trial
        logger.info(f'Best trial {best.number}: {settings["metric"]} = {best.value:.4f}, params {best.params}, '
                    f'run folder {best.user_attrs.get("output_dir")}')
        shutil.copyfile(os.path.join(best.user_attrs['output_dir'], 'config.yaml'),
                        os.path.join(study_dir, 'best_config.yaml'))
        logger.info(f'Config of the best trial: {os.path.join(study_dir, "best_config.yaml")}')
    else:
        logger.info('No completed trials yet.')


if __name__ == '__main__':
    main()

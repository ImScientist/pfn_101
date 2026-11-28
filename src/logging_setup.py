"""Logging configuration for the command line scripts (and optionally notebooks).

The modules of `src` only create loggers (`logging.getLogger(__name__)`) and never configure logging themselves.
The `main()` functions call `setup_logging`; in a notebook call it once (or `logging.basicConfig(level=logging.INFO)`)
to see the progress messages of e.g. `src.train.train`; without any configuration Python only shows warnings.
"""
import logging
import sys

FORMAT = '%(asctime)s %(levelname)s %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# `src.*` modules, and `__main__`: a script started with `python -m src.train` runs as `__main__`, not `src.train`.
LOGGER_NAMES = ('src', '__main__')
_handlers = []  # handlers added by `setup_logging` (replaced when it is called again)


def setup_logging(log_file=None, level=logging.INFO):
    """Send the messages of the `src` (and `__main__`) loggers with at least `level` to stderr and, if given,
    append them to `log_file`. Calling it again replaces the previous configuration (no duplicated lines in
    notebooks).

    :param level: e.g. `logging.WARNING` to hide the per-epoch progress of `train`
    """
    loggers = [logging.getLogger(name) for name in LOGGER_NAMES]
    for handler in _handlers:
        for logger in loggers:
            logger.removeHandler(handler)
        handler.close()
    _handlers.clear()

    formatter = logging.Formatter(FORMAT, DATE_FORMAT)
    _handlers.append(logging.StreamHandler(sys.stderr))
    if log_file is not None:
        _handlers.append(logging.FileHandler(log_file, mode='a', encoding='utf-8'))
    for handler in _handlers:
        handler.setFormatter(formatter)
    for logger in loggers:
        for handler in _handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False  # not also printed by a root handler (e.g. `logging.basicConfig`)

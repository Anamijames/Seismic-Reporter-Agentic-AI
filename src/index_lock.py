"""Cross-process synchronization for the shared retrieval files."""
from __future__ import annotations

import os
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

from filelock import FileLock

from . import config

P = ParamSpec("P")
R = TypeVar("R")

_lock = FileLock(os.path.join(config.INDEX_DIR, ".index.lock"))


def serialize_index_access(function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        with _lock:
            return function(*args, **kwargs)

    return wrapped

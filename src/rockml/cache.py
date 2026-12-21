"""Reproducibility and a fingerprinted result cache."""
import hashlib
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import SEED


def set_reproducible(seed=SEED):
    """Fix the random seeds of Python, NumPy and PyTorch and use one CPU thread (identical numbers on every run)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
    except ImportError:
        pass


def sha256(path, chunk=1 << 20):
    """SHA-256 checksum of a file (identical checksum = byte-identical file)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class ResultCache:
    """Stores every expensive result once (pickle) under a fingerprint of the data and settings it depends on.

    A stored result is reused only if its fingerprint matches, i.e. if nothing it depends on has changed.
    recompute=True ignores everything stored.
    """

    def __init__(self, folder, recompute=False, verbose=True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.recompute, self.verbose, self.used = recompute, verbose, set()

    @staticmethod
    def fingerprint(*objs):
        """Short hash of data and settings."""
        h = hashlib.sha1()
        for o in objs:
            if isinstance(o, (pd.DataFrame, pd.Series)):
                h.update(pd.util.hash_pandas_object(o, index=False).values.tobytes())
            elif isinstance(o, np.ndarray):
                h.update(np.ascontiguousarray(o).tobytes())
            else:
                h.update(repr(o).encode())
        return h.hexdigest()[:10]

    def cached(self, name, fn, *depends_on):
        """Return the stored result of fn() if its fingerprint exists, otherwise compute, store and return it."""
        f = self.folder / f"{name}_{self.fingerprint(*depends_on)}.pkl"
        if f.exists() and not self.recompute:
            self.used.add(f.name)
            return pickle.loads(f.read_bytes())
        t0 = time.time()
        out = fn()
        f.write_bytes(pickle.dumps(out))
        self.used.add(f.name)
        if self.verbose:
            print(f"  computed '{name}' in {time.time() - t0:.0f} s")
        return out

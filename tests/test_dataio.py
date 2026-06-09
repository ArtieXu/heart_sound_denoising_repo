\
from __future__ import annotations

import numpy as np

from src.pcg_denoise.dataio import reconstruct_continuous


def test_reconstruct_continuous():
    base = np.arange(20, dtype=float)
    # windows of length 6, step 2
    win_len = 6
    step = 2
    windows = np.stack([base[i : i + win_len] for i in range(0, len(base) - win_len + 1, step)])
    rec = reconstruct_continuous(windows, step)
    assert rec.shape == base.shape
    assert np.allclose(rec, base)

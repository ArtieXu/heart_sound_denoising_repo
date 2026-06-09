\
from __future__ import annotations

import numpy as np

from src.pcg_denoise.preprocess import preprocess_signal
from src.pcg_denoise.reference import choose_representative_cycle, build_reference_from_cycle
from src.pcg_denoise.segmentation import candidate_s1_s2


def test_reference_and_segmentation_smoke():
    fs = 4000.0
    t = np.arange(0, 8, 1 / fs)
    x = 0.8 * np.sin(2 * np.pi * 55 * t) * (1 + 0.3 * np.sin(2 * np.pi * 1.0 * t))
    x, _ = preprocess_signal(x, fs)
    cycle, info = choose_representative_cycle(x, fs)
    z, w, zinfo = build_reference_from_cycle(cycle, x, fs)
    seg = candidate_s1_s2(x, fs)
    assert len(cycle) > 0
    assert z.shape == x.shape
    assert w.shape == x.shape
    assert np.isfinite(seg["env"]).all()

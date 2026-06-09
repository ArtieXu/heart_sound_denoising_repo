\
from __future__ import annotations

import numpy as np

from src.pcg_denoise.algorithms import (
    dmr_pg,
    dmr_pg_restart,
    nlms_filter,
    objective_ogs_huber,
)


def test_dmr_pg_monotone_objective():
    rng = np.random.default_rng(0)
    n = 512
    y = rng.standard_normal(n)
    z = np.zeros(n)
    a = np.full(n, 0.01)
    result = dmr_pg(y, z, a, lam_g=0.05, K=8, eps=1e-3, delta=0.1, max_iter=12, tol=0.0)
    diffs = np.diff(result.objective)
    assert np.all(diffs <= 1e-8), "Monotone DMR-PG should not increase the objective."


def test_dmr_pg_restart_returns_finite_signal():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.standard_normal(n)
    z = rng.standard_normal(n) * 0.05
    a = np.full(n, 0.01)
    result = dmr_pg_restart(y, z, a, lam_g=0.05, K=8, eps=1e-3, delta=0.1, max_iter=10)
    assert result.x.shape == y.shape
    assert np.isfinite(result.x).all()
    assert np.isfinite(result.objective).all()


def test_nlms_recovers_simple_scaled_reference():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(2000)
    clean = 0.1 * rng.standard_normal(2000)
    noisy = clean + 0.7 * ref
    err, pred, w = nlms_filter(noisy, ref, filter_len=1, mu=0.2, leakage=1e-6)
    # predicted noise should correlate strongly with the true noise component
    corr = np.corrcoef(pred, 0.7 * ref)[0, 1]
    assert corr > 0.9

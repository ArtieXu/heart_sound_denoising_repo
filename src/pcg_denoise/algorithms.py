\
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class SolverResult:
    x: np.ndarray
    objective: np.ndarray
    time_s: float
    iter_times: np.ndarray
    iterations: int
    info: Dict[str, float]


def forward_diff(x: np.ndarray) -> np.ndarray:
    return x[1:] - x[:-1]


def diff_T(v: np.ndarray) -> np.ndarray:
    out = np.empty(len(v) + 1, dtype=v.dtype)
    out[0] = -v[0]
    out[1:-1] = v[:-1] - v[1:]
    out[-1] = v[-1]
    return out


def sliding_sum_sq(x: np.ndarray, K: int) -> np.ndarray:
    """
    Sum of squares over all contiguous windows of length K.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float64)
    K = max(1, min(K, len(x)))
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    return cs[K:] - cs[:-K]


def coverage_sum(g: np.ndarray, K: int, m: int | None = None) -> np.ndarray:
    """
    Each entry j receives the sum of all group weights g for groups containing j.
    """
    if m is None:
        m = len(g) + K - 1
    d = np.zeros(m + 1, dtype=np.float64)
    d[: len(g)] += g
    d[K:] -= g
    return np.cumsum(d[:-1])


def huber_value(u: np.ndarray, delta: float) -> np.ndarray:
    au = np.abs(u)
    return np.where(au <= delta, 0.5 * u * u, delta * (au - 0.5 * delta))


def huber_grad(u: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(u, -delta, delta)


def huber_prox_centered(c: np.ndarray, z: np.ndarray, tau: np.ndarray | float, delta: float) -> np.ndarray:
    """
    prox_{tau * Huber_delta(. - z)}(c), applied elementwise.
    """
    tau_arr = np.asarray(tau, dtype=np.float64)
    v = c - z
    thr = delta * (1.0 + tau_arr)
    out = np.empty_like(v)
    mask = np.abs(v) <= thr
    out[mask] = v[mask] / (1.0 + tau_arr[mask] if tau_arr.ndim else (1.0 + float(tau_arr)))
    if tau_arr.ndim == 0:
        out[~mask] = v[~mask] - float(tau_arr) * delta * np.sign(v[~mask])
    else:
        out[~mask] = v[~mask] - tau_arr[~mask] * delta * np.sign(v[~mask])
    return z + out


def objective_ogs_huber(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    lam_g: float,
    K: int,
    eps: float,
    delta: float,
) -> float:
    u = forward_diff(x)
    if len(u) == 0:
        return float(0.5 * np.sum((x - y) ** 2) + np.sum(a * huber_value(x - z, delta)))
    K_eff = max(1, min(K, len(u)))
    ogs = np.sum(np.sqrt(sliding_sum_sq(u, K_eff) + eps * eps))
    return float(0.5 * np.sum((x - y) ** 2) + lam_g * ogs + np.sum(a * huber_value(x - z, delta)))


def scalar_subtract(noisy: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, float]:
    beta = float(np.dot(noisy, ref) / (np.dot(ref, ref) + 1e-12))
    return noisy - beta * ref, beta


def nlms_filter(
    noisy: np.ndarray,
    ref: np.ndarray,
    filter_len: int = 32,
    mu: float = 0.05,
    eps: float = 1e-3,
    leakage: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Streaming normalized LMS noise cancellation.

    Returns:
        err  : residual (denoised signal)
        pred : predicted noise component
        w    : final filter coefficients
    """
    noisy = np.asarray(noisy, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n = len(noisy)
    w = np.zeros(filter_len, dtype=np.float64)
    ref_pad = np.concatenate([np.zeros(filter_len - 1), ref])
    pred = np.zeros(n, dtype=np.float64)
    err = np.zeros(n, dtype=np.float64)

    for i in range(n):
        x = ref_pad[i : i + filter_len][::-1]
        yhat = float(np.dot(w, x))
        e = noisy[i] - yhat
        norm = float(np.dot(x, x) + eps)
        w = (1.0 - leakage) * w + (mu / norm) * e * x
        pred[i] = yhat
        err[i] = e
    return err, pred, w


def _dmr_step(v: np.ndarray, y: np.ndarray, z: np.ndarray, a: np.ndarray, lam_g: float, K: int, eps: float, delta: float) -> np.ndarray:
    u = forward_diff(v)
    if len(u) == 0:
        return huber_prox_centered(v - (v - y), z, a, delta)
    K_eff = max(1, min(K, len(u)))
    group_norm = np.sqrt(sliding_sum_sq(u, K_eff) + eps * eps)
    omega = coverage_sum(1.0 / group_norm, K_eff, m=len(u))
    grad = v - y + lam_g * diff_T(omega * u)

    p = np.empty_like(v)
    p[0] = 1.0 + 2.0 * lam_g * omega[0]
    if len(v) > 2:
        p[1:-1] = 1.0 + 2.0 * lam_g * (omega[:-1] + omega[1:])
    if len(v) > 1:
        p[-1] = 1.0 + 2.0 * lam_g * omega[-1]
    c = v - grad / p
    return huber_prox_centered(c, z, a / p, delta)


def dmr_pg(
    y: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    lam_g: float = 0.05,
    K: int = 8,
    eps: float = 1e-3,
    delta: float = 0.1,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> SolverResult:
    """
    Monotone double-majorized restarted proximal-gradient solver (base version).

    This is the monotone core algorithm without inertial extrapolation.
    """
    x = np.asarray(y, dtype=np.float64).copy()
    obj: List[float] = []
    iter_times: List[float] = []
    t0 = perf_counter()
    for _ in range(max_iter):
        x_new = _dmr_step(x, y, z, a, lam_g, K, eps, delta)
        f_new = objective_ogs_huber(x_new, y, z, a, lam_g, K, eps, delta)
        obj.append(f_new)
        iter_times.append(perf_counter() - t0)
        if len(obj) >= 2:
            rel = abs(obj[-2] - obj[-1]) / (abs(obj[-2]) + 1e-12)
            if rel < tol:
                x = x_new
                break
        x = x_new
    return SolverResult(
        x=x,
        objective=np.asarray(obj),
        time_s=perf_counter() - t0,
        iter_times=np.asarray(iter_times),
        iterations=len(obj),
        info={"lam_g": float(lam_g), "K": int(K), "eps": float(eps), "delta": float(delta)},
    )


def dmr_pg_restart(
    y: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    lam_g: float = 0.05,
    K: int = 8,
    eps: float = 1e-3,
    delta: float = 0.1,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> SolverResult:
    """
    Accelerated DMR-PG with monotone restart.

    Extrapolate, test objective decrease, and restart if the inertial step is
    not accepted. This is the main proposed solver in the repo.
    """
    x = np.asarray(y, dtype=np.float64).copy()
    x_prev = x.copy()
    obj: List[float] = []
    iter_times: List[float] = []
    t0 = perf_counter()

    for k in range(max_iter):
        beta = (k - 1) / (k + 2) if k > 0 else 0.0
        v = x + beta * (x - x_prev)
        x_candidate = _dmr_step(v, y, z, a, lam_g, K, eps, delta)
        f_candidate = objective_ogs_huber(x_candidate, y, z, a, lam_g, K, eps, delta)

        if obj and f_candidate > obj[-1]:
            x_candidate = _dmr_step(x, y, z, a, lam_g, K, eps, delta)
            f_candidate = objective_ogs_huber(x_candidate, y, z, a, lam_g, K, eps, delta)

        x_prev, x = x, x_candidate
        obj.append(f_candidate)
        iter_times.append(perf_counter() - t0)

        if len(obj) >= 2:
            rel = abs(obj[-2] - obj[-1]) / (abs(obj[-2]) + 1e-12)
            if rel < tol:
                break

    return SolverResult(
        x=x,
        objective=np.asarray(obj),
        time_s=perf_counter() - t0,
        iter_times=np.asarray(iter_times),
        iterations=len(obj),
        info={"lam_g": float(lam_g), "K": int(K), "eps": float(eps), "delta": float(delta)},
    )


def dmr_ogs(
    y: np.ndarray,
    lam_g: float = 0.05,
    K: int = 8,
    eps: float = 1e-3,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> SolverResult:
    """Huber-free monotone DMR solver for the OGS derivative objective."""
    zero = np.zeros_like(np.asarray(y, dtype=np.float64))
    return dmr_pg(
        y, zero, zero, lam_g=lam_g, K=K, eps=eps, delta=1.0,
        max_iter=max_iter, tol=tol
    )


def dmr_ogs_restart(
    y: np.ndarray,
    lam_g: float = 0.05,
    K: int = 8,
    eps: float = 1e-3,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> SolverResult:
    """Huber-free accelerated DMR solver for the OGS derivative objective."""
    zero = np.zeros_like(np.asarray(y, dtype=np.float64))
    return dmr_pg_restart(
        y, zero, zero, lam_g=lam_g, K=K, eps=eps, delta=1.0,
        max_iter=max_iter, tol=tol
    )


def fista_backtracking(
    y: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    lam_g: float = 0.05,
    K: int = 8,
    eps: float = 1e-3,
    delta: float = 0.1,
    max_iter: int = 60,
    L0: float = 1.0,
    tol: float = 1e-6,
) -> SolverResult:
    """
    Generic accelerated first-order baseline on the smoothed objective.
    """
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)

    def grad(x: np.ndarray) -> np.ndarray:
        u = forward_diff(x)
        if len(u) == 0:
            return x - y + a * huber_grad(x - z, delta)
        K_eff = max(1, min(K, len(u)))
        omega = coverage_sum(1.0 / np.sqrt(sliding_sum_sq(u, K_eff) + eps * eps), K_eff, m=len(u))
        return x - y + lam_g * diff_T(omega * u) + a * huber_grad(x - z, delta)

    def f(x: np.ndarray) -> float:
        return objective_ogs_huber(x, y, z, a, lam_g, K, eps, delta)

    x = y.copy()
    v = x.copy()
    t = 1.0
    L = float(L0)
    fx = f(x)

    obj: List[float] = []
    iter_times: List[float] = []
    t0 = perf_counter()

    for _ in range(max_iter):
        g = grad(v)
        fv = f(v)
        while True:
            x_new = v - g / L
            f_new = f(x_new)
            quad = fv + np.dot(g, x_new - v) + 0.5 * L * np.sum((x_new - v) ** 2)
            if f_new <= quad + 1e-12:
                break
            L *= 2.0

        # monotone safeguard
        if f_new > fx:
            x_new = x.copy()
            f_new = fx

        obj.append(f_new)
        iter_times.append(perf_counter() - t0)

        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        v = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x = x_new
        t = t_new
        fx = f_new
        L = max(L / 1.5, 1e-6)

        if len(obj) >= 2:
            rel = abs(obj[-2] - obj[-1]) / (abs(obj[-2]) + 1e-12)
            if rel < tol:
                break

    return SolverResult(
        x=x,
        objective=np.asarray(obj),
        time_s=perf_counter() - t0,
        iter_times=np.asarray(iter_times),
        iterations=len(obj),
        info={"lam_g": float(lam_g), "K": int(K), "eps": float(eps), "delta": float(delta), "L0": float(L0)},
    )


def fista_ogs(
    y: np.ndarray,
    lam_g: float = 0.05,
    K: int = 8,
    eps: float = 1e-3,
    max_iter: int = 60,
    L0: float = 1.0,
    tol: float = 1e-6,
) -> SolverResult:
    """Huber-free FISTA baseline for the OGS derivative objective."""
    zero = np.zeros_like(np.asarray(y, dtype=np.float64))
    return fista_backtracking(
        y, zero, zero, lam_g=lam_g, K=K, eps=eps, delta=1.0,
        max_iter=max_iter, L0=L0, tol=tol
    )

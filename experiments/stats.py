"""Statistics of plan section 4.4. NumPy/pandas only: SciPy is never imported by project code.

The t quantiles are constants computed once with scipy.stats.t.ppf while planning:
    two-sided 95%:                 t.ppf(0.975, n-1)
    Bonferroni m=4 (family 5%):    t.ppf(1 - 0.05/8, n-1)
"""
from __future__ import annotations

import numpy as np

T_QUANTILES = {            # n seeds: (95%, Bonferroni m=4)
    15: (2.1448, 2.8640),
    20: (2.0930, 2.7586),
    25: (2.0639, 2.7002),
    50: (2.0096, 2.5933),
    100: (1.9842, 2.5442),
}
BOOT_RESAMPLES = 10_000
BOOT_SEED = 20260101


def t_quantile(n: int, bonferroni: bool = False) -> float:
    if n not in T_QUANTILES:
        raise KeyError(f"no stored t quantile for n={n}; compute it once and add it to T_QUANTILES")
    return T_QUANTILES[n][1 if bonferroni else 0]


def t_interval(x: np.ndarray, bonferroni: bool = False):
    """mean +- t * s / sqrt(n) of a per-seed contrast. Returns (mean, lo, hi)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, s = x.mean(), x.std(ddof=1)
    h = t_quantile(n, bonferroni) * s / np.sqrt(n)
    return float(m), float(m - h), float(m + h)


def bootstrap_interval(x: np.ndarray, bonferroni: bool = False, ref: np.ndarray | None = None,
                       n_boot: int = BOOT_RESAMPLES, seed: int = BOOT_SEED):
    """Percentile bootstrap over seeds. With `ref`, resamples seeds jointly and returns the interval
    of mean(x) / mean(ref) (the relative effect)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    num = x[idx].mean(axis=1)
    if ref is not None:
        num = num / np.asarray(ref, dtype=float)[idx].mean(axis=1)
    alpha = 0.05 / 4 if bonferroni else 0.05
    lo, hi = np.percentile(num, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = x.std(ddof=0)
    return float(((x - x.mean()) ** 3).mean() / s**3) if s > 0 else 0.0


def verdict(lo: float, hi: float, predicted_sign: int) -> str:
    """Decision rule: supported / contradicted / inconclusive, from an interval for the contrast."""
    if lo > 0 or hi < 0:
        return "supported" if (lo > 0) == (predicted_sign > 0) else "contradicted"
    return "inconclusive"


def required_n(s_c: float, delta: float, bonferroni: bool = True, n_guess: int = 50) -> float:
    """Pilot rule: n = (t * s_C / delta)^2 with delta = 10% of the reference mean [A]."""
    t = t_quantile(n_guess, bonferroni)
    return (t * s_c / delta) ** 2

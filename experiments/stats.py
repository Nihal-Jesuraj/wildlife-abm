"""Statistics of plan section 4.4. NumPy/pandas only: SciPy is never imported by project code.

The t quantiles for standard plan sizes are stored in T_QUANTILES (computed once with
scipy.stats.t.ppf while planning); any other sample size n >= 2 is computed directly
via pure-stdlib regularized incomplete beta inversion so partial runs never KeyError.
"""
from __future__ import annotations

import math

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


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta I_x(a, b) (Lentz's method)."""
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-13:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_ppf(q: float, df: int) -> float:
    """Two-sided upper quantile t such that P(|T_df| <= t) = 2*q - 1, for q in (0.5, 1)."""
    if not (0.5 < q < 1.0):
        raise ValueError(f"q must be in (0.5, 1), got {q}")
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    target = 2.0 * (1.0 - q)          # I_x(df/2, 0.5) where x = df / (df + t^2)
    lo, hi = 0.0, 1.0
    a, b = 0.5 * df, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return math.sqrt(df * (1.0 - x) / x)


def t_quantile(n: int, bonferroni: bool = False) -> float:
    if n < 2:
        raise ValueError(f"need n >= 2 seeds for a t-interval, got n={n}")
    if n in T_QUANTILES:
        return T_QUANTILES[n][1 if bonferroni else 0]
    q = 1.0 - 0.05 / 8.0 if bonferroni else 0.975
    return _student_t_ppf(q, n - 1)


def t_interval(x: np.ndarray, bonferroni: bool = False):
    """mean +- t * s / sqrt(n) of a per-seed contrast. Returns (mean, lo, hi)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError(f"need at least 2 seeds for a t-interval, got {n}")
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

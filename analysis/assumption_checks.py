# Extracted from K-Dense Scientific Agent Skills; see docs/K-DENSE-LICENSE.txt.
"""Descriptive diagnostics, not an automatic test selector or proof of assumptions.

NaNs are omitted with counts; infinities, malformed arrays, insufficient samples
and undefined diagnostics raise ValueError. Independence requires study-design
review. Legacy ``is_normal``/``is_homogeneous`` fields mean only non-rejection.
"""

from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def _alpha(alpha):
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and between 0 and 1")


def _array(data):
    if np.iscomplexobj(data) or np.ma.isMaskedArray(data):
        raise ValueError("data must be real and unmasked; encode missing values as NaN")
    if isinstance(data, pd.Series):
        values = data.to_numpy(dtype=float, na_value=np.nan)
    else:
        values = np.asarray(data, dtype=float)
    if values.ndim != 1:
        raise ValueError("data must be one-dimensional")
    if np.isinf(values).any():
        raise ValueError("data must not contain infinite values")
    return values


def _clean(data, minimum=1, variable=False):
    values = _array(data)
    positions = np.flatnonzero(~np.isnan(values))
    clean = values[positions]
    if clean.size < minimum:
        raise ValueError(f"at least {minimum} non-missing observations are required")
    if variable and np.ptp(clean) == 0:
        raise ValueError("constant data do not support this diagnostic")
    return clean, positions, len(values) - len(clean)


def _groups(data, value_col, group_col, minimum=1):
    if data.empty or data[group_col].isna().any():
        raise ValueError("group labels must be non-missing and data nonempty")
    groups = []
    for label, frame in data.groupby(group_col, sort=False, observed=True):
        clean, positions, omitted = _clean(frame[value_col], minimum=minimum)
        groups.append((label, clean, omitted, frame, positions))
    return groups


def _finish_plot():
    plt.tight_layout()
    plt.show()
    plt.close()


def check_normality(
    data: Union[np.ndarray, pd.Series, List], name: str = "data",
    alpha: float = 0.05, plot: bool = True
) -> Dict:
    """Shapiro-Wilk screen with Q-Q/histogram; n>5000 has no binary verdict.

    ``is_normal`` is a legacy alias for ``normality_not_rejected`` and never
    establishes normality. NaN omissions are returned as ``n_missing``.
    """
    _alpha(alpha)
    clean, _, missing = _clean(data, minimum=3, variable=True)
    statistic, p_value = stats.shapiro(clean)
    if not np.isfinite([statistic, p_value]).all():
        raise ValueError("Shapiro-Wilk returned a non-finite result")
    reliable = len(clean) <= 5000
    decision = bool(p_value > alpha) if reliable else None
    finding = ("not rejected" if decision else "rejected") if reliable else "not assessed by p-value (n > 5000)"
    interpretation = f"Normality {finding} (W = {statistic:.3f}, p = {p_value:.3g}); this does not verify assumptions."
    if plot:
        _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        stats.probplot(clean, dist="norm", plot=ax1)
        ax1.set_title(f"Q-Q Plot: {name}")
        ax1.grid(alpha=0.3)
        ax2.hist(clean, bins='auto', density=True, alpha=0.7, color='steelblue', edgecolor='black')
        grid = np.linspace(clean.min(), clean.max(), 100)
        ax2.plot(grid, stats.norm.pdf(grid, clean.mean(), clean.std()), 'r-', label='Normal curve')
        ax2.set(xlabel='Value', ylabel='Density', title=f'Histogram: {name}')
        ax2.legend()
        _finish_plot()
    return {
        'test': 'Shapiro-Wilk', 'statistic': statistic, 'p_value': p_value,
        'is_normal': decision, 'normality_not_rejected': decision,
        'p_value_reliable': reliable, 'interpretation': interpretation,
        'n': len(clean), 'n_missing': missing,
        'recommendation': "Review the Q-Q plot, tails, design and estimand. Neither parametric nor non-parametric inference is selected by this p-value.",
    }

"""PRISM 4-parameter log-logistic dose-response curves (drc `LL.4` form).

viability(dose) = lower + (upper - lower) / (1 + exp(slope * (ln dose - ln ec50)))
Verified on real data: mean of the fitted curve over the log10 dose range 10/4**7 .. 10 uM reproduces the
stored AUC (r = 0.995, MAE = 0.004), so AUC is the mean fitted viability over the screened dose range
(AUC may exceed 1 when the curve rises above the control). Lower AUC = stronger in-vitro killing.
"""
from __future__ import annotations

import numpy as np

TOP_DOSE_UM = 10.0
N_DOSES, FOLD = 8, 4.0
DOSES_UM = TOP_DOSE_UM / FOLD ** np.arange(N_DOSES)[::-1]  # 0.00061 .. 10 uM


def viability(dose_um: np.ndarray, upper: float, lower: float, slope: float, ec50_um: float) -> np.ndarray:
    dose_um = np.asarray(dose_um, dtype=float)
    return lower + (upper - lower) / (1.0 + np.exp(slope * (np.log(dose_um) - np.log(ec50_um))))


def curve_is_plottable(upper: float, lower: float, slope: float, ec50_um: float) -> bool:
    """Reject degenerate fits (ec50 up to 1e304, absurd slopes) that cannot be drawn meaningfully."""
    vals = np.array([upper, lower, slope, ec50_um], dtype=float)
    return bool(np.isfinite(vals).all() and ec50_um > 0 and 1e-5 < ec50_um < 1e4 and abs(slope) < 50 and -1 < lower < 3 and -1 < upper < 4)


def auc_from_params(upper: float, lower: float, slope: float, ec50_um: float, n: int = 2000) -> float:
    grid = np.logspace(np.log10(DOSES_UM[0]), np.log10(DOSES_UM[-1]), n)
    return float(np.mean(viability(grid, upper, lower, slope, ec50_um)))

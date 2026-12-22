"""Prediction intervals by split-conformal calibration.

Half-width = the (1-alpha) empirical quantile (finite-sample corrected) of |y - y_hat| on a CALIBRATION partition
(the validation split, never the test split). Marginal coverage ~ (1-alpha) holds only when test data are exchangeable
with the calibration data. Under distribution shift (unseen cell lines / compounds) coverage degrades; we therefore
store intervals calibrated per split strategy and report their measured test coverage rather than assume it.
"""
from __future__ import annotations

import numpy as np

LEVELS = (0.8, 0.9)


def conformal_halfwidth(y_true, y_pred, level: float = 0.9) -> float:
    r = np.sort(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float)))
    n = len(r)
    if n == 0:
        raise ValueError("empty calibration set")
    k = min(n, int(np.ceil((n + 1) * level)))
    return float(r[k - 1])


def coverage(y_true, y_pred, halfwidth: float) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float)) <= halfwidth))


def interval_report(y_val, p_val, y_test, p_test) -> dict[str, dict[str, float]]:
    """Calibrate on validation, measure on test, for each nominal level."""
    return {f"{int(lv * 100)}": {"halfwidth": (hw := conformal_halfwidth(y_val, p_val, lv)),
                                 "test_coverage": coverage(y_test, p_test, hw), "nominal": lv} for lv in LEVELS}

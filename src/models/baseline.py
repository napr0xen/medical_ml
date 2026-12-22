"""Model factory and baseline estimators.

All estimators follow the sklearn fit/predict API on the numeric matrix produced by PairFeaturizer.
`CompoundMean` is not a learned feature model: it predicts the training mean AUC of the compound (global mean for
unseen compounds). Because compound identity explains ~62% of AUC variance, every model must beat it to show it
learned anything beyond which compound is being tested.
"""
from __future__ import annotations

import numpy as np
import yaml
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.svm import SVR

from src.config import ROOT


class CompoundMean(BaseEstimator, RegressorMixin):
    """Predicts per-compound training mean. `fit(X, y, compound_ids=...)`; `predict(X, compound_ids=...)`."""

    def fit(self, X, y, compound_ids=None):  # noqa: N803
        y = np.asarray(y, dtype=float)
        self.global_mean_ = float(y.mean())
        s = {}
        for c, v in zip(np.asarray(compound_ids), y):
            s.setdefault(c, []).append(v)
        self.means_ = {c: float(np.mean(v)) for c, v in s.items()}
        return self

    def predict(self, X, compound_ids=None):  # noqa: N803
        return np.array([self.means_.get(c, self.global_mean_) for c in np.asarray(compound_ids)])


def load_model_config(path=None) -> dict:
    return yaml.safe_load((path or ROOT / "configs" / "models.yaml").read_text())


def make_model(name: str, params: dict | None = None, seed: int = 42):
    p = dict(params or {})
    if name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if name == "compound_mean":
        return CompoundMean()
    if name == "linear":
        return LinearRegression()
    if name == "ridge":
        return Ridge(random_state=seed, **p)
    if name == "elastic_net":
        return ElasticNet(random_state=seed, **p)
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **p)
    if name == "extra_trees":
        return ExtraTreesRegressor(random_state=seed, n_jobs=-1, **p)
    if name == "svr":
        return SVR(**p)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(random_state=seed, **p)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **p)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **p)
    raise ValueError(f"unknown model {name!r}")

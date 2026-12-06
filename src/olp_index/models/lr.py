"""The LR on the CLR of the DS: standardiser -> ridge logistic regression, balanced class weights; only C is tuned.

Fit it on a samples x features DataFrame: the pipeline keeps the feature names (feature_names_in_), so a saved model
knows its columns.
"""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..index import to_clr


def make_lr(C: float, max_iter: int = 5000, random_state: int = 42) -> Pipeline:
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter, random_state=random_state))


def coefficients(model: Pipeline) -> pd.DataFrame:
    """Per feature: coef (per SD of the feature, as fitted) and coef_per_clr_unit; last row (intercept)."""
    scaler, lr = model[0], model[-1]
    coef = pd.Series(lr.coef_[0], index=model.feature_names_in_)
    per_unit = coef / scaler.scale_
    intercept = lr.intercept_[0]
    return pd.DataFrame({"coef": [*coef, intercept],
                         "coef_per_clr_unit": [*per_unit, intercept - (per_unit * scaler.mean_).sum()]},
                        index=pd.Index([*coef.index, "(intercept)"], name="feature"))


def lr_features(abundance: pd.DataFrame, feats: list[str], unit: str = "count") -> pd.DataFrame:
    """samples x feats from a taxa x samples table of counts (CLR over all its taxa, as in training; feats absent
    from the table are zero counts) or of CLR values (unit "clr"; absent feats are an error)."""
    missing = [f for f in feats if f not in abundance.index]
    if unit == "count":
        if missing:
            abundance = pd.concat([abundance, pd.DataFrame(0.0, index=missing, columns=abundance.columns)])
        return to_clr(abundance).loc[feats].T
    if missing:
        raise ValueError(f"{len(missing)} model features not in the CLR table, e.g. {missing[:5]}")
    return abundance.loc[feats].T

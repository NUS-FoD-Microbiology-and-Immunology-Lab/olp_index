from typing import Union

import numpy as np
import pandas as pd

from ..data import Dataset


def _samples_y(train: Union[Dataset, pd.DataFrame]):
    # a Data, or a metadata frame with a 0 / 1 column y (1 = OLP)
    if isinstance(train, Dataset):
        return train.metadata.index, train.y
    return train.index, train.y.to_numpy()


def make_ds(imp: pd.Series, 
            clr: pd.DataFrame, 
            train: Union["Dataset", pd.DataFrame], 
            cut: float) -> pd.DataFrame:
    # DS = features with MDA (imp) > cut, direction from the training samples
    samples, y = _samples_y(train)
    feats = imp.index[imp > cut]
    x = clr.loc[feats, samples]
    olp, ctl = x.loc[:, y == 1].mean(axis=1), x.loc[:, y == 0].mean(axis=1)
    diff = olp - ctl
    return pd.DataFrame({"mda": imp[feats], "mean_clr_olp": olp, "mean_clr_control": ctl, "clr_diff": diff,
                         "direction": np.where(diff > 0, "OLP-enriched", "control-enriched")})


def select_ds(mda: pd.Series, clr: pd.DataFrame, train, cut: str) -> pd.DataFrame:
    # cut "topK": the K features of highest MDA (only MDA > 0); otherwise DS = MDA > float(cut)
    if cut.startswith("top"):
        return make_ds(mda[mda > 0].nlargest(int(cut[3:])), clr, train, -np.inf)
    return make_ds(mda, clr, train, float(cut))
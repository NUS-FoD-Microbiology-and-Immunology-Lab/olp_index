from __future__ import annotations
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union, Literal, Mapping

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score


def to_clr(counts: pd.DataFrame, 
           pseudocount: str = "count") -> pd.DataFrame:
    if pseudocount == "count":
        lg = np.log(counts + 0.5)
        return lg - lg.mean()
    rel = counts / counts.sum()
    if pseudocount == "sample":
        lg = np.log(rel.where(rel > 0, rel[rel > 0].min() / 2, axis=1))
        return lg - lg.mean()
    p = rel[rel > 0].min().min() / 2
    lg = np.log(rel + p)
    return lg - lg.mean()


@dataclass(frozen=True)
class Index:
    up_markers: tuple[str, ...]
    down_markers: tuple[str, ...]
    name: str
    up_label: str = "up"
    down_label: str = "down"

    def __post_init__(self):
        both = set(self.up_markers) & set(self.down_markers)
        if both:
            raise ValueError(f"{self.name}: markers in both groups: {sorted(both)}")

    @property
    def markers(self) -> list[str]:
        return [*self.up_markers, *self.down_markers]

    @classmethod
    def from_ds(cls, ds: pd.DataFrame, name: str = "OLP_index") -> "Index":
        """From a ds.csv table (index = feature, column direction: OLP-enriched / control-enriched)."""
        if "direction" not in ds:
            raise ValueError("DS table needs a 'direction' column (OLP-enriched / control-enriched)")
        if unknown := set(ds.direction) - {"OLP-enriched", "control-enriched"}:
            raise ValueError(f"unknown DS directions {sorted(unknown)}, expected OLP-enriched / control-enriched")
        return cls(tuple(ds.index[ds.direction == "OLP-enriched"]), 
                   tuple(ds.index[ds.direction == "control-enriched"]),
                   name, 
                   "OLP_enriched", "control_enriched")

    @classmethod
    def from_importance(cls, table: pd.DataFrame, cut: float, importance: str, up_col: str, down_col: str,
                        name: str, up_label: str = "up", down_label: str = "down", inclusive: bool = True) -> Index:
        """Markers = taxa (table index) with importance >= cut (> cut if not inclusive); a marker is "up" if
        table[up_col] > table[down_col] (e.g. its mean CLR in disease > in health), else "down"."""
        imp = table[importance]
        sel = table[imp >= cut if inclusive else imp > cut]
        up = sel[up_col] > sel[down_col]
        return cls(tuple(sel.index[up]), tuple(sel.index[~up]), name, up_label, down_label)

    def calc(self, 
             abundance: pd.DataFrame, 
             unit: Literal["count", "clr"] = "count",
             pseudocount: Literal["count", "sample", "table"] = "count", 
             zero_fill: bool = True,
             rename: Mapping[str, str] | None = None) -> pd.DataFrame:
        """Per sample: <up>_CLR_mean, <down>_CLR_mean, <name>, n_markers_in_table.

        abundance: taxa x samples, counts (unit "count") or CLR values (unit "clr").
        rename: taxon name -> marker name; rows mapping to one name are summed (counts).
        zero_fill: markers absent from the table are added as zero-count rows before the CLR (the calculator);
        otherwise they are left out of their group mean. An empty group contributes 0 (as ds_index.index_values).
        """
        if unit not in ("count", "clr"):
            raise ValueError(f"unknown unit {unit!r}")
        if rename is not None:
            if unit == "clr":
                raise ValueError("rename sums rows, so it needs counts")
            abundance = abundance.rename(index=lambda t: rename.get(t, t)).groupby(level=0, sort=False).sum()
        if not abundance.index.is_unique:
            raise ValueError("duplicated taxon names in the table")
        missing = [m for m in self.markers if m not in abundance.index]
        if unit == "count":
            if zero_fill and missing:
                abundance = pd.concat([abundance, pd.DataFrame(0.0, index=missing, columns=abundance.columns)])
            clr = to_clr(abundance, pseudocount)
        else:
            clr = abundance
            if zero_fill and missing:
                n_min = clr.eq(clr.min()).sum()
                if (n_min < 2).any():  # zeros tie at the minimum; a lone minimum may be a non-zero count
                    warnings.warn(f"{self.name}: {(n_min < 2).sum()} samples have a single minimum CLR value, so it "
                                  "may not be a zero count; zero-fill from counts to be exact", stacklevel=2)
                fill = pd.DataFrame(np.tile(clr.min().to_numpy(), (len(missing), 1)), index=missing, columns=clr.columns)
                clr = pd.concat([clr, fill])

        def group_mean(markers):
            present = [m for m in markers if m in clr.index]
            return clr.loc[present].mean() if present else pd.Series(0.0, index=clr.columns)

        out = pd.DataFrame({f"{self.up_label}_CLR_mean": group_mean(self.up_markers),
                            f"{self.down_label}_CLR_mean": group_mean(self.down_markers)})
        out[self.name] = out.iloc[:, 0] - out.iloc[:, 1]
        out["n_markers_in_table"] = len(self.markers) - len(missing)
        return out



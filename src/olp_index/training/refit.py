"""Fit RF settings on each type's whole training split, select the DS and score them on its test split.

The settings are either chosen from cv_tune_rf's summary (choose), two per type:
  index  the top-ranked setting x cut by validation index AUROC
  rf     the setting with the best validation rf AUROC, at that setting's best-ranked index cut
or given (given_choices). refit_lr fits the LR (models/lr.py) on the CLR of a DS table at the chosen (or given) C.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from ..data import Dataset
from ..index import Index, select_ds, to_clr
from ..models.lr import coefficients, lr_features, make_lr
from ..models.rf import fit_rf
from ..plot import cut_label, plot_roc
from .cv import RF_PARAMS

INDEX_COLUMNS = ["Type", "Status", "BioProject", "subject_id"]


def choose(summary: pd.DataFrame, types: list[str]) -> dict[tuple[str, str], pd.Series]:
    """{(type, "index" | "rf"): summary row} of the chosen setting x cut."""
    choices = {}
    for typ in types:
        s = summary[summary.Type == typ]  # ranked by index AUROC, so a setting's first row is its best index cut
        choices[(typ, "index")] = s.iloc[0]
        by_rf = s.drop_duplicates("param_id").sort_values(["rf_auroc_mean", "rf_auroc_sd"], ascending=[False, True])
        choices[(typ, "rf")] = by_rf.iloc[0]
    return choices


def given_choices(types: list[str], params: dict, cut: str) -> dict[tuple[str, str], pd.Series]:
    """{(type, "index"): setting} of one given RF setting (prevalence, iqr, ntree, mtry) and DS cut."""
    return {(typ, "index"): pd.Series({"param_id": "given", **{p: params[p] for p in RF_PARAMS}, "cut": cut})
            for typ in types}


def _sample_table(typ: str, sets: dict[str, Dataset], scores: pd.Series, column: str) -> pd.DataFrame:
    """Score of every train / test sample, with its metadata."""
    return pd.concat([d.metadata[INDEX_COLUMNS].assign(set=name, model=typ, **{column: scores.loc[d.metadata.index]})
                      [["set", "model", *INDEX_COLUMNS, column]]
                      for name, d in sets.items()]).rename_axis("sample")


def _roc_curves(table: pd.DataFrame, column: str) -> pd.DataFrame:
    curves = []
    for name, g in table.groupby("set", sort=False):
        y = (g.Status == "OLP").astype(int)
        fpr, tpr, thr = roc_curve(y, g[column])
        curves.append(pd.DataFrame({"set": name, "fpr": fpr, "tpr": tpr, "threshold": thr,
                                    "auroc": roc_auc_score(y, g[column])}))
    return pd.concat(curves)


def _write_json(path: Path, row: dict) -> None:
    path.write_text(json.dumps({k: getattr(v, "item", lambda: v)() for k, v in row.items()}, indent=2))


def refit_rf(dataset: Dataset,
             choices: dict[tuple[str, str], pd.Series],
             out_dir: Path,
             rf_run_args,
             chosen: bool = True,
             min_cut: dict[str, float] | None = None) -> pd.DataFrame:
    """Fit every choice; write final/<type>/ (index choices), final_rf/<type>/ (rf choices) and best_settings.csv.

    Each folder: rf_model.rds, importance.csv, ds.csv (the Index table, see Index.from_ds), index.csv,
    rf_test_pred.csv, roc_curve.csv, roc.png, setting.json. chosen: the choices come from the CV (False: given
    settings). Returns best_settings."""
    splits = {typ: dataset.train_test(typ) for typ, _ in choices}
    params, samples = [], []
    for (typ, crit), c in choices.items():
        job = f"{typ}|{crit}|full"
        params.append({"job": job, **{p: c[p] for p in RF_PARAMS}})
        for d, role in zip(splits[typ], ("train", "predict")):
            samples.append(pd.DataFrame({"job": job, "sample": d.metadata.index,
                                         "label": d.metadata[d.label_name].to_numpy(), "role": role}))
    imp, pred = fit_rf(dataset.abundance, pd.concat(samples, ignore_index=True), pd.DataFrame(params),
                       out_dir / "r_work", rf_run_args, "final", save_models=True)

    clr, min_cut, rows = to_clr(dataset.abundance), min_cut or {}, []
    for i, ((typ, crit), c) in enumerate(choices.items(), start=1):
        train, test = splits[typ]
        job = f"{typ}|{crit}|full"
        d = out_dir / ("final" if crit == "index" else "final_rf") / typ.lower()
        d.mkdir(parents=True, exist_ok=True)
        shutil.move(out_dir / "r_work" / f"final_model_{i}.rds", d / "rf_model.rds")

        g = imp[imp.job == job]
        forest = g.iloc[0]
        g.drop(columns="job").sort_values("mda", ascending=False).to_csv(d / "importance.csv", index=False)
        ds = select_ds(g.set_index("feature").mda, clr, train, c.cut).sort_values("mda", ascending=False)
        ds.insert(0, "rank", range(1, len(ds) + 1))
        ds.rename_axis("feature").to_csv(d / "ds.csv")

        index = Index.from_ds(ds)
        values = index.calc(clr, unit="clr", zero_fill=False)[index.name]
        idx = _sample_table(typ, {"train": train, "test": test}, values, "index")
        idx.to_csv(d / "index.csv")
        prob = pred[pred.job == job].drop(columns="job").set_index("sample")
        prob.assign(Status=test.metadata.loc[prob.index, "Status"]).to_csv(d / "rf_test_pred.csv")
        curves = _roc_curves(idx, "index")
        curves.to_csv(d / "roc_curve.csv", index=False)
        set_auroc = curves.groupby("set").auroc.first()
        label = f"prev {c.prevalence:g}, IQR {c.iqr:g}, ntree {int(c.ntree)}, mtry {int(c.mtry) or 'sqrt'}"
        plot_roc(curves, f"{typ}: {len(ds)} DS ({cut_label(c.cut)}); {label}", d / "roc.png")

        row = {"Type": typ, "chosen_by": f"cv mean {crit}_auroc" if chosen else "given", "param_id": c.param_id,
               "min_cut": min_cut.get(typ), **{p: c[p] for p in RF_PARAMS}, "mtry_used": int(forest.mtry_used),
               "cut": c.cut, "n_features_after_filter": int(forest.n_features), "n_ds": len(ds),
               "n_olp_enriched": int((ds.direction == "OLP-enriched").sum()),
               "n_control_enriched": int((ds.direction == "control-enriched").sum()),
               **{f"cv_{m}_auroc{suffix}": round(c[f"{m}_auroc_{stat}"], 3)
                  for m in ("index", "rf") for stat, suffix in (("mean", ""), ("median", "_median"), ("sd", "_sd"))
                  if f"{m}_auroc_{stat}" in c},
               "train_index_auroc": round(set_auroc["train"], 3), "test_index_auroc": round(set_auroc["test"], 3),
               "test_rf_auroc": round(roc_auc_score(test.y.loc[prob.index], prob.prob), 3),
               "oob_error_full": round(forest.oob_error, 3)}
        rows.append(row)
        _write_json(d / "setting.json", row)
    best = pd.DataFrame(rows)
    best.to_csv(out_dir / "best_settings.csv", index=False)
    return best


def refit_lr(dataset: Dataset,
             features: list[str],
             choices: dict[str, pd.Series],
             out_dir: Path,
             chosen: bool = True,
             max_iter: int = 5000) -> pd.DataFrame:
    """Fit the LR at choices[type].C on the type's whole training split; write <type>/ (lr_model.joblib, coef.csv,
    pred.csv, roc_curve.csv, roc.png, setting.json) and best_settings.csv. choices: {type: cv_tune_lr summary row, or
    a Series with only C, then chosen=False}. Returns best_settings."""
    x = lr_features(dataset.abundance, features)
    rows = []
    for typ, c in choices.items():
        train, test = dataset.train_test(typ)
        d = out_dir / typ.lower()
        d.mkdir(parents=True, exist_ok=True)
        model = make_lr(c.C, max_iter).fit(x.loc[train.metadata.index], train.y)
        joblib.dump(model, d / "lr_model.joblib")
        coefficients(model).to_csv(d / "coef.csv")
        prob = pd.Series(model.predict_proba(x)[:, 1], index=x.index)
        pred = _sample_table(typ, {"train": train, "test": test}, prob, "prob")
        pred.to_csv(d / "pred.csv")
        curves = _roc_curves(pred, "prob")
        curves.to_csv(d / "roc_curve.csv", index=False)
        set_auroc = curves.groupby("set").auroc.first()
        plot_roc(curves, f"{typ}: LR on {len(features)} DS, C {c.C:g}", d / "roc.png")
        row = {"Type": typ, "chosen_by": "cv mean auroc" if chosen else "given", "C": c.C,
               "n_features": len(features),
               **{f"cv_auroc_{stat}": round(c[f"auroc_{stat}"], 3) for stat in ("mean", "median", "sd")
                  if f"auroc_{stat}" in c},
               "train_auroc": round(set_auroc["train"], 3), "test_auroc": round(set_auroc["test"], 3)}
        rows.append(row)
        _write_json(d / "setting.json", row)
    best = pd.DataFrame(rows)
    best.to_csv(out_dir / "best_settings.csv", index=False)
    return best

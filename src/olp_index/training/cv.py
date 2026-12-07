import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..data import Dataset
from ..index import Index, select_ds, to_clr
from ..models.lr import lr_features, make_lr
from ..models.rf import fit_rf

RF_PARAMS = ["prevalence", "iqr", "ntree", "mtry"]


def rf_grid(domain: dict[str, list]) -> pd.DataFrame:
    """Every RF setting (prevalence x iqr x ntree x mtry), numbered p000, p001, ..."""
    grid = pd.DataFrame(itertools.product(*(domain[p] for p in RF_PARAMS)), columns=RF_PARAMS)
    grid.insert(0, "param_id", [f"p{i:03d}" for i in range(len(grid))])
    return grid


def _jobs(typ: str, grid: pd.DataFrame, folds: dict, train: Dataset) -> tuple[list[dict], list[pd.DataFrame]]:
    """One R job per setting x fold: its RF parameters and its train / predict samples."""
    labels = train.metadata[train.label_name]
    params, samples = [], []
    for setting in grid.to_dict("records"):
        for fold, (t, v) in folds.items():
            job = f"{typ}|{setting['param_id']}|{fold}"
            params.append({"job": job, **{p: setting[p] for p in RF_PARAMS}})
            samples += [pd.DataFrame({"job": job, "sample": ids, "label": labels.loc[ids].to_numpy(), "role": role})
                        for ids, role in ((t, "train"), (v, "predict"))]
    return params, samples


def _splits(typ: str, samples: pd.Index, train: Dataset, test: Dataset, folds: dict) -> pd.DataFrame:
    """Set (train / test / excluded) and repeat-1 cv fold of every sample of the type."""
    set_of = {**dict.fromkeys(train.metadata.index, "train"), **dict.fromkeys(test.metadata.index, "test")}
    fold_of = {s: fold.split("f")[1] for fold, (_, v) in folds.items() if fold.startswith("r1f") for s in v}
    return pd.DataFrame({"Type": typ, "sample": samples, "set": [set_of.get(s, "excluded") for s in samples],
                         "cv_fold": [fold_of.get(s, "") for s in samples]})


def _score_fold(imp: pd.DataFrame, prob: pd.Series, train: Dataset, t: pd.Index, v: pd.Index,
                clr: pd.DataFrame, cuts: list[str]) -> list[dict]:
    """Per cut: DS from the forest's MDA and the fold's training samples t, index AUROC on the validation samples v."""
    mda, forest, y, fold_train = imp.set_index("feature").mda, imp.iloc[0], train.y, train.subset(t)
    rf_auroc = roc_auc_score(y.loc[prob.index], prob)
    rows = []
    for cut in cuts:
        ds = select_ds(mda, clr, fold_train, cut)
        index = Index.from_ds(ds)
        score = index.calc(clr[v], unit="clr", zero_fill=False)[index.name]
        rows.append({"cut": cut, "n_ds": len(ds),
                     "index_auroc": roc_auc_score(y.loc[v], score) if len(ds) else np.nan,
                     "rf_auroc": rf_auroc, "oob_error": forest.oob_error, "n_features": forest.n_features,
                     "mtry_used": forest.mtry_used})
    return rows


def summarize(cv_folds: pd.DataFrame, n_folds: int, min_cut: dict[str, float]) -> pd.DataFrame:
    """Per type x setting x cut: mean / median / SD over the folds, ranked by validation index AUROC.

    Not eligible (ranked last): a fold without DS, or an MDA cut below min_cut[type] (topK cuts always eligible).
    Order: higher mean, then lower SD, then fewer DS.
    """
    summ = (cv_folds.groupby(["Type", "param_id", *RF_PARAMS, "cut"])
            .agg(index_auroc_mean=("index_auroc", "mean"), index_auroc_median=("index_auroc", "median"),
                 index_auroc_sd=("index_auroc", "std"), n_folds_scored=("index_auroc", "count"),
                 n_ds_mean=("n_ds", "mean"), rf_auroc_mean=("rf_auroc", "mean"),
                 rf_auroc_median=("rf_auroc", "median"), rf_auroc_sd=("rf_auroc", "std"),
                 oob_error_mean=("oob_error", "mean"), n_features_mean=("n_features", "mean"),
                 mtry_used_mean=("mtry_used", "mean"))
            .reset_index())
    incomplete = summ.n_folds_scored < n_folds
    summ.loc[incomplete, ["index_auroc_mean", "index_auroc_median"]] = np.nan
    above_min = [c.startswith("top") or float(c) >= float(min_cut.get(t, -np.inf)) for t, c in zip(summ.Type, summ.cut)]
    summ["eligible"] = ~incomplete & np.array(above_min)
    summ = summ.sort_values(["Type", "eligible", "index_auroc_mean", "index_auroc_sd", "n_ds_mean"],
                            ascending=[True, False, False, True, True])
    summ["rank_index"] = summ.groupby("Type").cumcount() + 1
    return summ


def cv_tune_rf(dataset: Dataset,
               out_dir: Path,
               rf_hparams_domain: dict[str, list],
               rf_run_args,
               types: list[str],
               cuts: list[str],
               min_cut: dict[str, float] | None = None,
               repeats: int = 3,
               k: int = 5,
               fold_seed: int = 42,
               dry_run: bool = False) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Fit and score every type x setting x fold forest; write grid.csv, splits.csv, cv_folds.csv, cv_summary.csv.

    Returns (cv_folds, summary), or None on a dry run.
    """
    grid = rf_grid(rf_hparams_domain)
    print(f"{len(grid)} settings x {k} folds x {repeats} repeats x {len(types)} types = "
          f"{len(grid) * k * repeats * len(types)} forests")
    if dry_run:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out_dir / "grid.csv", index=False)

    trains, folds, params, samples, splits = {}, {}, [], [], []
    for typ in types:
        train, test = dataset.train_test(typ)
        trains[typ], folds[typ] = train, Dataset.folds(train, k, repeats, fold_seed)
        p, s = _jobs(typ, grid, folds[typ], train)
        params += p
        samples += s
        splits.append(_splits(typ, dataset.of_type(typ).metadata.index, train, test, folds[typ]))
        shared = set(train.metadata[dataset.group]) & set(test.metadata[dataset.group])
        print(f"{typ}: train {len(train.metadata)} (OLP {train.y.sum()}), test {len(test.metadata)} "
              f"(OLP {test.y.sum()})" + (f"; {len(shared)} {dataset.group}s in both" if shared else ""))
    pd.concat(splits).to_csv(out_dir / "splits.csv", index=False)

    imp, pred = fit_rf(dataset.abundance, pd.concat(samples, ignore_index=True), pd.DataFrame(params),
                       out_dir / "r_work", rf_run_args, "cv")
    probs = {job: g.set_index("sample").prob for job, g in pred.groupby("job")}
    clr = to_clr(dataset.abundance)
    rows = []
    for job, g in imp.groupby("job"):
        typ, pid, fold = job.split("|")
        t, v = folds[typ][fold]
        rows += [{"Type": typ, "param_id": pid, "repeat": fold.split("f")[0], "fold": fold, **r}
                 for r in _score_fold(g, probs[job], trains[typ], t, v, clr, cuts)]
    cv_folds = pd.DataFrame(rows).merge(grid, on="param_id")
    summary = summarize(cv_folds, k * repeats, min_cut or {})
    cv_folds.to_csv(out_dir / "cv_folds.csv", index=False)
    summary.to_csv(out_dir / "cv_summary.csv", index=False)
    return cv_folds, summary


def _lr_fold_ds(dataset: Dataset, folds: dict[str, dict], rf_setting: dict, rf_run_args, work_dir: Path,
                clr: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """{(type, fold): DS} of fold forests that never see the fold's validation groups (dataset.group).

    For an LR fitted on samples of type S with the DS of an RF of type T = rf_setting["Type"]: in each fold (t, v) of
    S's training samples, the T forest (rf_setting's prevalence, iqr, ntree, mtry) is fitted on T's training samples
    whose group is not in v, and the DS are its features with MDA > rf_setting["cut"]. Same niche (S = T) this is the
    search_rf forest of the fold (t_rf = t); cross niche it leaves out the LR's validation groups.
    """
    rf_train, _ = dataset.train_test(rf_setting["Type"])
    group, labels = dataset.metadata[dataset.group], dataset.metadata[dataset.label_name]
    params, samples, t_rf = [], [], {}
    for typ, typ_folds in folds.items():
        for fold, (t, v) in typ_folds.items():
            val_groups = set(group.loc[v])
            ids = pd.Index([s for s in rf_train.metadata.index if group.loc[s] not in val_groups])
            job = f"{typ}|{fold}"
            t_rf[job] = ids
            params.append({"job": job, **{p: rf_setting[p] for p in RF_PARAMS}})
            samples += [pd.DataFrame({"job": job, "sample": s, "label": labels.loc[s].to_numpy(), "role": role})
                        for s, role in ((ids, "train"), (v, "predict"))]
    imp, _ = fit_rf(dataset.abundance, pd.concat(samples, ignore_index=True), pd.DataFrame(params), work_dir,
                    rf_run_args, "lr_cv")
    return {tuple(job.split("|")): list(select_ds(g.set_index("feature").mda, clr, dataset.subset(t_rf[job]),
                                                  str(rf_setting["cut"])).index)
            for job, g in imp.groupby("job")}


def cv_tune_lr(dataset: Dataset,
               features: list[str],
               out_dir: Path,
               Cs: list[float],
               types: list[str],
               repeats: int = 3,
               k: int = 5,
               fold_seed: int = 42,
               max_iter: int = 5000,
               rf_setting: dict | None = None,
               rf_run_args=None) -> pd.DataFrame:
    """CV of the LR (models/lr.py) over every C, on each type's training split (the folds of cv_tune_rf). Ranked per
    type by the mean validation AUROC (ties: lower SD, smaller C). Writes cv_folds.csv and cv_summary.csv; returns
    the summary.

    rf_setting (the setting.json of fit_rf: Type, prevalence, iqr, ntree, mtry, cut): the DS of every fold come from a
    fold forest that never saw the fold's validation groups (_lr_fold_ds), so no validation sample takes part in
    choosing the LR's features. None: the given features in every fold (they were chosen with all training samples,
    so the CV AUROC is optimistic when the LR's samples overlap the RF's).
    """
    clr = to_clr(dataset.abundance)
    trains = {typ: dataset.train_test(typ)[0] for typ in types}
    folds = {typ: Dataset.folds(trains[typ], k, repeats, fold_seed) for typ in types}
    if rf_setting is None:
        x = lr_features(dataset.abundance, features)
        fold_ds = None
    else:
        fold_ds = _lr_fold_ds(dataset, folds, rf_setting, rf_run_args, out_dir / "r_work", clr)
    rows = []
    for typ in types:
        y = trains[typ].y
        for fold, (t, v) in folds[typ].items():
            if fold_ds is not None:
                feats = fold_ds[(typ, fold)]
                if not feats:
                    raise ValueError(f"{typ} {fold}: the fold forest has no DS at cut {rf_setting['cut']}")
                x = clr.loc[feats].T
            n_ds = x.shape[1]
            for C in Cs:
                prob = make_lr(C, max_iter).fit(x.loc[t], y.loc[t]).predict_proba(x.loc[v])[:, 1]
                rows.append({"Type": typ, "repeat": fold.split("f")[0], "fold": fold, "C": C, "n_ds": n_ds,
                             "auroc": roc_auc_score(y.loc[v], prob)})
    cv_folds = pd.DataFrame(rows)
    summary = (cv_folds.groupby(["Type", "C"])
               .agg(auroc_mean=("auroc", "mean"), auroc_median=("auroc", "median"), auroc_sd=("auroc", "std"),
                    n_folds=("auroc", "count"), n_ds_mean=("n_ds", "mean"))
               .reset_index()
               .sort_values(["Type", "auroc_mean", "auroc_sd", "C"], ascending=[True, False, True, True]))
    summary["rank"] = summary.groupby("Type").cumcount() + 1
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_folds.to_csv(out_dir / "cv_folds.csv", index=False)
    summary.to_csv(out_dir / "cv_summary.csv", index=False)
    return summary

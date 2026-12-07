import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import data_file, load_config, results_dir, split_column
from .data import Dataset, load_counts, read_table
from .index import Index
from .models.lr import lr_features
from .training.cv import RF_PARAMS, cv_tune_lr, cv_tune_rf
from .training.refit import choose, given_choices, refit_lr, refit_rf

TYPES = ["Mucosa", "Saliva", "Mix"]
SEARCH_ARGS = "search_args.json"


def get_parser(cfg: dict) -> argparse.ArgumentParser:
    rf, cv, ds, lr, out = cfg["rf"], cfg["cv"], cfg["ds"], cfg["lr"], results_dir(cfg)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="extra TOML overriding config/defaults.toml and local.toml")

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--counts", type=Path, default=data_file(cfg, "counts"), help="raw counts, taxa x samples")
    data.add_argument("--metadata", type=Path, default=data_file(cfg, "metadata"), help="metadata, samples x fields")
    data.add_argument("--label", default="Status", help="label column of the metadata")
    data.add_argument("--pos-label", default="OLP", help="label value of the positive class")
    data.add_argument("--split-column", default=split_column(cfg), help="train / test column (1 = train, 2 = test)")
    data.add_argument("--group", default=cv["group"], help="metadata column of the CV groups: samples with matching "
                                                           "profiles share an ID and stay on one side of every fold")

    r = argparse.ArgumentParser(add_help=False)
    r.add_argument("--min-count", type=int, default=rf["min_count"])
    r.add_argument("--seed", type=int, default=rf["seed"], help="set.seed before every forest")
    r.add_argument("--cores", type=int, default=rf["cores"])
    r.add_argument("--rscript", default=rf["rscript"], help='"docker" or a path to Rscript')
    r.add_argument("--docker-image", default=rf["docker_image"])

    folds = argparse.ArgumentParser(add_help=False)
    folds.add_argument("--k", type=int, default=cv["k"])
    folds.add_argument("--repeats", type=int, default=cv["repeats"])
    folds.add_argument("--fold-seed", type=int, default=cv["fold_seed"])

    score = argparse.ArgumentParser(add_help=False)
    score.add_argument("--abundance", type=Path, default=data_file(cfg, "counts"), help="taxa x samples")
    score.add_argument("--unit", choices=["count", "clr"], default="count",
                       help="count: CLR = log(count + 0.5) - sample mean over all taxa; clr: the table is already CLR")

    p = argparse.ArgumentParser(prog="olp-index")
    sub = p.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("search_rf", parents=[common, data, r, folds], help="CV of RF settings x DS cuts")
    s.add_argument("--types", nargs="+", default=TYPES, choices=TYPES)
    s.add_argument("--prevalence", type=float, nargs="+", default=rf["prevalence"])
    s.add_argument("--iqr", type=float, nargs="+", default=rf["iqr"])
    s.add_argument("--ntree", type=int, nargs="+", default=rf["ntree"])
    s.add_argument("--mtry", type=int, nargs="+", default=rf["mtry"], help="0 = floor(sqrt(n features))")
    s.add_argument("--cuts", nargs="+", default=ds["cuts"], help="DS = MDA > cut, or topK (the K highest MDA)")
    s.add_argument("--min-cut", nargs="*", default=[], metavar="TYPE=CUT",
                   help="lowest MDA cut a type may choose (lower cuts are scored, not chosen)")
    s.add_argument("--output-dir", type=Path, default=out / "rf_search")
    s.add_argument("--dry-run", action="store_true", help="only count the forests")

    f = sub.add_parser("fit_rf", parents=[common, data, r], help="fit the chosen or a given RF setting, select the DS")
    f.add_argument("--search-dir", type=Path, default=out / "rf_search", help="search_rf output to refit from")
    f.add_argument("--types", nargs="+", choices=TYPES, help="default: the searched types (or all, with --cut)")
    f.add_argument("--prevalence", type=float, help="with --iqr, --ntree, --mtry, --cut: fit this setting instead")
    f.add_argument("--iqr", type=float)
    f.add_argument("--ntree", type=int)
    f.add_argument("--mtry", type=int)
    f.add_argument("--cut", help="DS cut of the given setting")
    f.add_argument("--output-dir", type=Path, default=out / "rf_fit")

    c = sub.add_parser("calc_index", parents=[common, score], help="index values from a ds.csv")
    c.add_argument("--ds", type=Path, required=True, help="DS table: feature (first column), direction "
                                                           "(OLP-enriched / control-enriched)")
    c.add_argument("--name", default="OLP_index", help="column of the index values")
    c.add_argument("--output", type=Path, default=out / "index_values.csv")

    s = sub.add_parser("search_lr", parents=[common, data, r, folds], help="CV of the LR's C on the CLR of a DS table")
    s.add_argument("--ds", type=Path, required=True, help="DS table (fit_rf's ds.csv): its features are the LR's; the "
                                                           "setting.json next to it gives the RF of the per-fold DS")
    s.add_argument("--fixed-ds", action="store_true",
                   help="use the --ds features in every fold instead of per-fold DS (no setting.json needed; the CV "
                        "AUROC is optimistic when the LR's samples overlap the RF's training samples)")
    s.add_argument("--types", nargs="+", default=TYPES, choices=TYPES, help="samples the LR is fitted on")
    s.add_argument("--C", type=float, nargs="+", default=lr["C"])
    s.add_argument("--max-iter", type=int, default=lr["max_iter"])
    s.add_argument("--output-dir", type=Path, default=out / "lr_search")

    f = sub.add_parser("fit_lr", parents=[common, data], help="fit the LR at the chosen or a given C")
    f.add_argument("--search-dir", type=Path, default=out / "lr_search", help="search_lr output to refit from")
    f.add_argument("--C", type=float, help="with --ds: fit this C instead")
    f.add_argument("--ds", type=Path, help="DS table (with --C; default: the one of the search)")
    f.add_argument("--types", nargs="+", choices=TYPES, help="default: the searched types (or all, with --C)")
    f.add_argument("--max-iter", type=int, default=lr["max_iter"])
    f.add_argument("--output-dir", type=Path, default=out / "lr_fit")

    c = sub.add_parser("calc_ps", parents=[common, score], help="P(OLP) from an lr_model.joblib")
    c.add_argument("--model", type=Path, required=True, help="fit_lr's lr_model.joblib")
    c.add_argument("--output", type=Path, default=out / "ps_values.csv")
    return p


def _load(args, p: argparse.ArgumentParser) -> Dataset:
    if args.counts is None or args.metadata is None:
        p.error("no data: set paths.data_dir in config/local.toml or pass --counts and --metadata")
    return load_counts(args.counts, args.metadata, args.split_column, args.label, args.pos_label, args.group)


def _save_args(args, **extra) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / SEARCH_ARGS).write_text(json.dumps({**vars(args), **extra}, indent=2, default=str))


def _read_abundance(args, p) -> pd.DataFrame:
    if args.abundance is None:
        p.error("no abundance: set paths.data_dir in config/local.toml or pass --abundance")
    abundance = read_table(args.abundance, encoding="utf-8-sig")
    abundance.columns = abundance.columns.astype(str)
    return abundance


def search_rf(args, p) -> None:
    min_cut = {t: float(c) for t, c in (x.split("=", 1) for x in args.min_cut)}
    dataset = None if args.dry_run else _load(args, p)
    if not args.dry_run:
        _save_args(args, min_cut=min_cut)
    cv_tune_rf(dataset, args.output_dir, {k: getattr(args, k) for k in RF_PARAMS}, args, args.types, args.cuts,
               min_cut, args.repeats, args.k, args.fold_seed, args.dry_run)


def fit_rf(args, p) -> None:
    given = [k for k in [*RF_PARAMS, "cut"] if getattr(args, k) is not None]
    if given and len(given) < len(RF_PARAMS) + 1:
        p.error(f"a given setting needs all of --{' --'.join([*RF_PARAMS, 'cut'])}")
    if given:
        choices = given_choices(args.types or TYPES, {k: getattr(args, k) for k in RF_PARAMS}, args.cut)
        chosen, min_cut = False, None
    else:
        search = json.loads((args.search_dir / SEARCH_ARGS).read_text())
        summary = pd.read_csv(args.search_dir / "cv_summary.csv", dtype={"cut": str, "param_id": str})
        types = args.types or search["types"]
        if missing := set(types) - set(summary.Type):
            p.error(f"{args.search_dir} has no CV results for {sorted(missing)}")
        choices = choose(summary, types)
        chosen, min_cut = True, search["min_cut"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = refit_rf(_load(args, p), choices, args.output_dir, args, chosen, min_cut)
    print(best.drop(columns="param_id").to_string(index=False))
    print(f"-> {args.output_dir}")


def calc_index(args, p) -> None:
    index = Index.from_ds(read_table(args.ds, encoding="utf-8-sig"), args.name)
    values = index.calc(_read_abundance(args, p), unit=args.unit).rename_axis("sample")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.output)
    print(f"{len(values)} samples, {values.n_markers_in_table.iloc[0]} / {len(index.markers)} markers in the table "
          f"-> {args.output}")


def _ds_features(path: Path) -> list[str]:
    return list(read_table(path, encoding="utf-8-sig").index)


def _rf_setting(ds: Path, p) -> dict:
    """The RF setting and cut of a fit_rf DS table, from the setting.json next to it."""
    path = ds.parent / "setting.json"
    if not path.exists():
        p.error(f"no {path}: per-fold DS need fit_rf's setting.json next to the DS table (or pass --fixed-ds)")
    setting = json.loads(path.read_text())
    if missing := [k for k in ["Type", *RF_PARAMS, "cut"] if k not in setting]:
        p.error(f"{path} lacks {missing}")
    return setting


def search_lr(args, p) -> None:
    rf_setting = None if args.fixed_ds else _rf_setting(args.ds, p)
    _save_args(args, rf_setting=rf_setting)
    summary = cv_tune_lr(_load(args, p), _ds_features(args.ds), args.output_dir, args.C, args.types,
                         args.repeats, args.k, args.fold_seed, args.max_iter, rf_setting, args)
    print(summary[summary["rank"] <= 3].round(3).to_string(index=False))
    print(f"-> {args.output_dir}")


def fit_lr(args, p) -> None:
    if args.C is not None and args.ds is None:
        p.error("a given C needs --ds")
    if args.C is not None:
        ds, chosen = args.ds, False
        choices = {typ: pd.Series({"C": args.C}) for typ in args.types or TYPES}
    else:
        search = json.loads((args.search_dir / SEARCH_ARGS).read_text())
        summary = pd.read_csv(args.search_dir / "cv_summary.csv")
        types = args.types or search["types"]
        if missing := set(types) - set(summary.Type):
            p.error(f"{args.search_dir} has no CV results for {sorted(missing)}")
        best = summary[summary["rank"] == 1].set_index("Type")
        ds, chosen = args.ds or Path(search["ds"]), True
        choices = {typ: best.loc[typ] for typ in types}
    best = refit_lr(_load(args, p), _ds_features(ds), choices, args.output_dir, chosen, args.max_iter)
    print(best.to_string(index=False))
    print(f"-> {args.output_dir}")


def calc_ps(args, p) -> None:
    model = joblib.load(args.model)
    x = lr_features(_read_abundance(args, p), list(model.feature_names_in_), args.unit)
    values = pd.DataFrame({"prob": model.predict_proba(x)[:, 1]}, index=x.index.rename("sample"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.output)
    print(f"{len(values)} samples -> {args.output}")


def main(argv: list[str] | None = None) -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    p = get_parser(load_config(pre.parse_known_args(argv)[0].config))
    args = p.parse_args(argv)
    modes = {"search_rf": search_rf, "fit_rf": fit_rf, "calc_index": calc_index, "search_lr": search_lr, "fit_lr": fit_lr,
             "calc_ps": calc_ps}
    modes[args.mode](args, p)


if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from pathlib import Path
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple, Union, Literal
import warnings


def _validate_data(dataset: "Dataset"):
    # check whether the input data got any problem, I separate this since I don't want to keep the dataset class simple (easier to maintain)

    if dataset.label_name not in dataset.metadata.columns:
        raise ValueError(f"Label column '{dataset.label_name}' not found in metadata")

    if dataset.on_mismatch not in ("raise", "intersection"):
            raise ValueError(f"on_mismatch should be 'raise' or 'intersection', got '{dataset.on_mismatch}'")
    if dataset.abundance.columns.has_duplicates:
        raise ValueError("Duplicated sample IDs in abundance")
    if dataset.metadata.index.has_duplicates:
        raise ValueError("Duplicated sample IDs in metadata")

    only_abundance = dataset.abundance.columns.difference(dataset.metadata.index)
    only_metadata = dataset.metadata.index.difference(dataset.abundance.columns)
    if len(only_abundance) > 0 or len(only_metadata) > 0:
        msg = (f"{len(only_abundance)} samples only in abundance (e.g. {list(only_abundance[:5])}), "
                f"{len(only_metadata)} samples only in metadata (e.g. {list(only_metadata[:5])})")
        if dataset.on_mismatch == "raise":
            raise ValueError(msg)
        # keep the shared samples, in abundance order
        samples = dataset.abundance.columns[dataset.abundance.columns.isin(dataset.metadata.index)]
        if len(samples) == 0:
            raise ValueError(f"No shared samples between abundance and metadata: {msg}")
        warnings.warn(f"{msg}; using the {len(samples)} shared samples")
        dataset.abundance = dataset.abundance.loc[:, samples]

    samples = dataset.abundance.columns

    if dataset.sample_order == "metadata":
        samples = dataset.metadata.index[dataset.metadata.index.isin(dataset.abundance.columns)]
        dataset.abundance = dataset.abundance.loc[:, samples]
    elif dataset.sample_order == "abundance":
        samples = dataset.abundance.columns
    else:
        raise ValueError(f"sample_order should be 'abundance' or 'metadata', got '{dataset.sample_order}'")

    # align metadata to the sample order of abundance
    dataset.metadata = dataset.metadata.loc[samples]


@dataclass
class Dataset:
    abundance: pd.DataFrame
    metadata: pd.DataFrame
    split_column: str
    label_name: str = "Status"
    pos_label: Optional[str] = "OLP"
    on_mismatch: str = "raise"
    classes: Optional[np.ndarray] = None
    sample_order: str = "abundance"
    clr_pseudocount: float = 0.5
    group: str = "profile_match_id"   # metadata column of the CV / split groups (samples with matching profiles)

    def __post_init__(self):
        _validate_data(self)
        if self.classes is None:
            self.classes = self._infer_classes()

    @property
    def X(self) -> pd.DataFrame:
        # samples x features, ready for sklearn
        return self.abundance.T

    @property
    def y(self) -> pd.Series:
        # labels encoded as 0..n_classes-1 following self.classes (pos_label -> 1)
        y = pd.Index(self.classes).get_indexer(self.metadata[self.label_name])
        if (y < 0).any():  # https://pandas.pydata.org/docs/reference/api/pandas.Index.get_indexer.html (return -1 if can't find)
            raise ValueError(f"Label values not in classes {list(self.classes)}")
        return pd.Series(y, index=self.metadata.index)

    def _infer_classes(self) -> np.ndarray:
        labels = np.unique(self.metadata[self.label_name].to_numpy())
        if self.pos_label is None:
            return labels
        if len(labels) != 2:
            raise ValueError(f"pos_label needs a binary label, got {len(labels)} values in '{self.label_name}': "
                             f"{list(labels)}")
        # compare as strings, e.g. pos_label "1" from the command line vs. a numeric label column
        is_pos = np.array([str(label) == str(self.pos_label) for label in labels])
        if not is_pos.any():
            raise ValueError(f"pos_label '{self.pos_label}' not found in '{self.label_name}': {list(labels)}")
        return np.concatenate([labels[~is_pos], labels[is_pos]])

    def subset(self, samples) -> "Dataset":
        return replace(self, abundance=self.abundance.loc[:, samples], metadata=self.metadata.loc[samples])

    def where(self, **kwargs) -> "Dataset":   
        # samples with metadata[column] == value for every column=value given, e.g. where(Type="Mucosa")
        keep = np.ones(len(self.metadata), dtype=bool)
        for column, value in kwargs.items():
            keep &= (self.metadata[column] == value).to_numpy()
        return self.subset(self.metadata.index[keep])

    def of_type(self, typ: str) -> "Dataset":
        return self if typ == "Mix" else self.where(Type=typ)

    def train_test(self, typ: str) -> tuple["Dataset", "Dataset"]:
        d = self.of_type(typ)
        train, test = d.split_samples_by_column(self.split_column, "1", "2", others="exclude")
        return d.subset(train), d.subset(test)

    def sets(self, typ: str) -> pd.Series:
        """train / test / excluded for every sample of the type."""
        return self.of_type(typ).metadata[self.split_column].map({"1": "train", "2": "test"}).fillna("excluded")

    def split_samples_by_column(self,
                                column: str = "Split",
                                train_value: str = "train",
                                test_value: str = "test",
                                others: Literal["raise", "exclude"] = "raise") -> Tuple[pd.Index, pd.Index]:
        # returns the sample IDs of a pre-defined train / test split stored in a metadata column
        # others: samples with any other value -> "raise" an error, or "exclude" them (in neither set)
        assert others in ("raise", "exclude")

        if column not in self.metadata.columns:
            raise ValueError(f"Split column '{column}' not found in metadata")
        split = self.metadata[column]
        # match the values to the column dtype, e.g. "1" from the command line vs. a numeric column of 1 / 2
        if pd.api.types.is_numeric_dtype(split):
            try:
                train_value, test_value = float(train_value), float(test_value)
            except ValueError:
                raise ValueError(f"Split column '{column}' is numeric, but got train/test values "
                                 f"{train_value!r} / {test_value!r}")
        else:
            split = split.astype(str)
            train_value, test_value = str(train_value), str(test_value)
        unknown = split[~split.isin([train_value, test_value])]
        if len(unknown) > 0 and others == "exclude":
            print(f"{len(unknown)} samples with '{column}' not in {[train_value, test_value]} excluded "
                  f"(values {sorted(unknown.astype(str).unique())})")
        elif len(unknown) > 0:
            raise ValueError(f"{len(unknown)} samples have '{column}' not in {[train_value, test_value]}, "
                             f"e.g. {unknown.head().to_dict()}")
        return split.index[split == train_value], split.index[split == test_value]

    def grouped_kfold(self, k: int = 5, seed: int = 42, group: Optional[str] = None) -> List[Tuple[pd.Index, pd.Index]]:
        # (train, validation) sample IDs of k folds stratified by the label and grouped by metadata[group] (default
        # self.group; a group is never on both sides); shuffled: the folds depend on the sorted order of the group labels
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        idx = self.metadata.index
        return [(idx[tr], idx[va]) for tr, va in cv.split(idx, self.y, groups=self.metadata[group or self.group])]

    @staticmethod
    def folds(train: "Dataset", 
              k: int, 
              repeats: int, 
              seed: int) -> dict[str, tuple[pd.Index, pd.Index]]:
        # returns {"r<repeat>f<fold>": (fold training samples, validation samples)}
        
        """{"r<repeat>f<fold>": (fold training samples, validation samples)}: repeats x k folds, stratified by Status,
        grouped by train.group; repeat r (1-based) uses seed + r - 1."""
        return {f"r{r + 1}f{i + 1}": tv 
                for r in range(repeats) 
                for i, tv in enumerate(train.grouped_kfold(k, seed + r))}
    
    def get_cv_index_by_column(self, column: str = "Fold") -> List[Tuple[np.ndarray, np.ndarray]]:
        # pre-defined folds stored in a metadata column: each distinct value is held out once
        # this returns [(train set, test set), ..., n folds]
        if column not in self.metadata.columns:
            raise ValueError(f"Fold column '{column}' not found in metadata")
        folds = self.metadata[column]
        if folds.isna().any():
            raise ValueError(f"{folds.isna().sum()} samples have no value in fold column '{column}', "
                             f"e.g. {list(folds.index[folds.isna()][:5])}")
        values = folds.unique()
        if len(values) < 2:
            raise ValueError(f"Fold column '{column}' needs at least 2 distinct values, got {list(values)}")
        return [(np.flatnonzero(folds.to_numpy() != v), np.flatnonzero(folds.to_numpy() == v))
                for v in sorted(values, key=str)]


def read_table(file_path: Union[str, Path], encoding: Optional[str] = None, **kwargs) -> pd.DataFrame:
    # first column is used as index (feature IDs / sample IDs)
    suffix = Path(file_path).suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path, index_col=0, **kwargs)
    if suffix in (".csv", ".tsv", ".txt"):
        return pd.read_csv(file_path, index_col=0, sep="\t" if suffix != ".csv" else ",", encoding=encoding, **kwargs)
    raise ValueError(f"Unsupported file type '{suffix}': {file_path}")


def load_clr(clr_file_path: Union[str, Path],
             metadata_file_path: Union[str, Path],
             split_column: str,
             label_name: str = "Status",
             on_mismatch: str = "raise",
             pos_label: Optional[str] = "OLP") -> Dataset:
    data = read_table(clr_file_path)
    metadata = read_table(metadata_file_path)
    data.columns = data.columns.astype(str)
    metadata.index = metadata.index.astype(str)
    return Dataset(abundance=data, metadata=metadata, split_column=split_column, label_name=label_name,
                   on_mismatch=on_mismatch, pos_label=pos_label)


def load_counts(counts_file_path: Union[str, Path],
                metadata_file_path: Union[str, Path],
                split_column: str,
                label_name: str = "Status",
                pos_label: Optional[str] = "OLP",
                group: str = "profile_match_id") -> Dataset:
    # raw counts (taxa x samples) + metadata read as strings, in the metadata's sample order; metadata samples
    # without counts are dropped (warning); samples without a `group` value form their own group
    counts = read_table(counts_file_path, encoding="utf-8-sig")
    counts.columns = counts.columns.astype(str)
    metadata = read_table(metadata_file_path, encoding="utf-8-sig", dtype=str)
    if group not in metadata:
        warnings.warn(f"metadata has no group column '{group}': every sample is its own group. The CV folds (and so "
                      f"the chosen settings, DS and scores) will differ from the published results; set [cv] group "
                      f"or --group to the column of samples with matching profiles to reproduce them", stacklevel=2)
        metadata[group] = metadata.index
    metadata[group] = metadata[group].fillna(pd.Series(metadata.index, index=metadata.index))
    return Dataset(abundance=counts, metadata=metadata, split_column=split_column, label_name=label_name,
                   on_mismatch="intersection", pos_label=pos_label, sample_order="metadata", group=group)

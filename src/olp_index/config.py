import os
import sys
import tomllib
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[2]  # repository root
CONFIG_DIR = ROOT / "config"



def load_config() -> dict:
    cfg = tomllib.loads((CONFIG_DIR / "defaults.toml").read_text())
    local = CONFIG_DIR / "local.toml"
    if local.exists():
        cfg = _merge(cfg, tomllib.loads(local.read_text()))
    for key, var in ENV.items():
        if os.environ.get(var):
            cfg["paths"][key] = os.environ[var]
    return cfg


@dataclass(frozen=True)
class Settings:
    split: dict
    cv: dict
    rf: dict
    ds: dict
    lr: dict
    smdi: dict
    report: dict

    @classmethod
    def load(cls, path: Path = DEFAULT_SETTINGS) -> Settings:
        return cls(**tomllib.loads(Path(path).read_text()))

    @property
    def split_column(self) -> str:
        a, b = self.split["ratio"].split(":")
        return f"split_{a}_{b}"

    @property
    def test_fraction(self) -> float:
        a, b = map(int, self.split["ratio"].split(":"))
        return b / (a + b)

    @property
    def cuts(self) -> list[str]:
        return [str(c) for c in self.ds["cuts"]]

    def rf_grid(self) -> pd.DataFrame:
        """Every RF setting (prevalence x iqr x ntree x mtry), numbered p000, p001, ..."""
        grid = pd.DataFrame(list(itertools.product(*(self.rf[k] for k in RF_PARAMS))), columns=RF_PARAMS)
        grid.insert(0, "param_id", [f"p{i:03d}" for i in range(len(grid))])
        return grid

    def lr_grid(self) -> dict[str, dict]:
        """{name: {"regularization": ridge | lasso, "C": ...}} of the C grid, penalties of [lr] penalties only."""
        path = Path(self.lr["grid"])
        params = json.loads((path if path.is_absolute() else ROOT / path).read_text())["params"]
        return {k: v for k, v in params.items() if v["regularization"] in self.lr["penalties"]}
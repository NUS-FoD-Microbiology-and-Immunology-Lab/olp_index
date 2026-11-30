from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union, Literal


@dataclass
class Index:
    dys_markers: List[str]
    norm_markers: List[str]

    def calc(self, 
             values: pd.Series, 
             unit: Literal["count", "clr"]):

        assert unit in ("count", "clr")

        
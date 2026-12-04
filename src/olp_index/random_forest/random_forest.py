import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..config import RF_PARAMS


R_SCRIPT = Path(__file__).with_name("R/tune_RF.R")



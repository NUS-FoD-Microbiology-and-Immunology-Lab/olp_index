import shlex
import subprocess
import shutil
from pathlib import Path
from typing import Tuple

import pandas as pd

HERE = Path(__file__).resolve().parent
R_SCRIPT = HERE / "tune_RF.R"


def fit_rf(counts, 
           samples: pd.DataFrame, 
           params: pd.DataFrame, 
           work_dir: Path, 
           run_args, 
           tag: str,
           save_models: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit one forest per params row in R
    With save_models = True, row i (1-based) is saved as <tag>_model_<i>.rds.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    used = list(dict.fromkeys(samples["sample"]))
    counts[used].to_csv(work_dir / "counts.csv")
    samples.to_csv(work_dir / f"{tag}_samples.csv", index=False)
    params.to_csv(work_dir / f"{tag}_params.csv", index=False)
    shutil.copy(R_SCRIPT, work_dir)
    rargs = [f"{tag}_samples.csv", 
             f"{tag}_params.csv", 
             tag, 
             str(run_args.min_count), 
             str(run_args.seed), 
             str(run_args.cores),
             "1" if save_models else "0"]
    if run_args.rscript == "docker":
        inner = ("cd /work && " + shlex.join(["Rscript", "tune_RF.R", "counts.csv", *rargs]))
        cmd = ["docker", "run", "--rm", "-v", f"{work_dir.resolve()}:/work", run_args.docker_image, "bash", "-c", inner]
        cwd = None
    else:
        cmd, cwd = [run_args.rscript, R_SCRIPT.name, "counts.csv", *rargs], work_dir
    print(f"running {len(params)} random forests in R ({run_args.cores} cores) ...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    print(res.stdout.strip())
    if res.returncode:
        raise RuntimeError(f"R failed:\n{res.stderr[-3000:]}")
    return pd.read_csv(work_dir / f"{tag}_importance.csv"), pd.read_csv(work_dir / f"{tag}_pred.csv")
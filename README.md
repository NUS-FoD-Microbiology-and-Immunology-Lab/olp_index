# OLP Index

## Install

```bash
git clone https://github.com/qwerty239qwe/olp_index.git
cd olp_index
uv sync
docker build -t olp-rf:1.0 docker/
cp config/local.example.toml config/local.toml   # set data_dir and results_dir
```

Defaults are in `config/defaults.toml`. Run `uv run olp-index <step> -h` for all options.

## Steps to reproduce the results

1. Search RF

   ```bash
   uv run olp-index search_rf
   ```

2. Fit RF (default: the best setting from step 1)

   ```bash
   uv run olp-index fit_rf
   ```

3. Calculate the OLP index

   ```bash
   uv run olp-index calc_index --ds results/rf_fit/final/mucosa/ds.csv --abundance counts.csv
   ```

4. Search LR

   ```bash
   uv run olp-index search_lr --ds results/rf_fit/final/mucosa/ds.csv
   ```

5. Fit LR (default: the best C from step 4)

   ```bash
   uv run olp-index fit_lr
   ```

6. Calculate the probability score

   ```bash
   uv run olp-index calc_ps --model results/lr_fit/mucosa/lr_model.joblib --abundance counts.csv
   ```

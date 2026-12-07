# OLP Index

## Install
Please make sure [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/), and [Docker](https://docs.docker.com/get-started/get-docker/) are installed.

```bash
git clone https://github.com/qwerty239qwe/olp_index.git
cd olp_index
uv sync
docker build -t olp-rf:1.0 docker/
cp config/local.example.toml config/local.toml   # set data_dir (results_dir = "results": the paths below)
```

Defaults are in `config/defaults.toml`. Run `uv run olp-index <step> -h` for all options.

## Input files

Put both files in `data_dir` (file names set in `config/local.toml`):

- `counts.csv`: raw counts, taxa (rows) x samples (columns). First column = taxon names.
- `metadata.csv`: one row per sample. First column = sample ID (as in the count table's header).

  | column | content |
  |---|---|
  | `#SampleID` | sample ID |
  | `Status` | `OLP` / `Control` |
  | `Type` | `Mucosa` / `Saliva` (the combined analyses use both) |
  | `BioProject` | source project / batch |
  | `profile_match_id` | samples with matching sequencing profiles share an ID. |
  | `split_75_25` | `1` = training, `2` = test, `0` = excluded |
  | `Country`, `Group` | descriptive only, not used by the code |

## Steps to reproduce the results

1. Search RF (grid search, cv)

   ```bash
   uv run olp-index search_rf --config config/local.toml
   ```

2. Fit RF (default: the best setting from step 1)

   ```bash
   uv run olp-index fit_rf --config config/local.toml
   ```

3. Calculate the OLP index (fig3 and fig5)

   ```bash
   # mucosal index
   uv run olp-index calc_index --config config/local.toml --ds results/rf_fit/final/mucosa/ds.csv  --name mucosa_index --output results/index_values_mucosa.csv

   # salivary index
   uv run olp-index calc_index --config config/local.toml --ds results/rf_fit/final/saliva/ds.csv --name saliva_index --output results/index_values_saliva.csv

   # combination index
   uv run olp-index calc_index --config config/local.toml --ds results/rf_fit/final/mix/ds.csv --name mix_index --output results/index_values_mix.csv
   ```

4. Search LR (grid search, cv)

   ```bash
   # Mucosal DS -> LR tuned on mucosa / saliva / combined samples
   uv run olp-index search_lr --config config/local.toml --ds results/rf_fit/final/mucosa/ds.csv --types Mucosa Saliva Mix --output-dir results/lr_search_mucosaDS

   # Salivary DS -> LR tuned on mucosa / saliva / combined samples
   uv run olp-index search_lr --config config/local.toml --ds results/rf_fit/final/saliva/ds.csv --types Mucosa Saliva Mix --output-dir results/lr_search_salivaDS

   # Combination index DS -> LR tuned on mucosa / saliva / combined samples
   uv run olp-index search_lr --config config/local.toml --ds results/rf_fit/final/mix/ds.csv --types Mucosa Saliva Mix --output-dir results/lr_search_mixDS
   ```

5. Fit LR (default: the best C from step 4)

   ```bash
   # refit with the best C found:
   # LRs using mucosal DS
   uv run olp-index fit_lr --config config/local.toml --search-dir results/lr_search_mucosaDS --output-dir results/lr_fit_mucosaDS

   # LRs using salivary DS
   uv run olp-index fit_lr --config config/local.toml --search-dir results/lr_search_salivaDS --output-dir results/lr_fit_salivaDS

   # LRs using combination index DS
   uv run olp-index fit_lr --config config/local.toml --search-dir results/lr_search_mixDS --output-dir results/lr_fit_mixDS
   ```

6. Calculate the probability score (fig 4)

   ```bash
   # For fig 4a and 4c, mucosa DS + mucosa LR
   uv run olp-index calc_ps --config config/local.toml --model results/lr_fit_mucosaDS/mucosa/lr_model.joblib --output results/ps_values_mucosaDS_mucosaLR.csv

   # For fig 4b and 4d, saliva DS + saliva LR
   uv run olp-index calc_ps --config config/local.toml --model results/lr_fit_salivaDS/saliva/lr_model.joblib --output results/ps_values_salivaDS_salivaLR.csv

   # For fig 4g and 4h mucosa DS + mix LR
   uv run olp-index calc_ps --config config/local.toml --model results/lr_fit_mucosaDS/mix/lr_model.joblib --output results/ps_values_mucosaDS_mixLR.csv

   # For fig 4i and 4j mix DS + mix LR
   uv run olp-index calc_ps --config config/local.toml --model results/lr_fit_mixDS/mix/lr_model.joblib --output results/ps_values_mixDS_mixLR.csv
   ```

Steps 3 and 6 score every sample of a count table (also new data). For the training / test samples, `fit_rf` and
`fit_lr` already write the values with `set`, `Status`, `Type` and `profile_match_id`:
`results/rf_fit/final/<type>/index.csv` and `results/lr_fit_<ds>DS/<type>/pred.csv`.


## Citation

This project is under revision. This section will be updated once it is officially published.
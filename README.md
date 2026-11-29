# AISE 4010 Course Project — Group 1

Day-ahead forecasting of Germany's hourly electricity load with the Open Power System Data time series package. The PyTorch models, training, hyperparameter search and analysis are all in `AISE4010_Project_Group01.ipynb`.

## Problem

Every hour, forecast the next 24 hours of national electricity load (MW) from the previous 168 hours of load and two calendar features (hour of day, day of week). Models are compared under one protocol: chronological 60/20/20 split, the same windows and the same metrics (MAE, RMSE). Stage 2 selects on validation only; the test set is used in Stage 3.

## Dataset

- Source: Open Power System Data, Time series package version 2020-10-06, https://doi.org/10.25832/time_series/2020-10-06
- File: `time_series_60min_singleindex.csv` (about 124 MB, not committed)
- Target: `DE_load_actual_entsoe_transparency` in MW, hourly, 2015-01-01 to 2020-09-30 (UTC)

## Setup on Windows with NVIDIA CUDA

From the project folder in PowerShell, use Python 3.13 and an up-to-date NVIDIA driver. Create the project environment with `uv venv --python 3.13` if `.venv` does not already exist.

```powershell
nvidia-smi
uv pip install --python .\.venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda').item())"
```

The check prints the GPU name and `1.0`. In your notebook editor, select `.venv/Scripts/python.exe` as the kernel and run all cells. The CUDA cell requires GPU access by default. For a CPU-only run, install `requirements.txt` and set `REQUIRE_CUDA = False`.

## Data

The notebook downloads the CSV into `data/` on its first run. See `data/README.md` to place it by hand.

## Run Order

1. Open `AISE4010_Project_Group01.ipynb`.
2. Restart the kernel and run all cells top to bottom.

Training time depends on the device and model. Section 13 allows up to 120 minutes for search, plus the confirmation run. Section 10 reloads the selected model and checks its forecasts.

## Outputs

The PyTorch run writes model checkpoints (`.pt`), validation tables and run metadata to `artifacts/pytorch/`. The exported models contain architecture settings and weights and can be loaded with the notebook's `load_model(path, device)` function.

After an interruption, run the notebook from the top with the same data and settings. Training resumes at the last completed epoch for each model. Hyperband reuses its completed trial rounds. To force a fresh run, move `artifacts/pytorch/` aside before rerunning.

## Checkpoints

| Stage | Lab | Commit |
|---|---|---|
| Stage 1: baselines, MLP, CNN, grid search | Lab 6 | `cd99270` (added after the demo, when the group repo was created) |
| Stage 2: RNN, LSTM, GRU, TCN, grid search | Lab 9 | `94ac4fd` |
| Stage 3: Transformer, HPO, final test, analysis | Lab 11 | record the hash before the demo |

# AISE 4010 Course Project — Group 1

Day-ahead forecasting of Germany's hourly electricity load with the Open Power System Data time series package. The PyTorch models, training, hyperparameter search and analysis are all in `AISE4010_Project_Group01.ipynb`.

## Problem

Every hour, forecast the next 24 hours of national electricity load (MW) from the previous 168 hours of load and two calendar features (hour of day, day of week). Models are compared under one protocol: chronological 60/20/20 split, the same windows and the same metrics (MAE and RMSE, plus MAPE and MASE on test). Models are selected on validation only; the test set is used once, in Stage 3.

## Dataset

- Source: Open Power System Data, Time series package version 2020-10-06, https://doi.org/10.25832/time_series/2020-10-06
- File: `time_series_60min_singleindex.csv` (about 130 MB, not committed)
- Target: `DE_load_actual_entsoe_transparency` in MW, hourly, 2015-01-01 to 2020-09-30 (UTC)

## Setup on Windows with NVIDIA CUDA

From the project folder in PowerShell, use Python 3.13 and an up-to-date NVIDIA driver. Create the project environment with `uv venv --python 3.13` if `.venv` does not already exist.

```powershell
nvidia-smi
uv pip install --python .\.venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda').item())"
```

The check prints the GPU name and `1.0`. In your notebook editor, select `.venv/Scripts/python.exe` as the kernel. The CUDA cell requires GPU access by default.

## Setup on macOS, Linux or a CPU

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Select `.venv/bin/python` as the kernel and set `REQUIRE_CUDA = False` in the CUDA cell. The saved Hyperband searches are keyed to the device and PyTorch version that ran them (CUDA, PyTorch 2.11.0+cu128), so on another setup Section 13 searches again, up to 60 minutes per model family.

## Data

The notebook downloads the CSV into `data/` on its first run. See `data/README.md` to place it by hand.

## Run Order

1. Set up the environment above and select it as the notebook kernel.
2. Open `AISE4010_Project_Group01.ipynb`. Leave `USE_SAVED = True` (Section 7.1) and `RUN_FINAL_TEST = True` (Settings).
3. Restart the kernel and run all cells top to bottom.

**Expected runtime.** With the saved models and searches on the CUDA setup, a full run takes about TBD minutes on an NVIDIA RTX 5060 (measured on the final run). A full retrain (`USE_SAVED = False` and a new `ARTIFACTS` directory) takes about 2.5 hours on the same GPU: 121 minutes of Hyperband searches and 29 minutes for the 28 training runs.

Training time depends on the device and model. Section 13 allows up to 60 minutes per neural model family, plus seven confirmation runs. Completed searches and trial rounds are reused on rerun. Section 13.2 trains the two tuned leaders at two more seeds (about 7 minutes on the GPU). Section 13.3 locks the final model, records its checkpoint hash in `final_config.json`, then reloads it and checks its forecasts.

## Held-out evaluation and dataset reset

Section 13 compares the original and tuned neural models on validation. Section 14 scores every validation candidate and the traditional baselines once on test, with the selected finalist marked. `RUN_FINAL_TEST = True` in Settings, so a full run reproduces the evaluation. The finalist is selected and locked before the test windows are built.

For further HPO, set `RUN_FINAL_TEST = False`. In an existing kernel, rerun Section 5 to clear test state and rebuild the training and validation windows. To restore the original dataset and split after an experiment, rerun Sections 2–5 with the original CSV and split settings, then rerun downstream setup. The reset preserves checkpoints and search progress. If an experiment needs fresh training with different data, use a separate `ARTIFACTS` directory and set `USE_SAVED = False` in Section 7.1.

## Outputs

The PyTorch run writes model checkpoints (`.pt`), validation tables and run metadata to `artifacts/pytorch/`. The exported models contain architecture settings and weights and can be loaded with the notebook's `load_model(path, device)` function.

After an interruption, run the notebook from the top with the same data and settings. Training resumes at the last completed epoch for each model. Hyperband reuses its completed trial rounds. To force a fresh run, move `artifacts/pytorch/` aside before rerunning.

## Checkpoints

| Stage | Lab | Commit |
|---|---|---|
| Stage 1: baselines, MLP, CNN, grid search | Lab 6 | `cd99270` (added after the demo, when the group repo was created) |
| Stage 2: RNN, LSTM, GRU, TCN, grid search | Lab 9 | `94ac4fd` |
| Stage 3: Transformer, HPO, final test, analysis | Lab 11 | to be confirmed |
| Final submission | — | TBD |

Section 19 of the notebook describes what each stage added and what changed between stages.

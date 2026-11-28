# AISE 4010 Course Project — Group 1

Day-ahead forecasting of Germany's hourly electricity load with the Open Power System Data time series package. All modelling, analysis and figures live in one notebook, `AISE4010_Project_Group01.ipynb`.

## Problem

Every hour, forecast the next 24 hours of national electricity load (MW) from the previous 168 hours of load and two calendar features (hour of day, day of week). Models are compared under one protocol: chronological 60/20/20 split, the same windows and the same metrics (MAE, RMSE). Stage 2 selects on validation only; the test set is used in Stage 3.

## Dataset

- Source: Open Power System Data, Time series package version 2020-10-06, https://doi.org/10.25832/time_series/2020-10-06
- File: `time_series_60min_singleindex.csv` (about 124 MB, not committed)
- Target: `DE_load_actual_entsoe_transparency` in MW, hourly, 2015-01-01 to 2020-09-30 (UTC)

## Setup

```bash
pip install -r requirements.txt
```

On Google Colab, skip the install except for `pip install keras-tuner`, which Section 13 needs; the preinstalled TensorFlow, scikit-learn and pandas are enough. A GPU is not needed.

### NVIDIA CUDA on Windows

Run TensorFlow in Ubuntu on WSL2. After installing WSL2 and completing Ubuntu's first launch, open Ubuntu and run the following commands from the project folder. The TensorFlow extra installs the matching CUDA and cuDNN libraries into a Linux virtual environment.

```bash
nvidia-smi
sudo apt-get update
sudo apt-get install -y python3-venv
python3 -m venv ~/.venvs/aise4010-cuda
source ~/.venvs/aise4010-cuda/bin/activate
python -m pip install -r requirements.txt 'tensorflow[and-cuda]==2.20.0' jupyterlab
python - <<'PY'
import tensorflow as tf

tf.config.set_soft_device_placement(False)
with tf.device("/GPU:0"):
    matrix = tf.ones((64, 64))
    result = tf.matmul(matrix, matrix)
print(result.device, result.numpy()[0, 0])
PY
python -m jupyter lab
```

The check should print a device ending in `GPU:0` and a value of `64.0`. Open the notebook through this JupyterLab session, select its Python kernel, and set `REQUIRE_CUDA = True` in the CUDA cell below Settings before running the notebook.

## Data

The notebook downloads the CSV into `data/` on its first run. See `data/README.md` to place it by hand.

## Run Order

1. Open `AISE4010_Project_Group01.ipynb`.
2. Restart the kernel and run all cells top to bottom.

Expected runtime: about two hours on a laptop CPU, most of it model training in Sections 7 and 8. The first run of Section 13 adds about five hours of hyperparameter search plus one confirmation run; later runs load the saved results. The smoke test in Section 10 reloads the saved model and checks its forecasts in a few seconds.

## Outputs

`artifacts/` holds the selected model (`best_model.keras`), its configuration and scaling values (`final_config.json`), the grid search table (`grid_results.csv`) and the validation comparison table (`validation_comparison.csv`). Section 13 adds the Hyperband trials (`hpo_trials.csv`), the winning configuration (`hpo_best.json`) and its confirmation run (`hpo_best_model.keras`, `hpo_best_run.json`). When these files exist, Section 13 loads them instead of searching again. Keras Tuner's trial checkpoints go to `hpo/`, which is not committed.

## Checkpoints

| Stage | Lab | Commit |
|---|---|---|
| Stage 1: baselines, MLP, CNN, grid search | Lab 6 | `cd99270` (added after the demo, when the group repo was created) |
| Stage 2: RNN, LSTM, GRU, TCN, grid search | Lab 9 | `94ac4fd` |
| Stage 3: Transformer, HPO, final test, analysis | Lab 11 | record the hash before the demo |

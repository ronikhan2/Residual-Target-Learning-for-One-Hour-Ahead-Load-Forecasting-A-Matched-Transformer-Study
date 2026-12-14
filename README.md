# Residual-Target Learning for One-Hour-Ahead Load Forecasting: A Matched Transformer Study

Code, data and result tables for the paper. The study compares a Direct Transformer (predicts absolute demand) with a
Residual-Target Transformer (RTT, predicts the hourly change and adds it to the last observed demand) under a matched design
(same architecture, 85,745 parameters, same data, same training protocol) on the PGCB (Bangladesh) hourly series.

## Data
`data/PGCB_date_power_demand.xlsx` is the publicly available PGCB hourly series (92,650 rows, 2015-04-19 to 2025-06-17).
Chronological split by target timestamp: train up to 2022-12-31, validation 2023, locked evaluation 2024-01-01 to 2025-06-17 12:00.
Scaling uses the training period only.

## Layout
| Path | Content |
|---|---|
| `src/rtt_lib.py` | Shared library (data pipeline, models, training, metrics). Copy of the library text embedded in every stage script. |
| `scripts/stage1_reproduction.py` | Data quality, Direct Transformer, RTT, LSTM, persistence (3 seeds) |
| `scripts/stage2_baselines.py` | Naive, seasonal-change, Ridge, AR-Ridge, XGBoost baselines |
| `scripts/stage3a_controls.py` | Direct + anchor-skip control |
| `scripts/stage3b_sensitivity.py` | One-factor sensitivity (learning rate, dropout, patience, loss) |
| `scripts/stage3c_tuned_pair.py` | Validation-selected (tuned) Direct and RTT pair |
| `scripts/stage4_analysis.py` | Paired inference (block bootstrap, Newey-West), regimes, diagnostics |
| `scripts/stage5_multihorizon.py` | 3 h and 6 h matched comparison |
| `scripts/stage6_tables_figures.py` | Recomputes every table and figure from saved predictions (no training) |
| `results/tables/` | Final LaTeX tables of the paper |
| `results/figures/` | Final figures (PNG 300 dpi and PDF) |

## How to run
Each script under `scripts/` is a self-contained single cell (library text plus run code), written for Kaggle:
paste one script per cell and run in the order Stage 1 to Stage 6. Paths such as `/kaggle/input/...` and `/kaggle/working/...`
are set at the top of each script; change them to run elsewhere. Stages 2 to 6 read the outputs of earlier stages
(prediction `.npy` files and `index.npz`); attach those outputs as inputs.

Reproducibility notes:
- Seeds 17, 42, 73; reported values are 3-seed means, std over seeds with ddof = 1.
- GPU training is not bit-wise deterministic: re-running a stage with the same seed changes the numbers slightly.
  The released prediction files (see below) are the frozen basis of every number in the paper; Stage 6 reproduces all tables
  and figures from them without any training.
- Software: Python 3, TensorFlow 2.20, XGBoost, scikit-learn, SciPy, pandas (see `requirements.txt`).

## Predictions
Saved prediction files (`pred_*_{val,eval}.npy`) and `index*.npz` are released in the Zenodo archive: `<ZENODO DOI>`.

## Citation
See `CITATION.cff`.

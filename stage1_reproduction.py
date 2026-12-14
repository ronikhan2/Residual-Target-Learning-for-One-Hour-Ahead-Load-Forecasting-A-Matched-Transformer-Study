# ===== STAGE 1 (single cell): library + run. Paste all in ONE Kaggle cell and run =====
"""
rtt_lib.py  -  shared library for the RTT revision (Stage 1 onward).
Every later stage does:  from rtt_lib import *
Data pipeline follows Section 3.2 of the manuscript; models follow Sections 3.4-3.6.
"""
import os, glob, json, time
import numpy as np
import pandas as pd

SEEDS = [17, 42, 73]
FEATURES = ["demand_mw", "generation_mw", "load_shedding", "gas", "liquid_fuel",
            "coal", "hydro", "india_bheramara_hvdc", "india_tripura"]
LOOKBACK = 168
TRAIN_END = pd.Timestamp("2022-12-31 23:00")
VAL_START, VAL_END = pd.Timestamp("2023-01-01 00:00"), pd.Timestamp("2023-12-31 23:00")
EVAL_START, EVAL_END = pd.Timestamp("2024-01-01 00:00"), pd.Timestamp("2025-06-17 12:00")


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def find_data_file(folder="/kaggle/input/datasets/mdronikhan/pgcbdatafile"):
    files = glob.glob(os.path.join(folder, "**", "*.xlsx"), recursive=True) + \
            glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No xlsx/csv found under {folder}")
    return files[0]


def load_raw(path):
    df = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path, parse_dates=["datetime"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def harmonise(raw, log):
    """Hourly grid; off-grid dropped; identical duplicates collapsed; conflicting duplicates -> unavailable."""
    log["raw_rows"] = len(raw)
    on_grid = (raw["datetime"].dt.minute == 0) & (raw["datetime"].dt.second == 0)
    log["off_grid_rows_dropped"] = int((~on_grid).sum())
    num = [c for c in raw.columns if c not in ("datetime", "remarks")]
    d = raw.loc[on_grid, ["datetime"] + num].copy()
    log["on_grid_rows"] = len(d)

    dup_mask = d["datetime"].duplicated(keep=False)
    log["rows_in_duplicate_timestamps"] = int(dup_mask.sum())
    log["duplicate_timestamps"] = int(d.loc[dup_mask, "datetime"].nunique())
    # a timestamp is conflicting if its duplicates are not all identical on the feature columns
    nuniq = d.loc[dup_mask].groupby("datetime")[num].nunique(dropna=False).max(axis=1)
    conflicting = nuniq[nuniq > 1].index
    log["conflicting_timestamps_set_unavailable"] = int(len(conflicting))
    d = d.drop_duplicates(subset="datetime", keep="first").set_index("datetime")
    d.loc[d.index.isin(conflicting), num] = np.nan

    full = pd.date_range(d.index.min(), d.index.max(), freq="h")
    log["hourly_grid_length"] = len(full)
    d = d.reindex(full)
    d.index.name = "datetime"
    log["grid_hours_without_observation"] = int(d["demand_mw"].isna().sum())
    return d


def gross_error_screen(d, log):
    """Causal gross-error screening (Eq. 4). Thresholds = 0.999 quantile on the training period."""
    train_idx = d.index <= TRAIN_END
    flagged = pd.DataFrame(False, index=d.index, columns=FEATURES)
    neg = pd.DataFrame(False, index=d.index, columns=FEATURES)
    thr = {}
    clean = d.copy()
    for f in FEATURES:
        x = d[f].astype(float)
        neg[f] = x < 0
        x = x.where(~neg[f])                                  # negatives are invalid
        u = np.log1p(x)
        ref = u.shift(1).rolling(LOOKBACK, min_periods=24).median()   # preceding obs only
        s_loc = (u - ref).abs()
        prev = u.shift(1).where(u.shift(1).notna(), u.shift(2))        # most recent direct obs within 2 h
        s_jump = (u - prev).abs()
        t_loc = s_loc[train_idx].quantile(0.999)
        t_jump = s_jump[train_idx].quantile(0.999)
        thr[f] = (float(t_loc), float(t_jump))
        f_loc, f_jump = s_loc > t_loc, s_jump > t_jump
        both = s_loc.notna() & s_jump.notna()
        flag = np.where(both, f_loc & f_jump, np.where(s_loc.notna(), f_loc, np.where(s_jump.notna(), f_jump, False)))
        flagged[f] = flag.astype(bool) & x.notna()
        clean[f] = x.where(~flagged[f])
    log["gross_error_thresholds(loc,jump)"] = thr
    log["negative_values_invalid"] = {f: int(neg[f].sum()) for f in FEATURES}
    log["gross_error_flagged"] = {f: int(flagged[f].sum()) for f in FEATURES}
    direct = clean.notna()                                    # direct, unflagged observation
    return clean, direct


def causal_fill(clean, log):
    filled = clean.ffill(limit=2)
    log["values_filled_by_ffill(max2h)"] = {f: int((clean[f].isna() & filled[f].notna()).sum()) for f in FEATURES}
    log["remaining_missing_after_fill"] = {f: int(filled[f].isna().sum()) for f in FEATURES}
    return filled


def build_samples(filled, direct, log):
    """Sample validity (Eq. 6) and chronological partition by target timestamp t+1."""
    idx = filled.index
    N = len(idx)
    finite = filled[FEATURES].notna().all(axis=1).to_numpy()
    cs = np.concatenate([[0], np.cumsum(finite)])
    win_ok = np.zeros(N, bool)
    win_ok[LOOKBACK - 1:] = (cs[LOOKBACK:] - cs[:N - LOOKBACK + 1]) == LOOKBACK
    dd = direct["demand_mw"].to_numpy()
    valid = np.zeros(N, bool)
    valid[:-1] = win_ok[:-1] & dd[:-1] & dd[1:]
    tgt_time = idx.to_series().shift(-1)                      # timestamp t+1
    part = np.full(N, "", dtype=object)
    tt = tgt_time
    part[(tt <= TRAIN_END).to_numpy()] = "train"
    part[((tt >= VAL_START) & (tt <= VAL_END)).to_numpy()] = "val"
    part[((tt >= EVAL_START) & (tt <= EVAL_END)).to_numpy()] = "eval"
    origins = {p: np.where(valid & (part == p))[0] for p in ["train", "val", "eval"]}
    log["valid_samples"] = {p: int(len(v)) for p, v in origins.items()}
    return origins


def calendar_features(ts):
    h = ts.hour.to_numpy()
    w = ts.dayofweek.to_numpy()
    d = ts.dayofyear.to_numpy()
    return np.stack([np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
                     np.sin(2*np.pi*w/7),  np.cos(2*np.pi*w/7),
                     np.sin(2*np.pi*d/365.25), np.cos(2*np.pi*d/365.25)], 1).astype("float32")


def prepare_data(path=None, cache="/kaggle/working/data_cache.npz", verbose=True):
    """Returns dict with scaled array Z, origins, anchors/targets, calendar, stats, quality log."""
    path = path or find_data_file()
    log = {"source_file": os.path.basename(path)}
    raw = load_raw(path)
    d = harmonise(raw, log)

    # feature eligibility on training grid (>=95% usable coverage) - reported, FEATURES order is frozen
    tr = d[d.index <= TRAIN_END]
    cov_all = {c: float(tr[c].notna().mean()) for c in raw.columns if c not in ("datetime", "remarks")}
    log["training_coverage_all_candidate_columns"] = cov_all
    log["eligible_features(>=95%)"] = [c for c, v in cov_all.items() if v >= 0.95]

    clean, direct = gross_error_screen(d, log)
    filled = causal_fill(clean, log)
    origins = build_samples(filled, direct, log)

    X = filled[FEATURES].to_numpy(dtype="float64")
    # scaling stats: canonical rows that appear in >=1 valid training input window
    N = len(X)
    cover = np.zeros(N + 1)
    o = origins["train"]
    np.add.at(cover, o - LOOKBACK + 1, 1)
    np.add.at(cover, o + 1, -1)
    used = np.cumsum(cover)[:N] > 0
    mu, sd = X[used].mean(0), X[used].std(0)                  # population std
    Z = ((X - mu) / sd).astype("float32")

    demand = filled["demand_mw"].to_numpy(dtype="float64")    # MW, processed
    ts = filled.index
    out = dict(Z=Z, mu=mu, sd=sd, demand=demand, ts=ts, origins=origins, log=log,
               direct=direct["demand_mw"].to_numpy())
    out["cal"] = calendar_features(ts.shift(1, freq="h"))     # calendar of target hour t+1, indexed by origin t
    # targets
    D_t = demand[:-1]; D_t1 = demand[1:]
    out["D_t"] = np.append(D_t, np.nan); out["D_t1"] = np.append(D_t1, np.nan)
    tr_o = origins["train"]
    r = out["D_t1"][tr_o] - out["D_t"][tr_o]
    out["stats"] = dict(abs_mu=float(out["D_t1"][tr_o].mean()), abs_sd=float(out["D_t1"][tr_o].std()),
                        res_mu=float(r.mean()), res_sd=float(r.std()))
    log["target_stats"] = out["stats"]
    log["training_q90_demand"] = float(np.quantile(out["D_t1"][tr_o], 0.90))
    log["training_q90_abs_ramp"] = float(np.quantile(np.abs(r), 0.90))
    if verbose:
        print(json.dumps(log, indent=1, default=str)[:6000])
    return out


def get_windows(data, origins):
    """(n,168,9) float32 windows for the given origin indices."""
    Z = data["Z"]
    from numpy.lib.stride_tricks import sliding_window_view
    sw = sliding_window_view(Z, (LOOKBACK, Z.shape[1]))[:, 0]          # (N-167,168,9)
    return np.ascontiguousarray(sw[origins - (LOOKBACK - 1)])


# ----------------------------------------------------------------------------
# 2. Metrics and baselines
# ----------------------------------------------------------------------------
def metrics(y, p):
    e = p - y
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e**2))),
                sMAPE=float(100*np.mean(2*np.abs(e)/(np.abs(y)+np.abs(p)))),
                R2=float(1 - np.sum(e**2)/np.sum((y-y.mean())**2)), Bias=float(np.mean(e)))


def persistence_preds(data, origins):
    dem = data["demand"]
    return dict(persistence=dem[origins],
                daily_24h=dem[origins + 1 - 24],
                weekly_168h=dem[origins + 1 - 168])


# ----------------------------------------------------------------------------
# 3. Models (Keras)  -  parameter counts must be 85,745 (transformer) and 34,673 (LSTM)
# ----------------------------------------------------------------------------
def build_transformer(dropout=0.10):
    import tensorflow as tf
    from tensorflow.keras import layers as L, Model
    x_in = L.Input((LOOKBACK, len(FEATURES)), name="history")
    c_in = L.Input((6,), name="calendar")
    h = L.Dense(64)(x_in)

    class PosEmb(L.Layer):
        def build(self, shape):
            self.pos = self.add_weight(name="pos", shape=(shape[1], shape[2]), initializer="zeros", trainable=True)
        def call(self, x):
            return x + self.pos
    h = PosEmb()(h)
    for _ in range(2):
        a = L.MultiHeadAttention(num_heads=4, key_dim=16)(h, h)
        h = L.LayerNormalization()(L.Add()([h, L.Dropout(dropout)(a)]))
        f = L.Dense(128, activation="gelu")(h)
        f = L.Dropout(dropout)(f)
        f = L.Dense(64)(f)
        h = L.LayerNormalization()(L.Add()([h, L.Dropout(dropout)(f)]))
    last = L.Lambda(lambda t: t[:, -1, :])(h)
    cal = L.Dense(16, activation="gelu")(c_in)
    z = L.Concatenate()([last, cal])
    z = L.Dense(64, activation="gelu")(z)
    z = L.Dropout(dropout)(z)
    z = L.Dense(32, activation="gelu")(z)
    out = L.Dense(1)(z)
    return Model([x_in, c_in], out)


def build_lstm(dropout=0.10):
    from tensorflow.keras import layers as L, Model
    x_in = L.Input((LOOKBACK, len(FEATURES)))
    c_in = L.Input((6,))
    h = L.LSTM(64, return_sequences=True)(x_in)
    h = L.Dropout(dropout)(h)
    h = L.LSTM(32)(h)
    cal = L.Dense(16, activation="gelu")(c_in)
    z = L.Concatenate()([h, cal])
    z = L.Dense(64, activation="gelu")(z)
    z = L.Dropout(dropout)(z)
    out = L.Dense(1)(z)
    return Model([x_in, c_in], out)


def train_neural(kind, target, data, seed, lr=1e-3, epochs=100, batch=256, patience=12, dropout=0.10, verbose=0):
    """kind: 'transformer'|'lstm'; target: 'direct'|'residual'. Returns (pred_val_MW, pred_eval_MW, history, nparams)."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    st, o = data["stats"], data["origins"]
    mu, sd = (st["abs_mu"], st["abs_sd"]) if target == "direct" else (st["res_mu"], st["res_sd"])

    def xy(p):
        idx = o[p]
        X = [get_windows(data, idx), data["cal"][idx]]
        y = data["D_t1"][idx] if target == "direct" else data["D_t1"][idx] - data["D_t"][idx]
        return X, ((y - mu) / sd).astype("float32")
    Xtr, ytr = xy("train"); Xva, yva = xy("val"); Xev, _ = xy("eval")
    model = build_transformer(dropout) if kind == "transformer" else build_lstm(dropout)
    model.compile(tf.keras.optimizers.Adam(lr), loss="mse")
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5)]
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch, callbacks=cb, verbose=verbose)

    def to_mw(p, split):
        q = model.predict(Xva if split == "val" else Xev, batch_size=1024, verbose=0).ravel() * sd + mu
        idx = o[split]
        return q if target == "direct" else data["D_t"][idx] + q
    return to_mw(None, "val"), to_mw(None, "eval"), hist.history, model.count_params()


def train_xgb(data, seed, device="cuda"):
    import xgboost as xgb
    o = data["origins"]
    def feats(p):
        idx = o[p]
        return np.concatenate([get_windows(data, idx).reshape(len(idx), -1), data["cal"][idx]], 1)
    Xtr, Xva, Xev = feats("train"), feats("val"), feats("eval")
    ytr, yva = data["D_t1"][o["train"]], data["D_t1"][o["val"]]
    m = xgb.XGBRegressor(n_estimators=1200, max_depth=4, learning_rate=0.05, min_child_weight=10,
                         subsample=0.9, colsample_bytree=0.9, reg_alpha=0, reg_lambda=5,
                         objective="reg:squarederror", eval_metric="mae", early_stopping_rounds=80,
                         tree_method="hist", device=device, random_state=seed)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict(Xva), m.predict(Xev), Xtr.shape[1]


# ============================================================================
# STAGE 1  -  pipeline + reproduction of Table 4   (run on Kaggle, GPU on)
# Needs: rtt_lib.py uploaded as a Kaggle dataset OR pasted in the first cell as a file.
#   Option A (simple): upload rtt_lib.py to /kaggle/working/ via "Add data" -> then run:
#       import sys; sys.path.insert(0, "/kaggle/working")   # or the dataset path
# ============================================================================
import numpy as np, pandas as pd
import tensorflow as tf

print("TF", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
OUT = "/kaggle/working/stage1"
os.makedirs(OUT, exist_ok=True)

# ---- Cell 2-4: data pipeline, quality log, sample counts ------------------------------
data = prepare_data(path=None, verbose=False)            # finds the xlsx in the Kaggle input folder
log = data["log"]
json.dump(log, open(f"{OUT}/data_quality.json", "w"), indent=1, default=str)

# flat table for the paper (Table A, reviewer comment R1-6)
dq = pd.DataFrame({
    "item": ["raw rows", "off-grid rows dropped", "timestamps with duplicate rows",
             "conflicting timestamps set unavailable", "hourly grid length", "grid hours with no observation",
             "gross-error flags (all 9 features)", "values filled by causal ffill (demand)",
             "demand hours still missing after fill"],
    "count": [log["raw_rows"], log["off_grid_rows_dropped"], log["duplicate_timestamps"],
              log["conflicting_timestamps_set_unavailable"], log["hourly_grid_length"],
              log["grid_hours_without_observation"], sum(log["gross_error_flagged"].values()),
              log["values_filled_by_ffill(max2h)"]["demand_mw"], log["remaining_missing_after_fill"]["demand_mw"]]})
dq.to_csv(f"{OUT}/table_A_data_quality.csv", index=False)
print(dq.to_string(index=False))
print("valid samples:", log["valid_samples"], "(paper: train 61272, val 8638, eval 12726)")
print("Q90 demand:", log["training_q90_demand"], "(paper 11266) | Q90 |ramp|:", log["training_q90_abs_ramp"], "(paper 625)")
assert log["valid_samples"] == {"train": 61272, "val": 8638, "eval": 12726}, "sample counts differ from paper!"

o = data["origins"]
y_val, y_eval = data["D_t1"][o["val"]], data["D_t1"][o["eval"]]
np.savez(f"{OUT}/index.npz", eval_origin=o["eval"], val_origin=o["val"], train_origin=o["train"],
         y_eval=y_eval, y_val=y_val, D_t_eval=data["D_t"][o["eval"]], D_t_val=data["D_t"][o["val"]],
         ts_eval=data["ts"][o["eval"]].values.astype("datetime64[h]").astype(np.int64),
         ts_val=data["ts"][o["val"]].values.astype("datetime64[h]").astype(np.int64))

# ---- Cell 5-6: persistence baselines (validation + evaluation) ----------------------------
rows = []
for split, origin, y in [("val", o["val"], y_val), ("eval", o["eval"], y_eval)]:
    for name, p in persistence_preds(data, origin).items():
        np.save(f"{OUT}/pred_{name}_s0_{split}.npy", p)
        rows.append(dict(model=name, seed=0, split=split, **metrics(y, p)))

# ---- Cell 6: neural models + XGBoost, 3 seeds (resumable) -----------------------------------
jobs = [("XGBoost", None, None), ("LSTM", "lstm", "direct"),
        ("Direct Transformer", "transformer", "direct"), ("RTT", "transformer", "residual")]
nparams = {}
for seed in SEEDS:
    for name, kind, tgt in jobs:
        tag = f"{name.replace(' ', '_')}_s{seed}"
        if os.path.exists(f"{OUT}/pred_{tag}_eval.npy"):
            pv, pe = np.load(f"{OUT}/pred_{tag}_val.npy"), np.load(f"{OUT}/pred_{tag}_eval.npy")
        else:
            t0 = time.time()
            if name == "XGBoost":
                pv, pe, n = train_xgb(data, seed, device="cuda")
            else:
                pv, pe, hist, n = train_neural(kind, tgt, data, seed, verbose=0)
                json.dump({k: [float(v) for v in vs] for k, vs in hist.items()}, open(f"{OUT}/hist_{tag}.json", "w"))
            nparams[name] = n
            np.save(f"{OUT}/pred_{tag}_val.npy", pv); np.save(f"{OUT}/pred_{tag}_eval.npy", pe)
            print(f"{tag}: {time.time()-t0:.0f}s | params={n} | eval MAE={metrics(y_eval, pe)['MAE']:.3f}", flush=True)
            tf.keras.backend.clear_session()
        for split, p, y in [("val", pv, y_val), ("eval", pe, y_eval)]:
            rows.append(dict(model=name, seed=seed, split=split, **metrics(y, p)))
json.dump(nparams, open(f"{OUT}/nparams.json", "w"))

# ---- Cell 7: Table 4 reproduction -------------------------------------------------------------
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/all_runs_metrics.csv", index=False)
ev = res[res.split == "eval"]
t4 = ev.groupby("model")[["MAE", "RMSE", "sMAPE", "R2", "Bias"]].agg(["mean", "std"]).round(3)
t4.to_csv(f"{OUT}/table4_reproduced.csv")
print("\nTABLE 4 (locked evaluation)\n", t4.to_string())

paper = {"persistence": 364.121, "daily_24h": 706.780, "weekly_168h": 1233.648, "XGBoost": 328.356,
         "LSTM": 367.248, "Direct Transformer": 614.917, "RTT": 229.508}
cmp = pd.DataFrame({"paper_MAE": paper, "reproduced_MAE": ev.groupby("model")["MAE"].mean()}).dropna()
cmp["diff_%"] = ((cmp.reproduced_MAE - cmp.paper_MAE) / cmp.paper_MAE * 100).round(2)
print("\nREPRODUCTION CHECK\n", cmp.round(3).to_string())
cmp.to_csv(f"{OUT}/reproduction_check.csv")

# validation-period table (needed for R1-1: persistence on validation, and Table 8)
va = res[res.split == "val"].groupby("model")[["MAE", "RMSE"]].mean().round(3)
va.to_csv(f"{OUT}/table8_validation_side.csv")
print("\nVALIDATION (2023)\n", va.to_string())
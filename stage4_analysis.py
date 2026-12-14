# ===== STAGE 4 v2 (single cell): library + run. Paste all in ONE Kaggle cell =====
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
# STAGE 4  -  analysis from saved predictions only (NO training).   R2-3, R2-4, refreshed Tables 5-6, regime table
# Attach as Kaggle datasets: stage-1 outputs (required) and, if available, the outputs of stages 2, 3A, 3B, 3C.
# Models whose prediction files are not found are skipped with a message. No zip is created.
# ============================================================================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
plt.rcParams.update({"font.size": 11, "axes.labelcolor": "black", "text.color": "black",
                     "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black"})
OUT = "/kaggle/working/stage4"; os.makedirs(OUT, exist_ok=True)

# ---- index every .npy file by name --------------------------------------------------------------------------
FILES = {}
for root in ["/kaggle/input", "/kaggle/working"]:
    for dp, _, fn in os.walk(root):
        for f in fn:
            if f.endswith((".npy", ".npz")): FILES.setdefault(f, os.path.join(dp, f))
assert "index.npz" in FILES, "stage-1 dataset (index.npz) not attached"

data = prepare_data(path=None, verbose=False)
o = data["origins"]["eval"]
y = data["D_t1"][o]; Dt = data["D_t"][o]; ramp = y - Dt; N = len(y)
Q_DEM, Q_RAMP = data["log"]["training_q90_demand"], data["log"]["training_q90_abs_ramp"]
Q99 = float(np.quantile(data["D_t1"][data["origins"]["train"]], 0.99))
hour = data["ts"][o + 1].hour.to_numpy()
ls = data["Z"][:, 2] * data["sd"][2] + data["mu"][2]                      # raw load shedding (MW), retrospective use only
d_ls = ls[o + 1] - ls[o]

SPEC = {   # label: (file pattern, seeds)
    "persistence": ("pred_persistence_s0_eval.npy", [0]),
    "seasonal_change_24h": ("pred_seasonal_change_24h_s0_eval.npy", [0]),
    "Ridge_delta": ("pred_Ridge_delta (1518 feat)_s0_eval.npy", [0]),
    "AR-Ridge_delta": ("pred_AR-Ridge_delta (167 lags)_s0_eval.npy", [0]),
    "XGBoost": ("pred_XGBoost_s{s}_eval.npy", SEEDS),
    "XGBoost_delta": ("pred_XGBoost_delta_s{s}_eval.npy", SEEDS),
    "LSTM": ("pred_LSTM_s{s}_eval.npy", SEEDS),
    "Direct Transformer": ("pred_Direct_Transformer_s{s}_eval.npy", SEEDS),
    "Direct + anchor skip": ("pred_Direct_skip_s{s}_eval.npy", SEEDS),
    "Direct (tuned)": ("pred_Direct_lr3e-3_s{s}_eval.npy", SEEDS),
    "RTT": ("pred_RTT_s{s}_eval.npy", SEEDS),
    "RTT (tuned)": ("pred_RTT_lr3e-3_s{s}_eval.npy", SEEDS),
}
P = {}
for lab, (pat, seeds) in SPEC.items():
    names = [pat.format(s=s) for s in seeds]
    if all(n in FILES for n in names):
        P[lab] = np.stack([np.load(FILES[n]) for n in names])            # (n_seeds, N) predictions
    else:
        print(f"  skipped (files not found): {lab}")
print("models loaded:", list(P))
AE = {k: np.abs(v - y) for k, v in P.items()}                              # per-seed absolute errors
AEm = {k: v.mean(0) for k, v in AE.items()}                                # seed-averaged absolute error per hour
SE = {k: (v - y).mean(0) for k, v in P.items()}                            # seed-averaged signed error (pred - actual)

# ---------------------------------------------------------------------------------------------------------------
# A. regime table (all models)
# ---------------------------------------------------------------------------------------------------------------
REG = {"All hours": np.ones(N, bool),
       "Ordinary ramps": np.abs(ramp) < Q_RAMP, "Large absolute ramps": np.abs(ramp) >= Q_RAMP,
       "Large positive ramps": ramp >= Q_RAMP, "Large negative ramps": ramp <= -Q_RAMP,
       f"High demand (>= {Q_DEM:.0f} MW)": y >= Q_DEM, f"Demand above training q99 ({Q99:.0f} MW)": y > Q99,
       "Night 00-05": hour < 6, "Morning 06-11": (hour >= 6) & (hour < 12),
       "Afternoon 12-17": (hour >= 12) & (hour < 18), "Evening peak 18-23": hour >= 18}
rows = []
for rn, m in REG.items():
    row = {"regime": rn, "n": int(m.sum())}
    for k in P: row[k] = float(np.mean([a[m].mean() for a in AE[k]]))      # mean over seeds of per-seed MAE
    rows.append(row)
reg = pd.DataFrame(rows).set_index("regime")
reg.round(2).to_csv(f"{OUT}/table_regimes_all_models_MAE.csv")
best = reg.drop(columns="n").idxmin(axis=1)
print("\nA. REGIME TABLE: MAE (MW), mean over seeds\n", reg.round(1).to_string())
print("\nBEST MODEL PER REGIME\n", best.to_string())

# B. figure: heatmap of skill vs persistence + hour-of-day MAE
mods = [k for k in P if k in ["persistence", "seasonal_change_24h", "Ridge_delta", "AR-Ridge_delta", "XGBoost", "XGBoost_delta",
                              "LSTM", "Direct Transformer", "RTT"]]
M = reg[mods].to_numpy().T; skill = 100 * (1 - M / reg["persistence"].to_numpy()[None, :])
fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
im = axs[0].imshow(skill, cmap="RdBu", vmin=-100, vmax=100, aspect="auto")
axs[0].set_xticks(range(len(reg))); axs[0].set_xticklabels([r.replace(" (", "\n(") for r in reg.index], rotation=60, ha="right", fontsize=8)
axs[0].set_yticks(range(len(mods))); axs[0].set_yticklabels(mods)
for i in range(len(mods)):
    for j in range(len(reg)):
        axs[0].text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="black",
                    fontweight="bold" if mods[i] == reg[mods].iloc[j].idxmin() else "normal")
cb = plt.colorbar(im, ax=axs[0], fraction=0.03); cb.set_label("Skill vs persistence (%)")
axs[0].set_title("(a) MAE (MW) by regime; colour = skill vs persistence; bold = best")
for k, c in [("persistence", "#999999"), ("XGBoost", "#d95f02"), ("Ridge_delta", "#7570b3"), ("Direct Transformer", "#e7298a"), ("RTT", "#1b9e77")]:
    if k in AEm: axs[1].plot(range(24), [AEm[k][hour == h].mean() for h in range(24)], marker="o", ms=3, color=c, label=k)
axs[1].set_xlabel("Target hour of day"); axs[1].set_ylabel("MAE (MW)"); axs[1].set_title("(b) MAE by hour of day"); axs[1].grid(alpha=.3); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_regime_heatmap_hourly.png", dpi=300); plt.close()

# ---------------------------------------------------------------------------------------------------------------
# C. large negative ramps: what happens
# ---------------------------------------------------------------------------------------------------------------
neg = ramp <= -Q_RAMP
hrs = pd.Series(hour[neg]).value_counts().sort_index().reindex(range(24), fill_value=0)
hrs.to_csv(f"{OUT}/neg_ramp_hour_counts.csv", header=["count"])
print(f"\nC. LARGE NEGATIVE RAMPS: n={neg.sum()} | mean actual change {ramp[neg].mean():.0f} MW | median {np.median(ramp[neg]):.0f} MW")
print("   most frequent target hours:", dict(hrs.sort_values(ascending=False).head(5)))
print(f"   mean change in load shedding in these hours: {d_ls[neg].mean():.1f} MW (all hours: {d_ls.mean():.1f}); corr(demand change, load-shedding change) over all eval hours = {np.corrcoef(ramp, d_ls)[0,1]:.3f}")
rows = []
for k in P:
    pred_change = (P[k].mean(0) - Dt)[neg]
    rows.append(dict(model=k, MAE=AEm[k][neg].mean(), bias=SE[k][neg].mean(),
                     mean_predicted_change=pred_change.mean(), mean_actual_change=ramp[neg].mean(),
                     predicted_over_actual_drop=pred_change.mean() / ramp[neg].mean(),
                     share_hours_drop_underestimated_pct=100 * np.mean(pred_change > ramp[neg])))
nr = pd.DataFrame(rows).round(2); nr.to_csv(f"{OUT}/table_negative_ramp_diagnosis.csv", index=False)
print(nr.to_string(index=False))

# ---------------------------------------------------------------------------------------------------------------
# D. why does RTT win on only ~half the hours against XGBoost although its MAE is lower?
# ---------------------------------------------------------------------------------------------------------------
rows = []
for ref in [k for k in ["XGBoost", "XGBoost_delta", "Ridge_delta", "persistence"] if k in P]:
    dlt = AEm[ref] - AEm["RTT"]                                          # >0: RTT has lower loss in that hour
    order = np.argsort(-AEm[ref]); tot = dlt.sum()
    row = dict(reference=ref, RTT_lower_loss_hours_pct=100 * np.mean(dlt > 0), mean_gain_MW=dlt.mean(),
               median_gain_MW=np.median(dlt), mean_gain_when_RTT_wins=dlt[dlt > 0].mean(), mean_loss_when_RTT_loses=-dlt[dlt < 0].mean() if (dlt < 0).any() else np.nan,
               share_of_total_gain_from_top1pct_ref_errors=100 * dlt[order[:int(.01 * N)]].sum() / tot,
               share_of_total_gain_from_top5pct_ref_errors=100 * dlt[order[:int(.05 * N)]].sum() / tot)
    for q in [50, 90, 95, 99]:
        row[f"P{q}_abs_err_ref"] = np.percentile(AEm[ref], q); row[f"P{q}_abs_err_RTT"] = np.percentile(AEm["RTT"], q)
    rows.append(row)
tail = pd.DataFrame(rows).round(2); tail.to_csv(f"{OUT}/table_tail_analysis_vs_RTT.csv", index=False)
print("\nD. TAIL ANALYSIS (error of reference minus error of RTT, hourly, seed-averaged)\n", tail.T.to_string(header=False))

# ---------------------------------------------------------------------------------------------------------------
# E. refreshed Table 5 (seed-wise) and Table 6 (paired inference)
# ---------------------------------------------------------------------------------------------------------------
t5 = pd.DataFrame([dict(seed=s, Direct_MAE=AE["Direct Transformer"][i].mean(), RTT_MAE=AE["RTT"][i].mean())
                   for i, s in enumerate(SEEDS)]) if "Direct Transformer" in AE else pd.DataFrame()
if len(t5):
    t5["reduction_MW"] = t5.Direct_MAE - t5.RTT_MAE; t5["relative_%"] = 100 * t5.reduction_MW / t5.Direct_MAE
    t5.round(3).to_csv(f"{OUT}/table5_seedwise.csv", index=False); print("\nE. TABLE 5\n", t5.round(3).to_string(index=False))

def block_boot(d, L, B=20000, seed=0):
    rng = np.random.default_rng(seed); n = len(d); nb = int(np.ceil(n / L)); cs = np.concatenate([[0], np.cumsum(d)])
    st = rng.integers(0, n - L + 1, size=(B, nb)); m = (cs[st + L] - cs[st]).sum(1) / (nb * L)
    return np.percentile(m, [2.5, 97.5])

def hac_p(d, L=168):                                                      # Newey-West, Bartlett weights
    n = len(d); dc = d - d.mean(); S = dc @ dc / n
    for l in range(1, L + 1): S += 2 * (1 - l / (L + 1)) * (dc[l:] @ dc[:-l]) / n
    t = d.mean() / np.sqrt(S / n); return float(2 * norm.sf(abs(t)))

PAIRS = [("Direct Transformer", "RTT", "primary"), ("XGBoost", "RTT", "primary"), ("persistence", "RTT", "primary"),
         ("Direct (tuned)", "RTT (tuned)", "tuned pair"), ("Direct + anchor skip", "RTT", "extra"),
         ("Ridge_delta", "RTT", "extra"), ("seasonal_change_24h", "RTT", "extra"), ("XGBoost_delta", "RTT", "extra")]
rows = []
for a, b, kind in PAIRS:
    if a in AEm and b in AEm:
        dlt = AEm[a] - AEm[b]
        c24, c168 = block_boot(dlt, 24), block_boot(dlt, 168)
        rows.append(dict(group=kind, baseline=a, rtt=b, baseline_MAE=AEm[a].mean(), RTT_MAE=AEm[b].mean(),
                         reduction_MW=dlt.mean(), relative_pct=100 * dlt.mean() / AEm[a].mean(),
                         CI24_lo=c24[0], CI24_hi=c24[1], CI168_lo=c168[0], CI168_hi=c168[1],
                         HAC_p=hac_p(dlt), RTT_lower_loss_hours_pct=100 * np.mean(dlt > 0)))
t6 = pd.DataFrame(rows); t6.round(4).to_csv(f"{OUT}/table6_paired_inference.csv", index=False)
print("\nE. TABLE 6 (negative reduction = RTT worse)\n", t6.round(3).to_string(index=False))
print("\nDONE. Files:", sorted(os.listdir(OUT)))
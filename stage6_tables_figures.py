# ===== STAGE 6 v2 (single cell): library + run. Paste all in ONE Kaggle cell =====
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
# STAGE 6 (v2)  -  final export of ALL tables (CSV + LaTeX) and figures from the FROZEN saved files only.
#   NO training, NO zip. Every number is recomputed from prediction files (one source of numbers).
#   Rule: a result is shown EITHER in a table OR in a figure, never in both.
#   Attach as Kaggle datasets: stage 1, 2, 3A, 3B, 3C, 5 outputs (stage 4 is not needed).
#   Output: /kaggle/working/stage6/{tables,figures,repo}
# ============================================================================
import matplotlib, matplotlib.ticker
import matplotlib.pyplot as plt
from scipy.stats import norm
import importlib.metadata as imd, hashlib, re
try:
    from IPython.display import display, Image
    HAVE_IP = True
except Exception:
    display, Image, HAVE_IP = print, None, False
try: get_ipython().run_line_magic("matplotlib", "inline")
except Exception: pass
FS = 12                                                   # every text element in every figure is 12 pt, black
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelcolor": "black", "text.color": "black",
                     "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "savefig.dpi": 300, "pdf.fonttype": 42, "legend.frameon": False})
OUT = "/kaggle/working/stage6"; TB, FG, RP = f"{OUT}/tables", f"{OUT}/figures", f"{OUT}/repo"
for d in (TB, FG, RP): os.makedirs(d, exist_ok=True)
OBSOLETE = ["table8_val_to_eval.tex", "table8_val_to_eval.csv", "table_controls.tex", "table_controls.csv", "table_negative_ramps.csv", "table_tail_rtt_vs_xgboost.csv"] + \
           [f"{TB}/../figures/{n}" for n in []]
for n in OBSOLETE:
    if os.path.exists(f"{TB}/{n}"): os.remove(f"{TB}/{n}")
for n in ["fig_bias_diagnostics.png", "fig_learning_curves.png", "fig_mae_and_paired_ci.png", "fig_negative_ramps.png", "fig_regime_heatmap_hourly.png", "fig_tail_rtt_vs_xgboost.png"]:
    if os.path.exists(f"{FG}/{n}"): os.remove(f"{FG}/{n}")           # figures of the earlier Stage-6 version (removed by design)

# ---- index every saved file by name (no folder structure assumed) -----------------------------------------------
FILES, DUP = {}, []
for root in ["/kaggle/input", "/kaggle/working"]:
    for dp, _, fn in os.walk(root):
        if dp.startswith(OUT): continue
        for f in fn:
            if f.endswith((".npy", ".npz", ".json", ".csv")):
                p = os.path.join(dp, f)
                if f in FILES:
                    if os.path.getsize(FILES[f]) != os.path.getsize(p): DUP.append(f)
                else: FILES[f] = p
assert "index.npz" in FILES, "stage-1 dataset (index.npz) not attached"
if DUP: print("WARNING - same file name with different size in two places (first one used):", sorted(set(DUP))[:10])

data = prepare_data(path=None, verbose=False)
o = data["origins"]; log = data["log"]
assert np.array_equal(np.load(FILES["index.npz"])["eval_origin"], o["eval"]), "origins differ from stage 1"
y = {"val": data["D_t1"][o["val"]], "eval": data["D_t1"][o["eval"]]}
Dt = data["D_t"][o["eval"]]; ramp = y["eval"] - Dt; N = len(Dt)
Q_DEM, Q_RAMP = log["training_q90_demand"], log["training_q90_abs_ramp"]
Q99 = float(np.quantile(data["D_t1"][o["train"]], 0.99))
hour = data["ts"][o["eval"] + 1].hour.to_numpy()

# ---- models: key -> (display name, target, file pattern, seeds) ----------------------------------------------------
SPEC = {
    "persistence":         ("Persistence", "--", "pred_persistence_s0_{sp}.npy", [0]),
    "daily_24h":           ("Daily seasonal naive", "--", "pred_daily_24h_s0_{sp}.npy", [0]),
    "weekly_168h":         ("Weekly seasonal naive", "--", "pred_weekly_168h_s0_{sp}.npy", [0]),
    "seasonal_change_24h": ("Seasonal-change (24 h)", "$\\Delta D$", "pred_seasonal_change_24h_s0_{sp}.npy", [0]),
    "seasonal_change_168h":("Seasonal-change (168 h)", "$\\Delta D$", "pred_seasonal_change_168h_s0_{sp}.npy", [0]),
    "Ridge_direct":        ("Ridge (direct)", "$D$", "pred_Ridge_direct (1518 feat)_s0_{sp}.npy", [0]),
    "Ridge_delta":         ("Ridge ($\\Delta D$)", "$\\Delta D$", "pred_Ridge_delta (1518 feat)_s0_{sp}.npy", [0]),
    "AR-Ridge_delta":      ("AR-Ridge ($\\Delta D$)", "$\\Delta D$", "pred_AR-Ridge_delta (167 lags)_s0_{sp}.npy", [0]),
    "XGBoost":             ("XGBoost (direct)", "$D$", "pred_XGBoost_s{s}_{sp}.npy", SEEDS),
    "XGBoost_delta":       ("XGBoost ($\\Delta D$)", "$\\Delta D$", "pred_XGBoost_delta_s{s}_{sp}.npy", SEEDS),
    "LSTM":                ("LSTM", "$D$", "pred_LSTM_s{s}_{sp}.npy", SEEDS),
    "Direct Transformer":  ("Direct Transformer", "$D$", "pred_Direct_Transformer_s{s}_{sp}.npy", SEEDS),
    "Direct + anchor skip":("Direct + anchor skip", "$D$", "pred_Direct_skip_s{s}_{sp}.npy", SEEDS),
    "Direct (tuned)":      ("Direct Transformer (tuned)", "$D$", "pred_Direct_lr3e-3_s{s}_{sp}.npy", SEEDS),
    "RTT":                 ("RTT", "$\\Delta D$", "pred_RTT_s{s}_{sp}.npy", SEEDS),
    "RTT (tuned)":         ("RTT (tuned)", "$\\Delta D$", "pred_RTT_lr3e-3_s{s}_{sp}.npy", SEEDS),
}
P = {"val": {}, "eval": {}}
for k, (disp, tgt, pat, seeds) in SPEC.items():
    names = {sp: [pat.format(s=s, sp=sp) for s in seeds] for sp in P}
    if all(n in FILES for sp in P for n in names[sp]):
        for sp in P: P[sp][k] = np.stack([np.load(FILES[n]) for n in names[sp]])
    else:
        print(f"  skipped (files not found): {k}")
print("models loaded:", list(P["eval"]))
AE = {k: np.abs(v - y["eval"]) for k, v in P["eval"].items()}          # per-seed absolute errors
AEm = {k: v.mean(0) for k, v in AE.items()}                              # seed-averaged
SE = {k: (v - y["eval"]).mean(0) for k, v in P["eval"].items()}          # seed-averaged signed error (pred - actual)
DISP = {k: v[0] for k, v in SPEC.items()}
TN = {"persistence": "Persistence", "daily_24h": "Daily naive", "weekly_168h": "Weekly naive", "seasonal_change_24h": "Seasonal change 24 h",
      "seasonal_change_168h": "Seasonal change 168 h", "Ridge_direct": "Ridge (direct)", "Ridge_delta": "Ridge ($\\Delta D$)",
      "AR-Ridge_delta": "AR-Ridge ($\\Delta D$)", "XGBoost": "XGBoost (direct)", "XGBoost_delta": "XGBoost ($\\Delta D$)", "LSTM": "LSTM",
      "Direct Transformer": "Direct Transformer", "Direct + anchor skip": "Direct + anchor skip", "Direct (tuned)": "Direct (tuned)",
      "RTT": "RTT", "RTT (tuned)": "RTT (tuned)"}

# ---- helpers -------------------------------------------------------------------------------------------------------
NUM = []                                                                   # registry -> final_numbers.csv
def register(table, df):
    for r in df.index:
        for c in df.columns:
            v = df.loc[r, c]
            if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
                NUM.append(dict(table=table, row=str(r), column=str(c), value=float(v)))

def esc(s):
    s = str(s)
    if "$" in s: return s                                                  # already math-formatted
    for a, b in [("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("±", "$\\pm$"), ("→", "$\\rightarrow$"),
                 (">=", "$\\geq$"), ("Δ", "$\\Delta$")]: s = s.replace(a, b)
    return s

def hdr(c):
    c = esc(c) if "\n" not in str(c) else "\\shortstack{" + "\\\\".join(esc(p) for p in str(c).split("\n")) + "}"
    return c

def write_tex(name, df, caption, label, align=None, breaks=(), note=None, index_name=""):
    cols = [index_name] + list(df.columns)
    align = align or ("l" + "r" * len(df.columns))
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(hdr(c) for c in cols) + " \\\\", "\\midrule"]
    for i, (idx, row) in enumerate(df.iterrows()):
        if i in breaks: L.append("\\midrule")
        L.append(" & ".join([esc(idx)] + [esc(v) for v in row.values]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    if note: L.append(f"\\par\\smallskip{{\\footnotesize {note}}}")
    L.append("\\end{table}")
    tex = "\n".join(L) + "\n"
    open(f"{TB}/{name}.tex", "w").write(tex); df.to_csv(f"{TB}/{name}.csv")
    print(f"\n----- {name}.tex -----\n{tex}"); display(df)

def pm(m, s, d=1):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"

def mstats(k, sp):
    rs = [metrics(y[sp], p) for p in P[sp][k]]
    return {c: (np.mean([r[c] for r in rs]), np.std([r[c] for r in rs], ddof=1) if len(rs) > 1 else np.nan) for c in rs[0]}

PERS = {sp: metrics(y[sp], P[sp]["persistence"][0])["MAE"] for sp in P}
STAT = {sp: {k: mstats(k, sp) for k in P[sp]} for sp in P}

# ============================================================================================================
# TABLE 4  main results (validation MAE, locked evaluation, shift, skill) incl. controls   [replaces old Table 4, Table 8, controls table]
# ============================================================================================================
GROUPS = [("Naive", ["persistence", "daily_24h", "weekly_168h"]),
          ("Linear and parameter-free (context)", ["seasonal_change_24h", "seasonal_change_168h", "Ridge_direct", "Ridge_delta", "AR-Ridge_delta"]),
          ("Learned models", ["XGBoost", "XGBoost_delta", "LSTM", "Direct Transformer", "RTT"]),
          ("Controls on the target formulation", ["Direct + anchor skip", "Direct (tuned)", "RTT (tuned)"])]
T4_KEYS, brk4 = [], []
for g, ks in GROUPS:
    ks = [k for k in ks if k in P["eval"]]
    if ks and T4_KEYS: brk4.append(len(T4_KEYS))
    T4_KEYS += ks
rows, num = [], {}
for k in T4_KEYS:
    s_, v_ = STAT["eval"][k], STAT["val"][k]["MAE"][0]
    skill = 100 * (1 - s_["MAE"][0] / PERS["eval"]); chg = 100 * (s_["MAE"][0] / v_ - 1)
    rows.append({"Model": TN[k], "Target": SPEC[k][1], "Val MAE\n(MW)": f"{v_:.1f}", "Eval MAE\n(MW)": pm(*s_["MAE"]),
                 "Change\n(%)": f"{chg:.1f}", "RMSE\n(MW)": f"{s_['RMSE'][0]:.1f}", "sMAPE\n(%)": f"{s_['sMAPE'][0]:.2f}",
                 "$R^2$\n(-)": f"{s_['R2'][0]:.3f}", "Bias\n(MW)": f"{s_['Bias'][0]:.1f}", "Skill\n(%)": f"{skill:.1f}"})
    num[DISP[k]] = {"val_MAE": v_, "eval_MAE": s_["MAE"][0], "eval_MAE_std": s_["MAE"][1], "change_pct": chg, "RMSE": s_["RMSE"][0],
                    "sMAPE": s_["sMAPE"][0], "R2": s_["R2"][0], "Bias": s_["Bias"][0], "Skill_vs_persistence_pct": skill}
t4 = pd.DataFrame(rows).set_index("Model")
write_tex("table4_main_results", t4,
          "Accuracy on the 2023 validation year and on the locked evaluation period (mean over three seeds where applicable; $\\pm$ = std over seeds). Skill is relative to persistence; Change = (Eval $-$ Val)/Val.",
          "tab:main", align="llrrrrrrrr", breaks=tuple(brk4),
          note="Target: $D$ = absolute demand, $\\Delta D$ = hourly change. Rows without $\\pm$ are single deterministic runs. The second block (linear and parameter-free models) is context, not matched to the Transformer; the last block holds the controls of Section~\\ref{sec:controls}.")
register("Table4", pd.DataFrame(num).T)
if "direct_skip_info.csv" in FILES:
    sw = pd.read_csv(FILES["direct_skip_info.csv"])["learned_skip_weight"]
    print(f"\nlearned anchor-skip weight (per seed): {sw.round(3).tolist()} | mean {sw.mean():.3f}")
    NUM.append(dict(table="Controls", row="Direct + anchor skip", column="learned_skip_weight_mean", value=float(sw.mean())))

# ============================================================================================================
# TABLE 5  seed-wise Direct vs RTT   +   TABLE 6  paired inference
# ============================================================================================================
t5 = pd.DataFrame([dict(Seed=s, Direct=AE["Direct Transformer"][i].mean(), RTT=AE["RTT"][i].mean()) for i, s in enumerate(SEEDS)])
t5["Reduction (MW)"] = t5.Direct - t5.RTT; t5["Reduction (%)"] = 100 * t5["Reduction (MW)"] / t5.Direct
t5n = t5.set_index("Seed"); register("Table5", t5n)
write_tex("table5_seedwise", t5n.round(1).rename(columns={"Direct": "Direct\n(MW)", "RTT": "RTT\n(MW)", "Reduction (MW)": "Reduction\n(MW)", "Reduction (%)": "Reduction\n(%)"}), "Seed-wise MAE (MW) of the matched pair on the locked evaluation set.", "tab:seeds", align="lrrrr", index_name="Seed")

def block_boot(d, L, B=20000, seed=0):
    rng = np.random.default_rng(seed); n = len(d); nb = int(np.ceil(n / L)); cs = np.concatenate([[0], np.cumsum(d)])
    st = rng.integers(0, n - L + 1, size=(B, nb)); m = (cs[st + L] - cs[st]).sum(1) / (nb * L)
    return np.percentile(m, [2.5, 97.5])

def hac_p(d, L=168):                                                      # Newey-West, Bartlett weights
    n = len(d); dc = d - d.mean(); S = dc @ dc / n
    for l in range(1, L + 1): S += 2 * (1 - l / (L + 1)) * (dc[l:] @ dc[:-l]) / n
    return float(2 * norm.sf(abs(d.mean() / np.sqrt(S / n))))

PAIRS = [("Direct Transformer", "RTT", "Matched pair"), ("Direct (tuned)", "RTT (tuned)", "Matched pair"),
         ("XGBoost", "RTT", "Other baselines"), ("persistence", "RTT", "Other baselines"),
         ("Direct + anchor skip", "RTT", "Controls and context"), ("XGBoost_delta", "RTT", "Controls and context"),
         ("Ridge_delta", "RTT", "Controls and context"), ("seasonal_change_24h", "RTT", "Controls and context"),
         ("AR-Ridge_delta", "RTT", "Controls and context")]
rows = []
for a, b, grp in PAIRS:
    if a in AEm and b in AEm:
        dl = AEm[a] - AEm[b]; c24, c168 = block_boot(dl, 24), block_boot(dl, 168)
        rows.append(dict(group=grp, baseline=DISP[a], rtt=DISP[b], baseline_MAE=AEm[a].mean(), RTT_MAE=AEm[b].mean(),
                         reduction_MW=dl.mean(), relative_pct=100 * dl.mean() / AEm[a].mean(), CI24_lo=c24[0], CI24_hi=c24[1],
                         CI168_lo=c168[0], CI168_hi=c168[1], HAC_p=hac_p(dl), RTT_lower_hours_pct=100 * np.mean(dl > 0), key_a=a, key_b=b))
t6 = pd.DataFrame(rows); t6.drop(columns=["key_a", "key_b"]).to_csv(f"{TB}/table6_paired_inference_full.csv", index=False)
def fp(p): return "$<$0.001" if p < 1e-3 else f"{p:.3f}"
t6v = pd.DataFrame({"Comparison": [f"{TN[r.key_a]} vs {TN[r.key_b]}" for r in t6.itertuples()],
                    "Reduction\n(MW)": [f"{r.reduction_MW:.1f}" for r in t6.itertuples()],
                    "Rel.\n(%)": [f"{r.relative_pct:.1f}" for r in t6.itertuples()],
                    "24 h CI\n(MW)": [f"[{r.CI24_lo:.1f}, {r.CI24_hi:.1f}]" for r in t6.itertuples()],
                    "168 h CI\n(MW)": [f"[{r.CI168_lo:.1f}, {r.CI168_hi:.1f}]" for r in t6.itertuples()],
                    "HAC\n$p$": [fp(r.HAC_p) for r in t6.itertuples()],
                    "RTT lower\n(%)": [f"{r.RTT_lower_hours_pct:.1f}" for r in t6.itertuples()]}).set_index("Comparison")
brk = tuple(i for i in range(1, len(t6)) if t6.group.iloc[i] != t6.group.iloc[i - 1])
write_tex("table6_paired_inference", t6v, "Paired MAE reduction of RTT over each comparison model (positive = RTT better) with 95\\% moving-block bootstrap CIs and Newey--West $p$.",
          "tab:paired", align="lrrccrr", breaks=brk, note="Rel. is the reduction relative to the comparison model's MAE; negative values mean the comparison model has lower MAE than RTT. RTT lower is the share of hours with smaller absolute error. The tuned pair compares the tuned models; all other rows use the pre-specified RTT. Bootstrap: 20{,}000 resamples; HAC lag 168 h.")
register("Table6", t6.set_index("baseline")[["baseline_MAE", "RTT_MAE", "reduction_MW", "relative_pct", "CI24_lo", "CI24_hi", "CI168_lo", "CI168_hi", "HAC_p", "RTT_lower_hours_pct"]])

# ============================================================================================================
# TABLE 7  regimes (retrospective; training-derived thresholds). Time-of-day is shown only in the hourly figure.
# ============================================================================================================
REG = {"All hours": np.ones(N, bool), "Ordinary ramps": np.abs(ramp) < Q_RAMP, "Large absolute ramps": np.abs(ramp) >= Q_RAMP,
       "Large positive ramps": ramp >= Q_RAMP, "Large negative ramps": ramp <= -Q_RAMP,
       "High demand": y["eval"] >= Q_DEM, f"Above q99 ({Q99:.0f} MW)": y["eval"] > Q99}
regd = {rn: {"n": int(m.sum()), **{k: float(np.mean([a_[m].mean() for a_ in AE[k]])) for k in P["eval"]}} for rn, m in REG.items()}
reg = pd.DataFrame(regd).T
reg.round(2).to_csv(f"{TB}/table7_regimes_all_models_full.csv"); register("Table7_all_models", reg)
R_KEYS = [k for k in ["persistence", "XGBoost", "Ridge_delta", "Direct Transformer", "Direct (tuned)", "Direct + anchor skip", "RTT", "RTT (tuned)"] if k in reg.columns]
SHORT = {"persistence": "Persist.", "XGBoost": "XGB", "Ridge_delta": "Ridge", "Direct Transformer": "Direct", "Direct (tuned)": "Direct\ntuned",
         "Direct + anchor skip": "Direct\n+skip", "RTT": "RTT", "RTT (tuned)": "RTT\ntuned"}
best = reg[[k for k in P["eval"]]].idxmin(axis=1)
t7 = reg[["n"] + R_KEYS].copy(); t7["n"] = t7["n"].astype(int)
t7 = t7.rename(columns={k: SHORT[k] for k in R_KEYS}).rename(columns={"n": "$n$\n(h)"})
BS = {"Direct Transformer": "Direct", "Seasonal change 24 h": "Seas. 24 h", "Seasonal change 168 h": "Seas. 168 h", "Direct + anchor skip": "Direct+skip",
      "AR-Ridge ($\\Delta D$)": "AR-Ridge", "Ridge ($\\Delta D$)": "Ridge", "XGBoost (direct)": "XGB", "XGBoost ($\\Delta D$)": "XGB-$\\Delta D$",
      "Ridge (direct)": "Ridge (dir.)", "Persistence": "Persist."}
t7["Best"] = [BS.get(TN[b_], TN[b_]) for b_ in best]
for c in t7.columns[1:-1]: t7[c] = t7[c].map(lambda v: f"{v:.1f}")
write_tex("table7_regimes", t7, f"MAE (MW) by regime on the locked evaluation set. Thresholds from the training period: $|\\Delta D|\\geq{Q_RAMP:.0f}$ MW and demand $\\geq{Q_DEM:.0f}$ MW; regimes are defined retrospectively on the target hour. The last column names the lowest-MAE model among all models of Table~\\ref{{tab:main}}.",
          "tab:regimes", align="lr" + "r" * len(R_KEYS) + "l", breaks=(1,),
          note="Persist. = persistence; XGB = XGBoost (direct); Ridge = Ridge ($\\Delta D$); Ridge (dir.) = Ridge (direct). Persistence error inside the ramp regimes equals the mean absolute ramp by construction, because the regimes are selected on the realised change.")

# ============================================================================================================
# TABLE A  data quality
# ============================================================================================================
tA = pd.DataFrame({"Count": [log["raw_rows"], log["off_grid_rows_dropped"], log["duplicate_timestamps"], log["conflicting_timestamps_set_unavailable"],
                             log["hourly_grid_length"], log["grid_hours_without_observation"], sum(log["gross_error_flagged"].values()),
                             log["values_filled_by_ffill(max2h)"]["demand_mw"], log["remaining_missing_after_fill"]["demand_mw"],
                             log["valid_samples"]["train"], log["valid_samples"]["val"], log["valid_samples"]["eval"]]},
                  index=["Raw rows", "Off-grid rows dropped", "Timestamps with duplicate rows", "Conflicting timestamps set unavailable",
                         "Hourly grid length", "Grid hours without a demand value (incl. conflicting)", "Gross-error flags (all 9 features)",
                         "Demand values filled by causal forward fill (max 2 h)", "Demand hours still missing after fill",
                         "Valid samples, training", "Valid samples, validation", "Valid samples, evaluation"])
register("TableA", tA); tAv = tA.copy(); tAv["Count"] = tAv["Count"].map(lambda v: f"{int(v):,}".replace(",", "{,}"))
write_tex("tableA_data_quality", tAv, "Data-quality accounting for the PGCB series.", "tab:dq", align="lr", breaks=(9,))

# ============================================================================================================
# APPENDIX SENSITIVITY TABLE (3B, seed 42, from saved predictions)
# ============================================================================================================
VARS = ["lr3e-4", "lr3e-3", "dropout0.0", "dropout0.3", "patience6", "patience24", "lossMAE"]
VNAME = {"base": "Baseline (lr $10^{-3}$, dropout 0.10, patience 12, MSE)", "lr3e-4": "lr $3\\times10^{-4}$", "lr3e-3": "lr $3\\times10^{-3}$",
         "dropout0.0": "dropout 0.0", "dropout0.3": "dropout 0.3", "patience6": "patience 6", "patience24": "patience 24", "lossMAE": "MAE loss"}
sens, selected = {}, {}
for m, s1 in [("Direct", "Direct_Transformer"), ("RTT", "RTT")]:
    rr = {}
    for v in ["base"] + VARS:
        fn = {sp: (f"pred_{s1}_s42_{sp}.npy" if v == "base" else f"pred_{m}_{v}_s42_{sp}.npy") for sp in ["val", "eval"]}
        if all(f in FILES for f in fn.values()):
            rr[v] = {sp: metrics(y[sp], np.load(FILES[fn[sp]]))["MAE"] for sp in fn}
        else: print(f"  sensitivity file missing: {m} {v}")
    sens[m] = rr; selected[m] = min(rr, key=lambda v: rr[v]["val"]) if rr else None
rows = []
for v in ["base"] + VARS:
    row = {}
    for m in ["Direct", "RTT"]:
        if v in sens[m]:
            star = "$^{*}$" if selected[m] == v else ""
            row[f"{m} val"] = f"{sens[m][v]['val']:.1f}"; row[f"{m} eval"] = f"{sens[m][v]['eval']:.1f}{star}"
    rows.append(pd.Series(row, name=VNAME[v]))
tS = pd.DataFrame(rows)
write_tex("tableS_sensitivity", tS, "One-factor-at-a-time sensitivity of the matched pair (seed 42; MAE in MW). An asterisk marks the setting with the lowest validation MAE.",
          "tab:sens", align="lrrrr", index_name="Setting",
          note="Single runs; repeated executions of the same configuration differ because GPU training is not bit-wise deterministic, so differences of a few tens of MW are within run-to-run noise.")
register("Sensitivity", pd.DataFrame([{**{"model": m, "variant": v}, **sens[m][v]} for m in sens for v in sens[m]]).set_index(["model", "variant"]))

# ============================================================================================================
# TABLE A2  multi-horizon (stage 5)
# ============================================================================================================
if "table_multihorizon.csv" in FILES:
    mh = pd.read_csv(FILES["table_multihorizon.csv"]).set_index("horizon_h")
    tH = pd.DataFrame({"$n_{\\mathrm{eval}}$": [f"{int(r.n_eval):,}".replace(",", "{,}") for r in mh.itertuples()],
                       "Persistence": [f"{r.persistence_MAE:.1f}" for r in mh.itertuples()],
                       "Direct": [pm(r.Direct_MAE_mean, r.Direct_MAE_std) for r in mh.itertuples()],
                       "RTT": [pm(r.RTT_MAE_mean, r.RTT_MAE_std) for r in mh.itertuples()],
                       "Reduction\n(MW)": [f"{r.reduction_MW:.1f}" for r in mh.itertuples()],
                       "Rel. (%)": [f"{r.reduction_pct:.1f}" for r in mh.itertuples()],
                       "24 h CI\n(MW)": [f"[{r.CI24_lo:.1f}, {r.CI24_hi:.1f}]" for r in mh.itertuples()]}, index=[f"{h} h" for h in mh.index])
    write_tex("tableA2_multihorizon", tH, "Matched Direct--RTT comparison at longer horizons (pre-specified configuration, three seeds; MAE in MW). The 1~h row is the main result.",
              "tab:horizon", align="lrrrrrrc", index_name="Horizon", note="RTT had lower MAE than Direct in all three seeds at every horizon.")
    register("TableA2", mh.drop(columns=["RTT_lower_in_all_seeds"]))
else:
    print("  table_multihorizon.csv not found (attach stage 5)")

# ============================================================================================================
# FIGURES  (journal single column: 6.5 in wide, 12 pt black text, units in brackets, PNG 300 dpi + vector PDF)
# Only content that is NOT in a table: learning curves, bias pattern, hourly pattern, negative-ramp behaviour, error tail.
# ============================================================================================================
W, H = 6.5, 3.9
STY = {"persistence": dict(color="#7f7f7f", marker="x", ls=":", lw=1.4, zorder=2),
       "Ridge_delta": dict(color="#CC79A7", marker="P", ls="-.", lw=1.4, zorder=2),
       "XGBoost": dict(color="#009E73", marker="D", ls="--", lw=1.4, zorder=3),
       "Direct Transformer": dict(color="#D55E00", marker="s", ls="--", lw=1.6, zorder=3),
       "Direct + anchor skip": dict(color="#E69F00", marker="v", ls="-.", lw=1.6, zorder=3),
       "RTT": dict(color="#0072B2", marker="o", ls="-", lw=2.4, zorder=5)}          # focal method: saturated, on top
LBL = {"persistence": "Persistence", "Ridge_delta": "Ridge ($\\Delta D$)", "XGBoost": "XGBoost", "Direct Transformer": "Direct",
       "Direct + anchor skip": "Direct + skip", "RTT": "RTT"}
def ptitle(ax, t): ax.set_title(t, loc="left", fontweight="bold")
def finish(name, fig, axs, extra=()):
    hs, ls_ = [], []
    for ax in list(axs) + list(extra):
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in ls_ and not l_.startswith("_"): hs.append(h_); ls_.append(l_)
    ncol = min(len(ls_), 3); rows = int(np.ceil(len(ls_) / ncol)); bottom = 0.075 * rows * (3.4 / H) + 0.02
    fig.legend(hs, ls_, loc="lower center", ncol=ncol, frameon=False, markerscale=1.8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=1.2, rect=[0, bottom, 1, 1])
    fig.savefig(f"{FG}/{name}.png"); fig.savefig(f"{FG}/{name}.pdf")
    if HAVE_IP: display(Image(filename=f"{FG}/{name}.png"))          # shows the saved file whatever the matplotlib backend is
    else: plt.show()
    plt.close(fig)
def sty(k, ms=4): d = dict(STY[k]); return dict(color=d["color"], marker=d["marker"], ls=d["ls"], lw=d["lw"], ms=ms, zorder=d["zorder"], label=LBL[k])

# ---- Figure 1: learning curves (stage-1 histories) ----
fig, axs = plt.subplots(1, 2, figsize=(W, H))
for ax, (nm, key, ttl) in zip(axs, [("Direct_Transformer", "Direct Transformer", "(a) Direct"), ("RTT", "RTT", "(b) RTT")]):
    for s in SEEDS:
        f = f"hist_{nm}_s{s}.json"
        if f not in FILES: continue
        h = json.load(open(FILES[f])); ep = np.arange(1, len(h["loss"]) + 1); b_ = int(np.argmin(h["val_loss"]))
        ax.plot(ep, h["loss"], color=STY[key]["color"], lw=1.3, ls="-")
        ax.plot(ep, h["val_loss"], color=STY[key]["color"], lw=1.3, ls="--")
        ax.plot(b_ + 1, h["val_loss"][b_], "o", color=STY[key]["color"], ms=4)
    ptitle(ax, ttl); ax.set_xlabel("Epoch (#)"); ax.set_ylabel("MSE (std. units)"); ax.set_yscale("log"); ax.grid(alpha=.3)
    lo, hi_ = ax.get_ylim(); tk = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0) if lo <= t <= hi_]
    ax.set_yticks(tk); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[0].plot([], [], color="black", ls="-", lw=1.3, label="Train"); axs[0].plot([], [], color="black", ls="--", lw=1.3, label="Validation")
axs[0].plot([], [], "o", color="black", ms=4, label="Best epoch")
finish("fig1_learning_curves", fig, axs)

# ---- Figure 2: bias pattern (hour of day, demand level) ----
dec_edges = np.quantile(data["D_t"][o["train"]], np.linspace(0, 1, 11)); dec = np.digitize(Dt, dec_edges[1:-1])
fig, axs = plt.subplots(1, 2, figsize=(W, H))
for k in ["Direct Transformer", "Direct + anchor skip", "RTT"]:
    if k not in SE: continue
    axs[0].plot(range(24), [SE[k][hour == h].mean() for h in range(24)], **sty(k, 3))
    axs[1].plot(range(1, 11), [SE[k][dec == q].mean() for q in range(10)], **sty(k, 4))
for ax in axs: ax.axhline(0, color="black", lw=.8); ax.grid(alpha=.3); ax.set_ylabel("Mean error (MW)")
ptitle(axs[0], "(a) By hour"); axs[0].set_xlabel("Target hour (h)")
ptitle(axs[1], "(b) By demand level"); axs[1].set_xlabel("Decile of $D_t$ (#)"); axs[1].set_xticks([2, 4, 6, 8, 10])
finish("fig2_bias_diagnostics", fig, axs)

# ---- Figure 3: (a) MAE by hour, (b) large negative ramps ----
neg = ramp <= -Q_RAMP
fig, axs = plt.subplots(1, 2, figsize=(W, H))
for k in ["persistence", "Ridge_delta", "XGBoost", "Direct Transformer", "RTT"]:
    if k in AEm: axs[0].plot(range(24), [AEm[k][hour == h].mean() for h in range(24)], **sty(k, 3))
ptitle(axs[0], "(a) MAE by hour"); axs[0].set_xlabel("Target hour (h)"); axs[0].set_ylabel("MAE (MW)"); axs[0].grid(alpha=.3)
for k in ["Direct Transformer", "XGBoost", "RTT"]:
    if k in P["eval"]:
        axs[1].scatter(ramp[neg], (P["eval"][k].mean(0) - Dt)[neg], s=6, alpha=.5, color=STY[k]["color"], marker=STY[k]["marker"],
                       label=LBL[k], linewidths=0, zorder=STY[k]["zorder"])
lim = [ramp[neg].min() - 100, 0]; axs[1].plot(lim, lim, color="black", lw=1, label="Perfect", zorder=6)
ptitle(axs[1], "(b) Negative ramps"); axs[1].set_xlabel("Actual change (MW)"); axs[1].set_ylabel("Predicted change (MW)")
axs[1].grid(alpha=.3)
finish("fig3_hourly_and_negative_ramps", fig, axs)
nr = pd.DataFrame([{"model": DISP[k], "MAE": AEm[k][neg].mean(), "bias": SE[k][neg].mean(), "mean_predicted_change": (P["eval"][k].mean(0) - Dt)[neg].mean(),
                    "mean_actual_change": ramp[neg].mean(), "predicted_over_actual": (P["eval"][k].mean(0) - Dt)[neg].mean() / ramp[neg].mean(),
                    "hours_drop_underestimated_pct": 100 * np.mean((P["eval"][k].mean(0) - Dt)[neg] > ramp[neg])} for k in P["eval"]]).set_index("model")
nr.round(2).to_csv(f"{TB}/support_negative_ramps.csv"); register("NegRamps", nr)
hrs = pd.Series(hour[neg]).value_counts().sort_index().reindex(range(24), fill_value=0); hrs.to_csv(f"{TB}/support_neg_ramp_hour_counts.csv", header=["count"])
print(f"\nlarge negative ramps: n={int(neg.sum())}, mean change {ramp[neg].mean():.0f} MW; most frequent target hours (hour: count): {({int(k): int(v) for k, v in hrs.sort_values(ascending=False).head(3).items()})}")

# ---- Figure 4: error tail, RTT vs XGBoost (direct) ----
a_ref, a_rtt = AEm["XGBoost"], AEm["RTT"]; dlt = a_ref - a_rtt; order = np.argsort(-a_ref); tot = dlt.sum()
fig, axs = plt.subplots(1, 2, figsize=(W, H))
for k, arr in [("XGBoost", a_ref), ("RTT", a_rtt)]:
    xs = np.sort(arr); d_ = sty(k, 0); d_.pop("ms"); d_.pop("marker"); axs[0].plot(xs, 1 - np.arange(1, len(xs) + 1) / len(xs), **d_)
axs[0].set_yscale("log"); axs[0].set_ylim(bottom=1.0 / N)
ptitle(axs[0], "(a) Error tail"); axs[0].set_xlabel("Absolute error (MW)"); axs[0].set_ylabel("Hours above error (fraction)"); axs[0].grid(alpha=.3); axs[0].set_xlim(left=0)
frac = 100 * np.arange(1, N + 1) / N; cum = 100 * np.cumsum(dlt[order]) / tot
axs[1].plot(frac, cum, color=STY["RTT"]["color"], lw=2.4); axs[1].axhline(100, color="black", lw=.8, ls=":")
txt = []
for q in (1, 5):
    i = int(q / 100 * N) - 1; axs[1].plot(frac[i], cum[i], "o", color="black", ms=5); txt.append(f"Worst {q}%: {cum[i]:.1f}%")
axs[1].text(0.04, 0.96, "\n".join(txt), transform=axs[1].transAxes, va="top", ha="left")
axs[1].set_xscale("log"); ptitle(axs[1], "(b) Source of gain"); axs[1].set_xlabel("Worst XGBoost hours (%)"); axs[1].set_ylabel("Share of RTT gain (%)"); axs[1].grid(alpha=.3)
finish("fig4_error_tail_rtt_vs_xgboost", fig, axs)
tail = pd.DataFrame({"value": {"RTT lower-loss hours (%)": 100 * np.mean(dlt > 0), "mean gain (MW)": dlt.mean(), "median gain (MW)": np.median(dlt),
                               "mean gain when RTT wins (MW)": dlt[dlt > 0].mean(), "mean loss when RTT loses (MW)": -dlt[dlt < 0].mean(),
                               "share of gain from worst 1% XGBoost hours (%)": 100 * dlt[order[:int(.01 * N)]].sum() / tot,
                               "share of gain from worst 5% XGBoost hours (%)": 100 * dlt[order[:int(.05 * N)]].sum() / tot,
                               "P99 abs error XGBoost (MW)": np.percentile(a_ref, 99), "P99 abs error RTT (MW)": np.percentile(a_rtt, 99)}})
tail.round(2).to_csv(f"{TB}/support_tail_rtt_vs_xgboost.csv"); register("Tail", tail); print("\n", tail.round(2).to_string())

# ============================================================================================================
# FROZEN-NUMBER CHECK  (flags a wrong or stale file; does not stop the run)
# ============================================================================================================
def mae(k): return STAT["eval"][k]["MAE"][0] if k in STAT["eval"] else np.nan
red = {(r.key_a, r.key_b): r.reduction_MW for r in t6.itertuples()}
CHK = [("persistence MAE", mae("persistence"), 364.121, .01), ("RTT MAE", mae("RTT"), 244.220, .01), ("Direct MAE", mae("Direct Transformer"), 629.983, .01),
       ("XGBoost MAE", mae("XGBoost"), 326.080, .01), ("LSTM MAE", mae("LSTM"), 387.422, .01), ("Direct (tuned) MAE", mae("Direct (tuned)"), 475.556, .01),
       ("RTT (tuned) MAE", mae("RTT (tuned)"), 197.032, .01), ("Direct + skip MAE", mae("Direct + anchor skip"), 307.694, .01),
       ("Ridge Delta MAE", mae("Ridge_delta"), 164.5, .1), ("AR-Ridge MAE", mae("AR-Ridge_delta"), 157.9, .1), ("XGBoost Delta MAE", mae("XGBoost_delta"), 207.9, .1),
       ("reduction Direct->RTT", red.get(("Direct Transformer", "RTT"), np.nan), 385.762, .01), ("reduction tuned pair", red.get(("Direct (tuned)", "RTT (tuned)"), np.nan), 278.524, .01),
       ("reduction XGBoost->RTT", red.get(("XGBoost", "RTT"), np.nan), 81.860, .01), ("Q99 (MW)", Q99, 13307, 1), ("Q90 demand", Q_DEM, 11266, 1), ("Q90 |ramp|", Q_RAMP, 625, 1),
       ("sens. Direct lr3e-3 eval", sens["Direct"].get("lr3e-3", {}).get("eval", np.nan), 514.5, .1), ("sens. RTT lr3e-3 eval", sens["RTT"].get("lr3e-3", {}).get("eval", np.nan), 188.2, .1)]
chk = pd.DataFrame([dict(item=n, computed=c, frozen=f, ok=bool(abs(c - f) <= t)) for n, c, f, t in CHK])
chk.round(3).to_csv(f"{TB}/frozen_check.csv", index=False)
print("\nFROZEN-NUMBER CHECK (all should be True)\n", chk.round(3).to_string(index=False))

pd.DataFrame(NUM).to_csv(f"{OUT}/final_numbers.csv", index=False)

# ============================================================================================================
# REPO SKELETON (no zip)
# ============================================================================================================
used = sorted({os.path.basename(FILES[n]) for k, (_, _, pat, seeds) in SPEC.items() for sp in P for s in seeds
               for n in [pat.format(s=s, sp=sp)] if n in FILES})
man = pd.DataFrame([dict(file=n, bytes=os.path.getsize(FILES[n]), n_values=int(np.load(FILES[n]).size), sha256=hashlib.sha256(open(FILES[n], "rb").read()).hexdigest()) for n in used])
man.to_csv(f"{RP}/predictions_manifest.csv", index=False)
def ver(p):
    try: return imd.version(p)
    except Exception: return None
open(f"{RP}/requirements.txt", "w").write("\n".join(f"{p}=={ver(p)}" for p in ["numpy", "pandas", "scipy", "matplotlib", "tensorflow", "xgboost", "openpyxl"] if ver(p)) + "\n")
open(f"{RP}/README.md", "w").write(f"""# Residual-target learning for one-hour-ahead load forecasting - code and results

Matched Transformer study on the PGCB hourly demand series (target formulation: direct vs residual).

## Layout
- `scripts/` - one script per stage (stage1 ... stage6). Each stage is a single self-contained file (library + run).
- `results/` - tables (`.csv`, `.tex`), figures (`.png`, 300 dpi) and `final_numbers.csv` (every number quoted in the paper).
- `predictions_manifest.csv` - the saved prediction files behind every table (name, size, SHA-256).
- `requirements.txt` - package versions used.

## Reproducing the tables and figures
Stage 6 recomputes all tables and figures from the saved prediction files and needs no training.
Neural training uses GPU kernels that are not bit-wise deterministic: retraining with the same seed gives slightly different
numbers, therefore the released prediction files are the reference for the reported results.

## Protocol (summary)
Chronological split by target timestamp: training up to 2022-12-31, validation 2023, locked evaluation 2024-01-01 to 2025-06-17 12:00.
Train-only scaling. Adam 1e-3, MSE, batch 256, max 100 epochs, early stopping (patience 12), seeds 17/42/73.
Sample counts: {log['valid_samples']['train']} / {log['valid_samples']['val']} / {log['valid_samples']['eval']}.

## Data
The raw PGCB file is not redistributed here unless the licence allows it; add the source or DOI before release.
""")
print("\nDONE. Tables:", sorted(os.listdir(TB))); print("Figures:", sorted(os.listdir(FG))); print("Repo:", sorted(os.listdir(RP)), "| numbers:", len(NUM))
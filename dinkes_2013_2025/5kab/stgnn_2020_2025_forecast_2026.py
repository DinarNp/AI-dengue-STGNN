"""
STGNN on 5 kabupaten, DINKES monthly cases 2020-2025 + NASA POWER climate,
with and without GEE MODIS NDVI. Then a recursive Jan-Dec 2026 forecast.

Same model code as the webapp / compare_stgnn_history_length.py:
    data/preprocessor.py, models/graph_constructor.py, models/stgnn.py, training/trainer.py
Each sample uses the previous WINDOW (4) months of features to predict the next month.
A sample belongs to train/val/test by its TARGET month.

Stage 1 - evaluation (scores the model on data it never saw)
    train : targets May 2020 - Jun 2024
    val   : Jul 2024 - Dec 2024 (early stopping / best epoch)
    test  : Jan 2025 - Dec 2025
Stage 2 - 2026 forecast
    retrain: train targets May 2020 - Jun 2025, val Jul - Dec 2025
    forecast Jan 2026 from Sep-Dec 2025; each forecast month is fed back as the case
    input for the next month (recursive). Climate/NDVI inputs for 2026 are the observed
    values in drivers_2026.csv (fetch_drivers_2026.py).

Missing DINKES months (Gunung Kidul Dec 2025, Sleman Nov-Dec 2025) are filled with a
seasonal estimate: mean of the same month 2020-2024, scaled by the ratio of 2025's known
months to the same months in 2020-2024. They are used as inputs but never scored.

Variants: "no_ndvi" (NDVI column dropped -> preprocessor sets constant) and "ndvi".
Seeds: --seeds (default 5); results are reported per seed and for the seed ensemble (mean).

Usage (repo root, env explain-dengue):
    python dinkes_2013_2025/5kab/stgnn_2020_2025_forecast_2026.py --seeds 5
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from config.config import Config  # noqa: E402
from data.dataset import collate_fn  # noqa: E402
from data.preprocessor import DengueDataPreprocessor  # noqa: E402
from models.graph_constructor import GraphConstructor  # noqa: E402
from models.stgnn import STGNNDenguePredictor  # noqa: E402
from training.trainer import DengueTrainer  # noqa: E402

DATA = os.path.join(HERE, "dinkes_nasa_power_ndvi_monthly_2013_2025.csv")
DRIVERS = os.path.join(HERE, "drivers_2026.csv")
START_YEAR = 2020
STAGES = {
    "eval": {"val": pd.Timestamp("2024-07-01"), "test": pd.Timestamp("2025-01-01")},
    "forecast": {"val": pd.Timestamp("2025-07-01"), "test": pd.Timestamp("2026-01-01")},
}
DROP = ["NDVI_filled", "Precipitation_Sum"]  # not model features


# ------------------------------------------------------------------ data
def seasonal_fill(df):
    """Fill missing 2025 cases per region; returns df and list of filled (region, month)."""
    df = df.copy()
    filled = []
    for r, g in df.groupby("Region"):
        miss = g[g.Cases.isna()]
        if miss.empty:
            continue
        assert (miss.Year == 2025).all(), f"unexpected missing months for {r}: {miss[['Year','Month']]}"
        known = g[(g.Year == 2025) & g.Cases.notna()].Month.tolist()
        past = g[g.Year.between(2020, 2024)]
        ratio = (g[(g.Year == 2025) & g.Month.isin(known)].Cases.sum()
                 / past[past.Month.isin(known)].groupby("Year").Cases.sum().mean())
        for i, row in miss.iterrows():
            base = past[past.Month == row.Month].Cases.mean()
            df.loc[i, "Cases"] = round(base * ratio)
            filled.append((r, int(row.Month)))
            print(f"  seasonal fill {r} 2025-{int(row.Month):02d}: {base:.1f} x {ratio:.2f} = {df.loc[i, 'Cases']:.0f}")
    return df, filled


def load(ndvi, start_year=START_YEAR):
    df = pd.read_csv(DATA).rename(columns={"Dinkes_Cases": "Cases"})
    df = df[df.Year >= start_year].drop(columns=DROP, errors="ignore")
    df = df.sort_values(["Region", "Year", "Month"]).reset_index(drop=True)
    df, filled = seasonal_fill(df)
    drv = pd.read_csv(DRIVERS)
    drv = drv[[c for c in df.columns if c in drv.columns and c != "Cases"]]
    if not ndvi:
        df, drv = df.drop(columns="NDVI"), drv.drop(columns="NDVI")
    return df, drv, filled


# ------------------------------------------------------------------ helpers
class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return torch.FloatTensor(self.X[i]), torch.FloatTensor(self.y[i])


def to_tnf(features, n_nodes):
    T = len(features) // n_nodes
    return features.reshape(n_nodes, T, -1).transpose(1, 0, 2)  # (T, N, F)


def build_sequences(features, targets, dates, n_nodes, window, val_start, test_start):
    feats = to_tnf(features, n_nodes)
    targs = targets.reshape(n_nodes, -1).T
    out = {"train": [], "val": [], "test": []}
    for t in range(window, len(dates)):
        split = "test" if dates[t] >= test_start else "val" if dates[t] >= val_start else "train"
        out[split].append((feats[t - window:t], targs[t], dates[t], t))
    return out


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_x(model, X, adj, device, log1p):
    model.eval()
    with torch.no_grad():
        p = model(torch.FloatTensor(np.asarray(X)).to(device), adj)["predictions"].cpu().numpy()
    p = p.reshape(p.shape[0], -1)
    if log1p:
        p = np.expm1(np.maximum(p, 0))
    return np.maximum(p, 0)


def metrics(y, p):
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}


def prepare(df):
    """Run the webapp preprocessor; returns pre, features, targets, meta, config."""
    config = Config()
    pre = DengueDataPreprocessor(config)
    features, targets, meta = pre.preprocess_data(df)
    ac = meta["adaptive_config"]
    config.LEARNING_RATE, config.DROPOUT = ac["LEARNING_RATE"], ac["DROPOUT"]
    config.BATCH_SIZE, config.WEIGHT_DECAY = ac["BATCH_SIZE"], ac["WEIGHT_DECAY"]
    config.EPOCHS, config.EARLY_STOPPING_PATIENCE = ac["EPOCHS"], ac["PATIENCE"]
    return pre, features, targets, meta, config


def train_one(seed, seqs, meta, config, adj):
    ac = meta["adaptive_config"]

    def loader(split, shuffle):
        return DataLoader(SeqDataset([s[0] for s in seqs[split]], [s[1] for s in seqs[split]]),
                          batch_size=ac["BATCH_SIZE"], shuffle=shuffle,
                          collate_fn=collate_fn, drop_last=shuffle)

    set_seed(seed)
    trainer = DengueTrainer(config)
    trainer.set_metadata(meta)
    model = STGNNDenguePredictor(config=config, input_dim=len(meta["feature_cols"]),
                                 hidden_dim=ac.get("HIDDEN_DIM", config.HIDDEN_DIM), output_dim=1,
                                 num_layers=ac.get("NUM_LAYERS", config.NUM_LAYERS))
    model, hist = trainer.train(model, loader("train", True), loader("val", False), adj)
    return model, trainer.device, hist


def features_for(pre, df, feature_cols):
    """Recompute features for df with the scaler fitted at training time."""
    d = pre.create_date_features(df)
    d = pre.create_lag_features(d)
    d = pre.handle_missing_values(d)
    d["Kecamatan_encoded"] = 0
    for c in feature_cols:
        if c not in d.columns:
            d[c] = 0
    return pre.scaler.transform(d[feature_cols])


# ------------------------------------------------------------------ stages
def run_eval(df, filled, regions, dates, seeds, window):
    pre, features, targets, meta, config = prepare(df)
    log1p = meta["target_transform"] == "log1p"
    n = len(regions)
    raw = df.Cases.values.astype(float)
    st = STAGES["eval"]
    seqs = build_sequences(features, targets, dates, n, window, st["val"], st["test"])
    raw_seqs = build_sequences(features, raw, dates, n, window, st["val"], st["test"])
    y = np.stack([s[1] for s in raw_seqs["test"]])
    tdates = [s[2] for s in raw_seqs["test"]]
    mask = np.ones_like(y, bool)  # exclude seasonally filled months from scoring
    for r, m in filled:
        mask[[d.month for d in tdates].index(m), regions.index(r)] = False

    adj = torch.FloatTensor(GraphConstructor(config).build_spatial_adjacency(
        meta["location_coords"], k_neighbors=3))
    cases = raw.reshape(n, -1).T
    idx = [s[3] for s in raw_seqs["test"]]
    base = {"persistence (last month)": cases[[i - 1 for i in idx]],
            "mean of last 4 months": np.stack([cases[i - 4:i].mean(0) for i in idx]),
            "same month last year": cases[[i - 12 for i in idx]]}

    runs, preds = [], []
    for seed in seeds:
        t0 = time.time()
        model, dev, hist = train_one(seed, seqs, meta, config, adj)
        p = predict_x(model, [s[0] for s in seqs["test"]], adj, dev, log1p)
        m = metrics(y[mask], p[mask])
        m.update(seed=seed, best_epoch=hist.get("best_epoch"), seconds=round(time.time() - t0, 1))
        runs.append(m)
        preds.append(p)
        print(f"  [eval] seed {seed}: MAE {m['mae']:.2f} RMSE {m['rmse']:.2f} R2 {m['r2']:.3f} "
              f"best epoch {m['best_epoch']}", flush=True)
    ens = np.mean(preds, 0)
    em = metrics(y[mask], ens[mask])
    em["per_region_mae"] = {r: float(mean_absolute_error(y[mask[:, j], j], ens[mask[:, j], j]))
                            for j, r in enumerate(regions)}
    return {
        "n_sequences": {k: len(v) for k, v in seqs.items()},
        "target_transform": meta["target_transform"],
        "test_dates": [f"{d:%Y-%m}" for d in tdates],
        "y_test": y.tolist(), "scored_mask": mask.tolist(),
        "runs": runs,
        "seed_mean": {k: float(np.mean([r[k] for r in runs])) for k in ("mae", "rmse", "r2")},
        "seed_std": {k: float(np.std([r[k] for r in runs])) for k in ("mae", "rmse", "r2")},
        "ensemble": em, "ensemble_pred": ens.tolist(),
        "baselines": {k: {**metrics(y[mask], v[mask]),
                          "per_region_mae": {r: float(mean_absolute_error(y[mask[:, j], j], v[mask[:, j], j]))
                                             for j, r in enumerate(regions)}}
                      for k, v in base.items()},
    }


def run_forecast(df, drv, regions, dates, seeds, window):
    pre, features, targets, meta, config = prepare(df)
    log1p = meta["target_transform"] == "log1p"
    n = len(regions)
    st = STAGES["forecast"]
    seqs = build_sequences(features, targets, dates, n, window, st["val"], st["test"])
    adj = torch.FloatTensor(GraphConstructor(config).build_spatial_adjacency(
        meta["location_coords"], k_neighbors=3))
    cols = meta["feature_cols"]

    fut = drv.copy()
    fut["Cases"] = np.nan
    full = pd.concat([df, fut[df.columns]], ignore_index=True).sort_values(
        ["Region", "Year", "Month"]).reset_index(drop=True)
    months = sorted(fut.Month.unique())  # 1..11 inputs -> forecasts for 1..12
    T_hist = len(dates)

    all_fc = []
    for seed in seeds:
        model, dev, hist = train_one(seed, seqs, meta, config, adj)
        work = full.copy()
        fc = []
        for k in range(12):  # target month k+1 of 2026
            avail = work[(work.Year < 2026) | (work.Month <= k)].reset_index(drop=True)
            feats = to_tnf(features_for(pre, avail, cols), n)
            p = predict_x(model, [feats[-window:]], adj, dev, log1p)[0]
            fc.append(p)
            if k + 1 in months:  # feed back as input for the next month
                for j, r in enumerate(regions):
                    work.loc[(work.Region == r) & (work.Year == 2026) & (work.Month == k + 1), "Cases"] = p[j]
        fc = np.stack(fc)
        all_fc.append(fc)
        print(f"  [forecast] seed {seed}: best epoch {hist.get('best_epoch')}, 2026 total "
              + ", ".join(f"{r[:10]} {fc[:, j].sum():.0f}" for j, r in enumerate(regions)), flush=True)
    all_fc = np.stack(all_fc)  # (seeds, 12, N)
    return {"per_seed": all_fc.tolist(), "ensemble": all_fc.mean(0).tolist(),
            "seed_min": all_fc.min(0).tolist(), "seed_max": all_fc.max(0).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--window", type=int, default=Config.WINDOW_SIZE_MONTHLY)
    ap.add_argument("--variants", default="no_ndvi,ndvi")
    ap.add_argument("--start-year", type=int, default=START_YEAR)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(HERE, f"results_{args.start_year}_2025_forecast_2026.json")
    seeds = list(range(args.seeds))

    results = {"window": args.window, "seeds": seeds, "start_year": args.start_year,
               "stages": {k: {kk: f"{vv:%Y-%m}" for kk, vv in v.items()} for k, v in STAGES.items()},
               "variants": {}}
    for v in args.variants.split(","):
        print(f"\n===== {v} =====")
        df, drv, filled = load(ndvi=(v == "ndvi"), start_year=args.start_year)
        regions = sorted(df.Region.unique())
        n = len(regions)
        assert df.groupby("Region").size().nunique() == 1 and df.Cases.notna().all()
        dates = pd.to_datetime(dict(year=df.Year, month=df.Month, day=1))[: len(df) // n].tolist()
        results["regions"] = regions
        results["filled_2025"] = filled
        results["history"] = {r: df[df.Region == r].Cases.tolist() for r in regions}
        results["history_dates"] = [f"{d:%Y-%m}" for d in dates]
        results["variants"][v] = {
            "eval": run_eval(df, filled, regions, dates, seeds, args.window),
            "forecast_2026": run_forecast(df, drv, regions, dates, seeds, args.window),
        }
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=float)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()

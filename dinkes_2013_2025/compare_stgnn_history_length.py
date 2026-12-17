"""
Does training the webapp's STGNN on a longer history (2013-2025) improve
predictions compared with a short history (2021-2025)?

Uses exactly the same model code as webapp_restructured (the webapp's
TrainingService imports these from the repo root):
    data/preprocessor.py        DengueDataPreprocessor (features, scaling, log1p)
    models/graph_constructor.py spatial kNN graph
    models/stgnn.py             STGNNDenguePredictor
    training/trainer.py         DengueTrainer (CombinedDengueLoss, train, evaluate)
and the adaptive hyper-parameters chosen by the preprocessor.

What differs from the webapp's run_complete_pipeline: the train/val/test split.
The webapp splits each region's rows 70/15/15 and builds windows *inside* each
split, so the test period changes with the data length and a 2021-2025 test
set contains only 2 target months per region. To compare history lengths
fairly, every experiment here is scored on the SAME target months:

    test  : Nov 2024 - Oct 2025 (12 months)
    val   : May 2024 - Oct 2024 (6 months)
    train : every earlier target month the data allows

Each sample uses the previous WINDOW months as input to predict the next month
(horizon 1), which is how webapp_restructured/app/services/prediction.py uses
the model. Inputs may come from before the split boundary (they are past data).

Experiments
    N13 : DINKES cases + NASA POWER climate, 3 regions, 2013-2025
    N21 : DINKES cases + NASA POWER climate, 3 regions, 2021-2025
    N13V, N21V : as N13, N21 plus monthly NDVI from Google Earth Engine (MOD13A3)
    W3  : webapp training CSV (SKDR cases + OpenWeather + NDVI), same 3 regions
    W5  : webapp training CSV, all 5 regions (the data behind model V.2.0)

Usage (from anywhere):
    python dinkes_2013_2025/compare_stgnn_history_length.py --seeds 5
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
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from config.config import Config  # noqa: E402
from data.dataset import collate_fn  # noqa: E402
from data.preprocessor import DengueDataPreprocessor  # noqa: E402
from models.graph_constructor import GraphConstructor  # noqa: E402
from models.stgnn import STGNNDenguePredictor  # noqa: E402
from training.trainer import DengueTrainer  # noqa: E402

NASA_FILE = os.path.join(HERE, "dinkes_nasa_power_monthly_2013_2025.csv")
NDVI_FILE = os.path.join(HERE, "dinkes_nasa_power_ndvi_monthly_2013_2025.csv")  # + GEE MOD13A3 NDVI
WEBAPP_FILE = os.path.join(ROOT, "webapp_restructured", "data", "processed",
                           "training_data_2021_2025.csv")
THREE_REGIONS = ["KAB GUNUNG KIDUL", "KAB SLEMAN", "KOTA YOGYAKARTA"]

END = pd.Timestamp("2025-10-01")        # last month with complete DINKES data
TEST_START = pd.Timestamp("2024-11-01")
VAL_START = pd.Timestamp("2024-05-01")


# ---------------------------------------------------------------- data
def load_nasa(start_year, ndvi=False):
    df = pd.read_csv(NDVI_FILE if ndvi else NASA_FILE).rename(columns={"Dinkes_Cases": "Cases"})
    df = df.sort_values(["Region", "Year", "Month"]).reset_index(drop=True)
    # Gunung Kidul May-Dec 2019 is missing in the DINKES file: linear interpolation
    df["Cases"] = df.groupby("Region")["Cases"].transform(
        lambda s: s.interpolate(limit_area="inside"))
    df = df[df["Year"] >= start_year]
    return df


def load_webapp(regions=None):
    df = pd.read_csv(WEBAPP_FILE)
    if regions:
        df = df[df["Region"].isin(regions)]
    return df


def finalize(df):
    df = df.copy()
    df["date"] = pd.to_datetime(dict(year=df.Year, month=df.Month, day=1))
    df = df[df["date"] <= END]
    df = df.sort_values(["Region", "Year", "Month"]).reset_index(drop=True)
    counts = df.groupby("Region").size()
    assert counts.nunique() == 1, f"unequal months per region: {counts.to_dict()}"
    assert df["Cases"].notna().all(), "missing case values"
    return df.drop(columns="date")


EXPERIMENTS = {
    "N13": ("DINKES + NASA POWER, 3 regions, 2013-2025", lambda: finalize(load_nasa(2013))),
    "N21": ("DINKES + NASA POWER, 3 regions, 2021-2025", lambda: finalize(load_nasa(2021))),
    "N13V": ("DINKES + NASA POWER + GEE NDVI, 3 regions, 2013-2025",
             lambda: finalize(load_nasa(2013, ndvi=True))),
    "N21V": ("DINKES + NASA POWER + GEE NDVI, 3 regions, 2021-2025",
             lambda: finalize(load_nasa(2021, ndvi=True))),
    "W3": ("Webapp CSV (SKDR + OpenWeather + NDVI), 3 regions, 2021-2025",
           lambda: finalize(load_webapp(THREE_REGIONS))),
    "W5": ("Webapp CSV (SKDR + OpenWeather + NDVI), 5 regions, 2021-2025",
           lambda: finalize(load_webapp())),
}


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return torch.FloatTensor(self.X[i]), torch.FloatTensor(self.y[i])


def build_sequences(features, targets, dates, n_nodes, window, horizon):
    """features (n_nodes*T, F) ordered region-major -> windows over all nodes."""
    T = len(features) // n_nodes
    F = features.shape[1]
    feats = features.reshape(n_nodes, T, F).transpose(1, 0, 2)   # (T, N, F)
    targs = targets.reshape(n_nodes, T).T                         # (T, N)
    out = {"train": [], "val": [], "test": []}
    for t in range(window + horizon - 1, T):
        x = feats[t - horizon - window + 1: t - horizon + 1]
        split = "test" if dates[t] >= TEST_START else "val" if dates[t] >= VAL_START else "train"
        out[split].append((x, targs[t], dates[t]))
    return out


# ---------------------------------------------------------------- run
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model, loader, adj, device, log1p):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            p = model(xb.to(device), adj)["predictions"].cpu().numpy()
            preds.append(p.reshape(p.shape[0], -1))
    p = np.concatenate(preds)
    if log1p:
        p = np.expm1(np.maximum(p, 0))
    return np.maximum(p, 0)


def metrics(y, p):
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}


def run_experiment(key, seeds, window, horizon, epochs=None, patience=None):
    desc, loader_fn = EXPERIMENTS[key]
    df = loader_fn()
    regions = sorted(df["Region"].unique())
    n_nodes = len(regions)
    dates = pd.to_datetime(dict(year=df.Year, month=df.Month, day=1))[: len(df) // n_nodes].tolist()

    config = Config()
    config.EPOCHS_OVERRIDE, config.PATIENCE_OVERRIDE = epochs, patience
    pre = DengueDataPreprocessor(config)
    features, targets, meta = pre.preprocess_data(df)
    log1p = meta["target_transform"] == "log1p"
    raw = df["Cases"].values.astype(float)

    seqs = build_sequences(features, targets, dates, n_nodes, window, horizon)
    raw_seqs = build_sequences(features, raw, dates, n_nodes, window, horizon)
    y_test = np.stack([s[1] for s in raw_seqs["test"]])        # (12, N) original scale
    test_dates = [s[2] for s in raw_seqs["test"]]

    ac = meta["adaptive_config"]
    config.LEARNING_RATE, config.DROPOUT = ac["LEARNING_RATE"], ac["DROPOUT"]
    config.BATCH_SIZE, config.WEIGHT_DECAY = ac["BATCH_SIZE"], ac["WEIGHT_DECAY"]
    config.EPOCHS, config.EARLY_STOPPING_PATIENCE = ac["EPOCHS"], ac["PATIENCE"]

    adj = torch.FloatTensor(GraphConstructor(config).build_spatial_adjacency(
        meta["location_coords"], k_neighbors=3))

    def loader(split, shuffle):
        X = [s[0] for s in seqs[split]]
        y = [s[1] for s in seqs[split]]
        return DataLoader(SeqDataset(X, y), batch_size=ac["BATCH_SIZE"], shuffle=shuffle,
                          collate_fn=collate_fn, drop_last=shuffle)

    # Naive baselines on the same test targets, using only months known at
    # forecast time (the latest observed month is `horizon` months before target)
    T = len(df) // n_nodes
    cases = raw.reshape(n_nodes, T).T
    idx = [dates.index(d) for d in test_dates]
    h = horizon
    baselines = {
        "persistence (last month)": metrics(y_test.ravel(), cases[[i - h for i in idx]].ravel()),
        "mean of last 4 months": metrics(
            y_test.ravel(), np.stack([cases[i - h - 3:i - h + 1].mean(0) for i in idx]).ravel()),
        "same month last year": metrics(y_test.ravel(), cases[[i - 12 for i in idx]].ravel()),
    }

    runs = []
    for seed in seeds:
        set_seed(seed)
        trainer = DengueTrainer(config)
        trainer.set_metadata(meta)
        model = STGNNDenguePredictor(config=config, input_dim=len(meta["feature_cols"]),
                                     hidden_dim=ac.get("HIDDEN_DIM", config.HIDDEN_DIM),
                                     output_dim=1,
                                     num_layers=ac.get("NUM_LAYERS", config.NUM_LAYERS))
        t0 = time.time()
        model, hist = trainer.train(model, loader("train", True), loader("val", False), adj)
        p = predict(model, loader("test", False), adj, trainer.device, log1p)
        m = metrics(y_test.ravel(), p.ravel())
        m["per_region_mae"] = {r: float(mean_absolute_error(y_test[:, j], p[:, j]))
                               for j, r in enumerate(regions)}
        m["epochs"] = len(hist["train_loss"])
        m["seconds"] = round(time.time() - t0, 1)
        m["seed"] = seed
        m["predictions"] = p.tolist()
        runs.append(m)
        print(f"[{key}] seed {seed}: MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} "
              f"R2={m['r2']:.3f} epochs={m['epochs']} ({m['seconds']}s)", flush=True)

    return {
        "description": desc,
        "regions": regions,
        "months_per_region": T,
        "period": f"{dates[0]:%Y-%m} to {dates[-1]:%Y-%m}",
        "n_sequences": {k: len(v) for k, v in seqs.items()},
        "target_mean": float(raw.mean()),
        "adaptive_config": {k: v for k, v in ac.items() if not isinstance(v, np.generic)},
        "test_dates": [f"{d:%Y-%m}" for d in test_dates],
        "y_test": y_test.tolist(),
        "baselines": baselines,
        "runs": runs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="N13,N21,W3,W5")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--window", type=int, default=Config.WINDOW_SIZE_MONTHLY)
    ap.add_argument("--horizon", type=int, default=Config.FORECAST_HORIZON_MONTHLY)
    ap.add_argument("--epochs", type=int, default=None, help="override (quick test)")
    ap.add_argument("--patience", type=int, default=None, help="override (quick test)")
    ap.add_argument("--out", default=os.path.join(HERE, "results_history_length.json"))
    args = ap.parse_args()

    results = {"window": args.window, "horizon": args.horizon,
               "test_period": f"{TEST_START:%Y-%m} to {END:%Y-%m}",
               "val_period": f"{VAL_START:%Y-%m} to 2024-10", "experiments": {}}
    for key in args.experiments.split(","):
        results["experiments"][key] = run_experiment(
            key, list(range(args.seeds)), args.window, args.horizon, args.epochs, args.patience)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=float)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()

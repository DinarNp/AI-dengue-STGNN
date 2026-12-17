"""
STGNN engine shared by the training and prediction services.

Uses the same model code as the experiments in dinkes_2013_2025/ (repo root):
    data/preprocessor.py        DengueDataPreprocessor (features, scaling, log1p)
    models/graph_constructor.py spatial kNN graph
    models/stgnn.py             STGNNDenguePredictor
    training/trainer.py         DengueTrainer (best-epoch restore, collapse guard)

Training
    One monthly frame with all regencies (Region, Year, Month, Cases, Latitude,
    Longitude, climate columns, NDVI). Each sample uses the previous WINDOW months
    of features (all regencies) to predict the next month. A sample belongs to
    train/val by its TARGET month: the last VAL_MONTHS target months are the
    validation set (early stopping, best epoch); everything earlier is training.
    An ensemble of N seeds is trained; predictions are the mean over seeds.

Checkpoint (one .pth file, torch.save of a dict)
    format          'stgnn_ensemble_v1'
    state_dicts     list of model state_dicts, one per seed
    model_kwargs    input_dim, hidden_dim, num_layers
    config          dict of the repo-root Config attributes used
    scaler          fitted sklearn StandardScaler
    metadata        feature_cols, regions (node order), location_coords,
                    target_transform, adaptive_config, window, ndvi_used,
                    data_period, val_period, val_metrics, baseline_metrics

Prediction
    predict_next(bundle, history_df) takes the monthly frame up to the month
    before the target (same columns as training, all regencies) and returns the
    ensemble prediction for every regency.
"""
import copy
import importlib.util
import os
import random
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

CHECKPOINT_FORMAT = 'stgnn_ensemble_v1'
CLIMATE_COLUMNS = ['Cloud_Cover', 'Humidity', 'Precipitation_Total', 'Temperature_Min',
                   'Temperature_Max', 'Temperature_Avg', 'Pressure', 'Wind_Speed', 'Wind_Direction']
FRAME_COLUMNS = ['Year', 'Region', 'Month', 'Cases', 'Latitude', 'Longitude', 'NDVI'] + CLIMATE_COLUMNS


def _root_config_class():
    """Load Config from the repo-root config/config.py.

    The webapp has its own `config` package, which shadows the repo-root one in
    sys.modules, so the model config is loaded from its file path instead.
    """
    name = 'stgnn_root_config'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(REPO_ROOT, 'config', 'config.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name].Config


def _imports():
    from data.dataset import collate_fn
    from data.preprocessor import DengueDataPreprocessor
    from models.graph_constructor import GraphConstructor
    from models.stgnn import STGNNDenguePredictor
    from training.trainer import DengueTrainer
    return collate_fn, DengueDataPreprocessor, GraphConstructor, STGNNDenguePredictor, DengueTrainer


def engine_available() -> bool:
    try:
        _root_config_class()
        _imports()
        return True
    except Exception as e:  # pragma: no cover - environment dependent
        print(f"STGNN engine unavailable: {e}")
        return False


# ---------------------------------------------------------------- helpers
def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)



def prepare_frame(df: pd.DataFrame, use_ndvi: bool = True) -> pd.DataFrame:
    """Sort region-major and check that every region has the same months."""
    df = df.copy()
    missing = [c for c in FRAME_COLUMNS if c not in df.columns and not (c == 'NDVI' and not use_ndvi)]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    if not use_ndvi and 'NDVI' in df.columns:
        df = df.drop(columns='NDVI')  # preprocessor then uses a constant NDVI
    df = df.sort_values(['Region', 'Year', 'Month']).reset_index(drop=True)
    counts = df.groupby('Region').size()
    if counts.nunique() != 1:
        raise ValueError(f'Regions have different numbers of months: {counts.to_dict()}')
    months = df.groupby('Region')[['Year', 'Month']].apply(lambda g: list(zip(g.Year, g.Month)))
    if len({tuple(m) for m in months}) != 1:
        raise ValueError('Regions cover different months')
    if df['Cases'].isna().any():
        raise ValueError('Missing case values')
    return df


def _features(pre, df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """Recompute features with an already fitted scaler (same steps as preprocess_data)."""
    d = pre.create_date_features(df)
    d = pre.create_lag_features(d)
    d = pre.handle_missing_values(d)
    d['Kecamatan_encoded'] = 0
    for c in feature_cols:
        if c not in d.columns:
            d[c] = 0
    return pre.scaler.transform(d[feature_cols])


def _to_tnf(features: np.ndarray, n_nodes: int) -> np.ndarray:
    T = len(features) // n_nodes
    return np.ascontiguousarray(features.reshape(n_nodes, T, -1).transpose(1, 0, 2))  # (T, N, F)


def _metrics(y, p) -> Dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {'mae': float(mean_absolute_error(y, p)),
            'rmse': float(np.sqrt(mean_squared_error(y, p))),
            'r2': float(r2_score(y, p))}


def _apply_adaptive(config, ac: Dict):
    config.LEARNING_RATE, config.DROPOUT = ac['LEARNING_RATE'], ac['DROPOUT']
    config.BATCH_SIZE, config.WEIGHT_DECAY = ac['BATCH_SIZE'], ac['WEIGHT_DECAY']
    config.EPOCHS, config.EARLY_STOPPING_PATIENCE = ac['EPOCHS'], ac['PATIENCE']


def _config_dict(config) -> Dict:
    return {k: getattr(config, k) for k in dir(config)
            if k.isupper() and isinstance(getattr(config, k), (int, float, str, bool, type(None)))}


# ---------------------------------------------------------------- training
def train_ensemble(df: pd.DataFrame, seeds: List[int], use_ndvi: bool = True,
                   val_months: int = 6, log=print) -> Dict:
    """Train an ensemble on the monthly frame; returns the checkpoint dict."""
    from torch.utils.data import DataLoader, Dataset
    collate_fn, DengueDataPreprocessor, GraphConstructor, STGNNDenguePredictor, DengueTrainer = _imports()

    df = prepare_frame(df, use_ndvi)
    regions = sorted(df['Region'].unique())
    n = len(regions)
    dates = pd.to_datetime(dict(year=df.Year, month=df.Month, day=1))[: len(df) // n].tolist()
    window = _root_config_class().WINDOW_SIZE_MONTHLY
    if len(dates) < window + val_months + 6:
        raise ValueError(f'Need at least {window + val_months + 6} months per region, got {len(dates)}')

    config = _root_config_class()()
    pre = DengueDataPreprocessor(config)
    features, targets, meta = pre.preprocess_data(df)
    ac = meta['adaptive_config']
    _apply_adaptive(config, ac)
    log1p = meta['target_transform'] == 'log1p'

    feats = _to_tnf(features, n)
    targs = targets.reshape(n, -1).T
    raw = df['Cases'].values.astype(float).reshape(n, -1).T
    val_start = dates[-val_months]
    split = {'train': [], 'val': []}
    for t in range(window, len(dates)):
        split['val' if dates[t] >= val_start else 'train'].append(t)

    class SeqDataset(Dataset):
        def __init__(self, idx):
            self.idx = idx

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            t = self.idx[i]
            return torch.FloatTensor(feats[t - window:t]), torch.FloatTensor(targs[t])

    def loader(name, shuffle):
        return DataLoader(SeqDataset(split[name]), batch_size=ac['BATCH_SIZE'], shuffle=shuffle,
                          collate_fn=collate_fn, drop_last=shuffle)

    adj = torch.FloatTensor(GraphConstructor(config).build_spatial_adjacency(
        meta['location_coords'], k_neighbors=3))
    model_kwargs = {'input_dim': len(meta['feature_cols']),
                    'hidden_dim': ac.get('HIDDEN_DIM', config.HIDDEN_DIM),
                    'num_layers': ac.get('NUM_LAYERS', config.NUM_LAYERS)}

    X_val = np.stack([feats[t - window:t] for t in split['val']])
    y_val = raw[split['val']]
    state_dicts, val_preds, epochs = [], [], []
    for seed in seeds:
        _set_seed(seed)
        trainer = DengueTrainer(config)
        trainer.set_metadata(meta)
        model = STGNNDenguePredictor(config=config, input_dim=model_kwargs['input_dim'],
                                     hidden_dim=model_kwargs['hidden_dim'], output_dim=1,
                                     num_layers=model_kwargs['num_layers'])
        model, hist = trainer.train(model, loader('train', True), loader('val', False), adj)
        model = model.to('cpu').eval()
        state_dicts.append(copy.deepcopy(model.state_dict()))
        val_preds.append(_run(model, X_val, adj.cpu(), log1p)[0])
        epochs.append(hist.get('best_epoch'))
        log(f'seed {seed}: best epoch {hist.get("best_epoch")}, '
            f'val MAE {_metrics(y_val.ravel(), val_preds[-1].ravel())["mae"]:.2f}')

    ens = np.mean(val_preds, 0)
    persistence = raw[[t - 1 for t in split['val']]]
    return {
        'format': CHECKPOINT_FORMAT,
        'state_dicts': state_dicts,
        'model_kwargs': model_kwargs,
        'config': _config_dict(config),
        'scaler': pre.scaler,
        'metadata': {
            'feature_cols': meta['feature_cols'],
            'regions': regions,
            'location_coords': np.asarray(meta['location_coords']).tolist(),
            'target_transform': meta['target_transform'],
            'adaptive_config': {k: v for k, v in ac.items() if not isinstance(v, np.generic)},
            'window': window,
            'ndvi_used': use_ndvi,
            'seeds': list(seeds),
            'best_epochs': epochs,
            'data_period': f'{dates[0]:%Y-%m} to {dates[-1]:%Y-%m}',
            'val_period': f'{val_start:%Y-%m} to {dates[-1]:%Y-%m}',
            'n_train_samples': len(split['train']),
            'n_val_samples': len(split['val']),
            'val_metrics': _metrics(y_val.ravel(), ens.ravel()),
            'val_metrics_per_seed': [_metrics(y_val.ravel(), p.ravel()) for p in val_preds],
            'baseline_metrics': {'persistence': _metrics(y_val.ravel(), persistence.ravel())},
        },
    }


def _run(model, X: np.ndarray, adj, log1p: bool):
    """Returns (predicted cases, zero probabilities), each (batch, n_nodes)."""
    with torch.no_grad():
        out = model(torch.FloatTensor(np.ascontiguousarray(X)), adj)
    p = out['predictions'].cpu().numpy().reshape(len(X), -1)
    z = out['zero_probs'].cpu().numpy().reshape(len(X), -1) if 'zero_probs' in out else np.zeros_like(p)
    if log1p:
        p = np.expm1(np.maximum(p, 0))
    return np.maximum(p, 0), z


# ---------------------------------------------------------------- loading / prediction
def is_engine_checkpoint(path: str) -> bool:
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
    except Exception:
        return False
    return isinstance(ckpt, dict) and ckpt.get('format') == CHECKPOINT_FORMAT


class EngineModel:
    """A loaded ensemble checkpoint, ready to predict."""

    def __init__(self, path: str):
        _, DengueDataPreprocessor, GraphConstructor, STGNNDenguePredictor, _ = _imports()
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if not (isinstance(ckpt, dict) and ckpt.get('format') == CHECKPOINT_FORMAT):
            raise ValueError(f'{os.path.basename(path)} is not a {CHECKPOINT_FORMAT} checkpoint '
                             '(models trained before this format store weights only and cannot be used)')
        self.metadata = ckpt['metadata']
        config = _root_config_class()()
        for k, v in ckpt['config'].items():
            setattr(config, k, v)
        self.config = config
        self.pre = DengueDataPreprocessor(config)
        self.pre.scaler = ckpt['scaler']
        self.regions = self.metadata['regions']
        self.window = self.metadata['window']
        self.log1p = self.metadata['target_transform'] == 'log1p'
        kw = ckpt['model_kwargs']
        self.models = []
        for sd in ckpt['state_dicts']:
            m = STGNNDenguePredictor(config=config, input_dim=kw['input_dim'], hidden_dim=kw['hidden_dim'],
                                     output_dim=1, num_layers=kw['num_layers'])
            m.load_state_dict(sd)
            self.models.append(m.eval())
        self.adj = torch.FloatTensor(GraphConstructor(config).build_spatial_adjacency(
            np.asarray(self.metadata['location_coords']), k_neighbors=3))

    def predict_next(self, history: pd.DataFrame) -> Dict[str, Dict]:
        """history: monthly frame for all regions, ending the month before the target.

        Returns {region: {'predicted': mean, 'min': min over seeds, 'max': max over seeds,
                          'zero_probability': mean}}
        """
        df = prepare_frame(history, self.metadata['ndvi_used'])
        if sorted(df['Region'].unique()) != self.regions:
            raise ValueError(f'History regions {sorted(df.Region.unique())} do not match model regions {self.regions}')
        n = len(self.regions)
        if len(df) // n < self.window + 4:
            raise ValueError(f'Need at least {self.window + 4} months of history per region')
        feats = _to_tnf(_features(self.pre, df, self.metadata['feature_cols']), n)
        X = feats[-self.window:][None]
        preds, zeros = [], []
        for m in self.models:
            p, z = _run(m, X, self.adj, self.log1p)
            preds.append(p[0])
            zeros.append(z[0])
        preds, zeros = np.stack(preds), np.stack(zeros)
        return {r: {'predicted': float(preds[:, j].mean()), 'min': float(preds[:, j].min()),
                    'max': float(preds[:, j].max()), 'zero_probability': float(zeros[:, j].mean())}
                for j, r in enumerate(self.regions)}

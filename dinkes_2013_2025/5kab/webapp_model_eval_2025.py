"""
Hold-out test of the webapp STGNN for the report.

Same model code (webapp_restructured/app/services/stgnn_engine.py), same data
(webapp database: DINKES cases, NASA POWER climate, GEE NDVI) and same settings
(5-seed ensemble, NDVI, window 4) as the model running in the webapp, but trained
only on data the 2025 test year cannot leak into:

    training targets   2021-05 .. 2024-06
    validation         2024-07 .. 2024-12   (early stopping only)
    test               2025-01 .. 2025-12   (never seen in training)

For every forecast origin (last month with actual cases) from Dec 2024 to Nov 2025
the model predicts 1, 2 and 3 months ahead, recursively (its own prediction is the
case input for the next step), with the observed climate/NDVI of those months, as
the webapp does. Months imputed because DINKES has not reported them yet are not
scored (Gunung Kidul 2025-12, Sleman 2025-11/12).

Baselines (same horizons): persistence (last actual value), mean of the last 4
months, same month last year, and the seasonal mean (2021..year-1 same month, the
mu of the alert threshold).

Alert check: actual alert = actual > mu + 1.25 sd (same month, 2021..year-1), as in
the webapp; predicted alert = prediction > the same threshold.

    conda run -n explain-dengue python webapp_model_eval_2025.py
Outputs in webapp_eval_2025/: results.json, eval_2025.xlsx, figures.
"""
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
WEBAPP = os.path.join(REPO, 'webapp_restructured')
DB = os.path.join(WEBAPP, 'database', 'dengue_app.db')
OUT = os.path.join(HERE, 'webapp_eval_2025')
sys.path.insert(0, WEBAPP)

from app.services import stgnn_engine as eng  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
HORIZONS = [1, 2, 3]
TRAIN_END = (2024, 12)          # last month given to training (last 6 = validation)
TEST_YEAR = 2025
SHORT = {'KAB BANTUL': 'Bantul', 'KAB GUNUNG KIDUL': 'Gunung Kidul', 'KAB KULON PROGO': 'Kulon Progo',
         'KAB SLEMAN': 'Sleman', 'KOTA YOGYAKARTA': 'Kota Yogyakarta'}


def load_frame():
    con = sqlite3.connect(DB)
    q = """
    select r.name Region, d.year Year, d.month Month, d.cases Cases, d.data_source source,
           r.latitude Latitude, r.longitude Longitude, n.ndvi_value NDVI,
           c.cloud_cover Cloud_Cover, c.humidity Humidity, c.precipitation_total Precipitation_Total,
           c.temperature_min Temperature_Min, c.temperature_max Temperature_Max,
           c.temperature_avg Temperature_Avg, c.pressure Pressure, c.wind_speed Wind_Speed,
           c.wind_direction Wind_Direction
    from dengue_cases d join regencies r on r.id = d.regency_id
    join climate_data c on c.regency_id = d.regency_id and c.year = d.year and c.month = d.month
    join ndvi_data n on n.regency_id = d.regency_id and n.year = d.year and n.month = d.month
    where d.year between 2021 and 2025"""
    df = pd.read_sql(q, con).sort_values(['Region', 'Year', 'Month']).reset_index(drop=True)
    assert len(df) == 300, len(df)
    return df


def ym(y, m, k=0):
    i = y * 12 + m - 1 + k
    return i // 12, i % 12 + 1


def upto(df, y, m):
    return df[(df.Year * 12 + df.Month) <= (y * 12 + m)]


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return {'MAE': float(np.abs(y - p).mean()), 'RMSE': float(np.sqrt(((y - p) ** 2).mean())),
            'R2': float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float('nan')}


def thresholds(df):
    """mu and mu + 1.25 sd per (region, year, month) from 2021..year-1, as in the webapp."""
    out = {}
    for (r, mth), g in df.groupby(['Region', 'Month']):
        for y in range(2022, 2026):
            v = g[(g.Year >= 2021) & (g.Year <= y - 1)].Cases.values
            if len(v) >= 2:
                mu, sd = v.mean(), v.std(ddof=1)
                out[(r, y, mth)] = (mu, mu + 1.25 * sd)
            elif len(v) == 1:
                out[(r, y, mth)] = (float(v[0]), float(v[0]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_frame()
    imputed = set(map(tuple, df[df.source == 'dinkes_imputed'][['Region', 'Year', 'Month']].values))
    frame = df.drop(columns='source')
    regions = sorted(frame.Region.unique())

    # ---- train on data up to Dec 2024 (validation = last 6 months) ----
    ckpt_path = os.path.join(OUT, 'model_train_to_2024.pth')
    if os.path.exists(ckpt_path):
        print('using saved', ckpt_path)
    else:
        import torch
        ckpt = eng.train_ensemble(upto(frame, *TRAIN_END), SEEDS, use_ndvi=True, val_months=6)
        torch.save(ckpt, ckpt_path)
    model = eng.EngineModel(ckpt_path)
    print('validation (2024-07..12):', model.metadata['val_metrics'], 'best epochs', model.metadata['best_epochs'])

    actual = frame.set_index(['Region', 'Year', 'Month']).Cases
    thr = thresholds(frame)

    # ---- forecasts from each origin, recursive up to 3 months ----
    rows = []
    for k in range(0, 12):
        oy, om = ym(TEST_YEAR, 1, k - 1)                 # origin = last actual month
        hist = upto(frame, oy, om).copy()
        for h in HORIZONS:
            ty, tm = ym(oy, om, h)
            if ty != TEST_YEAR:
                break
            out = model.predict_next(hist)
            nxt = frame[(frame.Year == ty) & (frame.Month == tm)].copy()
            for r in regions:
                nxt.loc[nxt.Region == r, 'Cases'] = out[r]['predicted']
                hr = upto(frame, oy, om)
                hr = hr[hr.Region == r]
                last = hr.Cases.values
                same_last_year = actual.get((r, ty - 1, tm), np.nan)
                mu, th = thr[(r, ty, tm)]
                rows.append({
                    'Region': r, 'origin': f'{oy}-{om:02d}', 'target': f'{ty}-{tm:02d}', 'Year': ty, 'Month': tm,
                    'horizon': h, 'actual': float(actual[(r, ty, tm)]),
                    'scored': (r, ty, tm) not in imputed,
                    'STGNN': out[r]['predicted'], 'STGNN_min': out[r]['min'], 'STGNN_max': out[r]['max'],
                    'Persistence': float(last[-1]), 'Mean last 4 months': float(last[-4:].mean()),
                    'Same month last year': float(same_last_year), 'Seasonal mean (mu)': float(mu),
                    'threshold': float(th),
                })
            hist = pd.concat([hist, nxt], ignore_index=True)
        print('origin', f'{oy}-{om:02d}', 'done')
    fc = pd.DataFrame(rows)
    methods = ['STGNN', 'Persistence', 'Mean last 4 months', 'Same month last year', 'Seasonal mean (mu)']

    # ---- scores ----
    sc = fc[fc.scored]
    # same target months for every horizon (Mar-Dec), so horizons can be compared
    common_from = max(HORIZONS)
    overall, per_region, alerts = [], [], []
    for h in HORIZONS:
        s = sc[sc.horizon == h]
        sccommon = s[s.Month >= common_from]
        for m in methods:
            overall.append({'horizon': h, 'method': m, 'targets': 'all available', 'n': len(s),
                            **metrics(s.actual, s[m])})
            overall.append({'horizon': h, 'method': m, 'targets': f'2025-{common_from:02d}..12 (same for all horizons)',
                            'n': len(sccommon), **metrics(sccommon.actual, sccommon[m])})
            for r in regions:
                sr = s[s.Region == r]
                per_region.append({'horizon': h, 'method': m, 'Region': SHORT[r], 'n': len(sr),
                                   **metrics(sr.actual, sr[m])})
            a, p = s.actual > s.threshold, s[m] > s.threshold
            tp, fn = int((a & p).sum()), int((a & ~p).sum())
            fp, tn = int((~a & p).sum()), int((~a & ~p).sum())
            alerts.append({'horizon': h, 'method': m, 'actual alerts': int(a.sum()), 'hit': tp, 'missed': fn,
                           'false alarm': fp, 'correct no-alert': tn,
                           'sensitivity': tp / (tp + fn) if tp + fn else float('nan'),
                           'accuracy': (tp + tn) / len(s)})
    overall, per_region, alerts = pd.DataFrame(overall), pd.DataFrame(per_region), pd.DataFrame(alerts)
    pd.set_option('display.width', 200)
    print(overall.round(2).to_string(index=False))
    print(alerts.round(2).to_string(index=False))

    # ---- excel ----
    with pd.ExcelWriter(os.path.join(OUT, 'eval_2025.xlsx')) as xw:
        pd.DataFrame({'item': ['Model code', 'Data', 'Training targets', 'Validation (early stopping)',
                               'Test (hold-out)', 'Ensemble', 'Forecast', 'Not scored', 'Alert threshold',
                               'Validation MAE (2024-07..12)'],
                      'value': ['webapp_restructured/app/services/stgnn_engine.py (same as the webapp)',
                                'webapp DB: DINKES cases, NASA POWER climate, GEE MOD13A3 NDVI, 5 regencies',
                                '2021-05 to 2024-06', '2024-07 to 2024-12', '2025-01 to 2025-12',
                                f'{len(SEEDS)} seeds, mean', 'origins 2024-12..2025-11, 1-3 months ahead, recursive, '
                                'observed climate/NDVI', 'imputed months: ' + ', '.join(
                                    f'{SHORT[r]} {y}-{m:02d}' for r, y, m in sorted(imputed)),
                                'mu + 1.25 sd of the same month, 2021..year-1',
                                round(model.metadata['val_metrics']['mae'], 2)]}).to_excel(xw, 'setup', index=False)
        overall.round(3).to_excel(xw, 'overall', index=False)
        per_region.pivot_table(index=['horizon', 'Region'], columns='method', values='MAE').round(1)[methods] \
            .to_excel(xw, 'MAE_per_regency')
        alerts.round(3).to_excel(xw, 'alerts', index=False)
        fc.round(1).to_excel(xw, 'forecasts', index=False)

    json.dump({'overall': overall.to_dict('records'), 'per_region': per_region.to_dict('records'),
               'alerts': alerts.to_dict('records'), 'validation': model.metadata['val_metrics'],
               'best_epochs': model.metadata['best_epochs']},
              open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    fc.to_csv(os.path.join(OUT, 'forecasts.csv'), index=False)
    figures(fc, overall, regions)


def figures(fc, overall, regions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    INK, PRED, THR, GRID = '#1e293b', '#6366f1', '#f59e0b', '#e2e8f0'

    # 1) actual vs 1-month-ahead prediction, 2025, small multiples (own y-scale each)
    h1 = fc[fc.horizon == 1]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, r in zip(axes.flat, regions):
        g = h1[h1.Region == r].sort_values('Month')
        x = g.Month.values
        ax.fill_between(x, g.STGNN_min, g.STGNN_max, color=PRED, alpha=0.12, lw=0)
        ax.plot(x, g.threshold, color=THR, lw=1.6, label='Ambang batas (μ + 1.25σ)')
        ax.plot(x, g.actual, color=INK, lw=2, marker='s', ms=4, label='Kasus aktual')
        ax.plot(x, g.STGNN, color=PRED, lw=2, ls='--', marker='o', ms=4, mfc='white', label='Prediksi STGNN (1 bulan)')
        imp = g[~g.scored]
        ax.scatter(imp.Month, imp.actual, s=60, facecolor='white', edgecolor=INK, zorder=5, label='Imputasi (tidak dinilai)')
        ax.set_title(SHORT[r], loc='left', fontweight='bold')
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(list('JFMAMJJASOND'))
        ax.grid(axis='y', color=GRID)
        ax.set_ylim(bottom=0)
    ax = axes.flat[-1]
    ax.axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    h2, l2 = axes.flat[1].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in labels:
            handles.append(hh); labels.append(ll)
    ax.legend(handles, labels, loc='center', frameon=False)
    fig.suptitle('Uji hold-out 2025: kasus aktual vs prediksi 1 bulan ke depan (latih s/d Jun 2024, validasi Jul–Des 2024)',
                 x=0.01, ha='left', fontweight='bold')
    fig.text(0.01, 0.005, 'Area ungu = rentang 5 seed. Sumbu-y berbeda per kabupaten.', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(os.path.join(OUT, 'fig_actual_vs_pred_2025.png'), dpi=180)
    plt.close(fig)

    # 2) MAE by horizon: STGNN vs baselines
    methods = ['STGNN', 'Persistence', 'Mean last 4 months', 'Same month last year', 'Seasonal mean (mu)']
    labels_id = {'STGNN': 'STGNN', 'Persistence': 'Bulan terakhir', 'Mean last 4 months': 'Rata-rata 4 bln terakhir',
                 'Same month last year': 'Bulan sama tahun lalu', 'Seasonal mean (mu)': 'Rata-rata musiman (μ)'}
    colors = {'STGNN': PRED, 'Persistence': '#334155', 'Mean last 4 months': '#64748b',
              'Same month last year': '#94a3b8', 'Seasonal mean (mu)': '#cbd5e1'}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.16
    for i, m in enumerate(methods):
        v = [overall[(overall.horizon == h) & (overall.method == m) & overall.targets.str.contains('same')].MAE.iloc[0]
             for h in HORIZONS]
        xs = np.arange(len(HORIZONS)) + (i - 2) * w
        bars = ax.bar(xs, v, w * 0.92, color=colors[m], label=labels_id[m])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 1, f'{val:.0f}', ha='center', fontsize=8, color='#334155')
    ax.set_xticks(range(len(HORIZONS)))
    ax.set_xticklabels([f'{h} bulan ke depan' for h in HORIZONS])
    ax.set_ylabel('MAE (kasus per kabupaten-bulan)')
    ax.grid(axis='y', color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc='upper left', bbox_to_anchor=(0, -0.12))
    ax.set_title('Uji hold-out 2025 (target Mar–Des 2025): galat rata-rata per horizon\n(lebih rendah = lebih baik)',
                 loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_mae_by_horizon.png'), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()

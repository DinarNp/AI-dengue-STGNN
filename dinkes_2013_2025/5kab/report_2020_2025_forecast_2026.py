"""
Turn results_2020_2025_forecast_2026.json into:
  results_2020_2025_forecast_2026.xlsx  (metrics, 2025 test predictions, 2026 forecasts)
  forecast_2026_ndvi_vs_no_ndvi.png     (actual 2024-2025, 2025 test predictions, 2026 forecast)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
START = int(sys.argv[1]) if len(sys.argv) > 1 else 2020
R = json.load(open(os.path.join(HERE, f"results_{START}_2025_forecast_2026.json")))
REG = R["regions"]
VARS = {"no_ndvi": "Without NDVI", "ndvi": "With NDVI"}
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"no_ndvi": "#257de0", "ndvi": "#f47230"}

# ---------------------------------------------------------------- excel
rows = []
for v, name in VARS.items():
    e = R["variants"][v]["eval"]
    rows.append({"Model": f"STGNN {name} (5-seed ensemble)", **{k.upper(): e["ensemble"][k] for k in ("mae", "rmse", "r2")},
                 **{f"MAE {r}": e["ensemble"]["per_region_mae"][r] for r in REG}})
    rows.append({"Model": f"STGNN {name} (mean of 5 seeds)", **{k.upper(): e["seed_mean"][k] for k in ("mae", "rmse", "r2")},
                 **{f"{k.upper()} sd": e["seed_std"][k] for k in ("mae", "rmse", "r2")}})
for k, b in R["variants"]["ndvi"]["eval"]["baselines"].items():
    rows.append({"Model": f"Baseline: {k}", **{kk.upper(): b[kk] for kk in ("mae", "rmse", "r2")},
                 **{f"MAE {r}": b["per_region_mae"][r] for r in REG}})
metrics = pd.DataFrame(rows).round(3)

e = R["variants"]["ndvi"]["eval"]
tdates = e["test_dates"]
y = np.array(e["y_test"])
mask = np.array(e["scored_mask"])
test = []
for i, d in enumerate(tdates):
    for j, r in enumerate(REG):
        test.append({"Month": d, "Region": r, "Actual": y[i, j], "Scored": bool(mask[i, j]),
                     **{f"Pred {VARS[v]}": round(R["variants"][v]["eval"]["ensemble_pred"][i][j], 1) for v in VARS}})
test = pd.DataFrame(test)

months = pd.date_range("2026-01-01", periods=12, freq="MS")
fc = []
for v in VARS:
    f = R["variants"][v]["forecast_2026"]
    for i, d in enumerate(months):
        for j, r in enumerate(REG):
            fc.append({"Variant": VARS[v], "Month": f"{d:%Y-%m}", "Region": r,
                       "Forecast": round(f["ensemble"][i][j], 1),
                       "Seed min": round(f["seed_min"][i][j], 1), "Seed max": round(f["seed_max"][i][j], 1)})
fc = pd.DataFrame(fc)
wide = fc.pivot_table(index=["Variant", "Region"], columns="Month", values="Forecast").round(0)
wide["Total 2026"] = wide.sum(1)

xlsx = os.path.join(HERE, f"results_{START}_2025_forecast_2026.xlsx")
with pd.ExcelWriter(xlsx) as xw:
    metrics.to_excel(xw, "test_2025_metrics", index=False)
    test.to_excel(xw, "test_2025_predictions", index=False)
    wide.to_excel(xw, "forecast_2026_wide")
    fc.to_excel(xw, "forecast_2026_long", index=False)
print("Saved", xlsx)

# ---------------------------------------------------------------- chart
hd = pd.to_datetime(R["history_dates"])
keep = hd >= "2024-01-01"
filled = {(r, m) for r, m in R["filled_2025"]}
tdt = pd.to_datetime(tdates)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(5, 1, figsize=(10, 13), sharex=True)
for j, (ax, r) in enumerate(zip(axes, REG)):
    hist = np.array(R["history"][r], float)
    obs = hist.copy()
    for k, d in enumerate(hd):
        if (r, d.month) in filled and d.year == 2025:
            obs[k] = np.nan
    ax.plot(hd[keep], obs[keep], color=INK, lw=2, label="Actual (DINKES)")
    for v in VARS:
        ax.plot(tdt, np.array(R["variants"][v]["eval"]["ensemble_pred"])[:, j], color=COL[v], lw=2,
                label=f"{VARS[v]}: 2025 test prediction")
        f = R["variants"][v]["forecast_2026"]
        ax.plot(months, np.array(f["ensemble"])[:, j], color=COL[v], lw=2, ls=(0, (4, 2)),
                label=f"{VARS[v]}: 2026 forecast")
    ax.axvline(pd.Timestamp("2025-12-16"), color=BASE, lw=1)
    ax.set_title(r.title(), loc="left", color=INK, fontsize=10, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(bottom=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("Cases / month")
axes[0].text(pd.Timestamp("2025-06-15"), axes[0].get_ylim()[1] * 0.95, "Test 2025", ha="center", va="top", color=INK2)
axes[0].text(pd.Timestamp("2026-06-15"), axes[0].get_ylim()[1] * 0.95, "Forecast 2026", ha="center", va="top", color=INK2)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965), labelcolor=INK)
fig.suptitle(f"STGNN with and without NDVI, trained on {START}–2025: 2025 test and 2026 forecast (5-seed ensemble)",
             x=0.06, ha="left", y=0.99, color=INK, fontsize=12, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
png = os.path.join(HERE, "forecast_2026_ndvi_vs_no_ndvi.png" if START == 2020 else f"forecast_2026_ndvi_vs_no_ndvi_{START}.png")
fig.savefig(png, dpi=150, facecolor="white")
print("Saved", png)

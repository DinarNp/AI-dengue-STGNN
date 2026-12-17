"""
Compare monthly dengue case counts from DINKES and SKDR, 2021-2025.

Input : data_monthly_3kab_2021_2025_DINKES_SKDR.csv (columns SKDR_Cases, Dinkes_Cases)
Output: dinkes_vs_skdr_monthly.png  (monthly series and yearly totals per region)
        dinkes_vs_skdr_stats.csv    (per-region statistics)
        printed tables used in COMPARISON_DINKES_vs_SKDR.md

DINKES has no counts for Gunung Kidul Dec 2025 or Sleman Nov-Dec 2025 (blank in
data_monthly_3kab_2013_2025_DINKES.xlsx). The CSV stores them as 0, so they are
treated as missing here and left out of every comparison.

Usage: python3 dinkes_2013_2025/compare_dinkes_skdr.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "data_monthly_3kab_2021_2025_DINKES_SKDR.csv")
MISSING_DINKES = [("KAB GUNUNG KIDUL", 2025, 12), ("KAB SLEMAN", 2025, 11), ("KAB SLEMAN", 2025, 12)]
NAMES = {"KAB GUNUNG KIDUL": "Gunung Kidul", "KAB SLEMAN": "Sleman", "KOTA YOGYAKARTA": "Kota Yogyakarta"}
COL = {"DINKES": "#0A8FA3", "SKDR": "#C2543B"}   # validated pair (dataviz validator, light mode)
INK, MUTED, GRID = "#1E2A30", "#5B6870", "#E3E8EA"


def load():
    d = pd.read_csv(CSV)
    d["Dinkes_Cases"] = d["Dinkes_Cases"].astype(float)
    for region, y, m in MISSING_DINKES:
        d.loc[(d.Region == region) & (d.Year == y) & (d.Month == m), "Dinkes_Cases"] = np.nan
    d["date"] = pd.to_datetime(dict(year=d.Year, month=d.Month, day=1))
    return d


def stats(d):
    rows = []
    for region, g in d.dropna(subset=["Dinkes_Cases"]).groupby("Region"):
        s, k = g.SKDR_Cases.to_numpy(float), g.Dinkes_Cases.to_numpy(float)
        diff = s - k
        lag = {L: pd.Series(s).shift(L).corr(pd.Series(k)) for L in (-1, 0, 1)}
        rows.append({
            "Region": NAMES[region], "months": len(g),
            "DINKES_mean": k.mean(), "SKDR_mean": s.mean(),
            "SKDR_minus_DINKES_mean": diff.mean(), "mean_abs_diff": np.abs(diff).mean(),
            "SKDR_over_DINKES_total": s.sum() / k.sum(),
            "months_equal": int((diff == 0).sum()), "months_SKDR_higher": int((diff > 0).sum()),
            "months_DINKES_higher": int((diff < 0).sum()),
            "pearson_r": pearsonr(s, k)[0], "spearman_rho": spearmanr(s, k)[0],
            "corr_SKDR_lead1": lag[-1], "corr_SKDR_lag1": lag[1],
            "wilcoxon_p": wilcoxon(s, k).pvalue,
        })
    return pd.DataFrame(rows)


def yearly(d):
    c = d.dropna(subset=["Dinkes_Cases"])
    y = c.groupby(["Region", "Year"]).agg(months=("Month", "size"), DINKES=("Dinkes_Cases", "sum"),
                                          SKDR=("SKDR_Cases", "sum")).reset_index()
    y["SKDR/DINKES"] = (y.SKDR / y.DINKES).round(2)
    y["Region"] = y.Region.map(NAMES)
    return y


def peaks(d):
    out = []
    for (region, year), g in d.dropna(subset=["Dinkes_Cases"]).groupby(["Region", "Year"]):
        i, j = g.Dinkes_Cases.to_numpy().argmax(), g.SKDR_Cases.to_numpy().argmax()
        out.append({"Region": NAMES[region], "Year": year,
                    "DINKES_peak": f"{g.Month.iloc[i]:02d} ({int(g.Dinkes_Cases.iloc[i])})",
                    "SKDR_peak": f"{g.Month.iloc[j]:02d} ({int(g.SKDR_Cases.iloc[j])})"})
    return pd.DataFrame(out)


def figure(d, y, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), gridspec_kw={"width_ratios": [2.6, 1]})
    for r, region in enumerate(NAMES):
        g = d[d.Region == region]
        ax = axes[r, 0]
        for src, col in (("DINKES", "Dinkes_Cases"), ("SKDR", "SKDR_Cases")):
            ax.plot(g.date, g[col], color=COL[src], lw=2, marker="o", ms=3.5, label=src)
            last = g.dropna(subset=[col]).iloc[-1]
            ax.annotate(src, (last.date, last[col]), xytext=(6, 0), textcoords="offset points",
                        color=INK, fontsize=9, va="center")
        miss = g[g.Dinkes_Cases.isna()]
        for _, m in miss.iterrows():
            ax.axvspan(m.date - pd.Timedelta(days=14), m.date + pd.Timedelta(days=14), color=GRID, lw=0)
        ax.set_title(f"{NAMES[region]}: monthly cases", loc="left", color=INK, fontsize=12, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(bottom=0)
        if r == 0:
            ax.legend(frameon=False, loc="upper left")
        # yearly totals
        ax = axes[r, 1]
        yy = y[y.Region == NAMES[region]]
        x = np.arange(len(yy)); w = 0.38
        ax.bar(x - w / 2 - 0.01, yy.DINKES, w, color=COL["DINKES"], label="DINKES")
        ax.bar(x + w / 2 + 0.01, yy.SKDR, w, color=COL["SKDR"], label="SKDR")
        for xi, ratio in zip(x, yy["SKDR/DINKES"]):
            ax.text(xi, max(yy.DINKES.max(), yy.SKDR.max()) * 1.04, f"×{ratio:.2f}", ha="center",
                    fontsize=8.5, color=INK)
        labels = [f"{yr}" + ("*" if m < 12 else "") for yr, m in zip(yy.Year, yy.months)]
        ax.set_xticks(x, labels)
        ax.set_ylim(0, max(yy.DINKES.max(), yy.SKDR.max()) * 1.15)
        ax.set_title("Yearly total (SKDR/DINKES)", loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.text(0.01, 0.005, "Shaded months: DINKES count missing (Gunung Kidul Dec 2025, Sleman Nov–Dec 2025). "
             "* year total over the months both sources have.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    d = load()
    s, y, p = stats(d), yearly(d), peaks(d)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False), "\n")
    print(y.to_string(index=False), "\n")
    print(p.to_string(index=False), "\n")
    c = d.dropna(subset=["Dinkes_Cases"])
    print("All regions: months", len(c), "equal", int((c.SKDR_Cases == c.Dinkes_Cases).sum()),
          "SKDR total", int(c.SKDR_Cases.sum()), "DINKES total", int(c.Dinkes_Cases.sum()))
    s.round(4).to_csv(os.path.join(HERE, "dinkes_vs_skdr_stats.csv"), index=False)
    figure(d, y, os.path.join(HERE, "dinkes_vs_skdr_monthly.png"))
    print("Saved dinkes_vs_skdr_stats.csv and dinkes_vs_skdr_monthly.png")


if __name__ == "__main__":
    main()

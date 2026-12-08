"""Fig. 4e: time cost of the simulated field surveys for vehicle optimization only and
vehicle-UAV optimization with one or two UAVs, under the four precision designs.

Each bar stacks the vehicle travel time, the UAV flight time and a fixed stopping time of 2 min
per vehicle stop.  Bars are means over the 100 replicates of a design, whiskers span the minimum
and the maximum, and numbers give the mean total time.

Reads   results/response_design/<method>/conf95_dXX/rep_NNNN/summary.json
        (05_route_vehicle_only.py, 06_route_vehicle_1uav.py, 07_route_vehicle_2uav.py)
Writes  results/figures/Fig4_time_cost.png
        results/response_design/time_cost_summary.csv

Usage   python Story_County/figures/fig4_time_cost.py
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

import plot_style as G
from plot_style import C

DESIGNS = C.DESIGNS[::-1]                                          # 5 % ... 2 %
STOP_MIN = float(C.CFG["routing"]["stop_minutes"])                 # fixed stopping time per vehicle stop
METHODS = [  # folder, label, hatch
    ("vehicle_only", "Vehicle optimization only", "////"),
    ("vehicle_1uav", "Vehicle\u2013UAV optimization (1 UAV)", ""),
    ("vehicle_2uav", "Vehicle\u2013UAV optimization (2 UAVs)", "xxx"),
]
VEHICLE_C, UAV_C, STOP_C = "#D35400", "#27AE60", "#9E9E9E"
FS = {"tick": 10.0, "label": 11.0, "annot": 9.0, "legend": 9.0}
BAR_W = 0.27
FIG_W, FIG_H = 7.5, 2.45                                           # inches


def load():
    """One row per plan: vehicle travel, UAV flight and stopping time (h)."""
    rows = []
    for method, label, _ in METHODS:
        for design in DESIGNS:
            for f in sorted((C.ROUTE_DIR / method / design).glob("rep_*/summary.json")):
                m = json.loads(f.read_text(encoding="utf-8"))
                vehicle, uav = float(m["vehicle_time_h"]), float(m["uav_time_h"])
                stop = int(m["n_vehicle_stops"]) * STOP_MIN / 60.0
                rows.append({"method": method, "label": label, "design": design, "replicate": f.parent.name,
                             "n_sample_units": int(m["n_sample_units"]), "n_stops": int(m["n_vehicle_stops"]),
                             "n_uav_sorties": int(m["n_uav_sorties"]), "vehicle_h": vehicle, "uav_h": uav,
                             "stop_h": stop, "total_h": vehicle + uav + stop})
    return pd.DataFrame(rows)


def bars(ax, df, label_range):
    x = np.arange(len(DESIGNS), dtype=float)
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * BAR_W
    for off, (key, _, hatch) in zip(offsets, METHODS):
        for xi, d in zip(x + off, DESIGNS):
            s = df[(df.method == key) & (df.design == d)]
            if s.empty:
                continue
            vehicle, uav, stop, total = s.vehicle_h.mean(), s.uav_h.mean(), s.stop_h.mean(), s.total_h.mean()
            v = s.total_h.to_numpy(dtype=float)
            lo, hi = v.mean() - v.min(), v.max() - v.mean()          # whisker: minimum to maximum
            kw = dict(width=BAR_W, edgecolor="white", linewidth=0.4, hatch=hatch, zorder=2)
            ax.bar(xi, vehicle, color=VEHICLE_C, **kw)
            ax.bar(xi, uav, bottom=vehicle, color=UAV_C, **kw)
            ax.bar(xi, stop, bottom=vehicle + uav, color=STOP_C, **kw)
            ax.errorbar(xi, total, yerr=[[lo], [hi]], fmt="none", ecolor="0.25",
                        elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)
            if label_range[0] <= total < label_range[1]:
                ax.annotate(f"{int(round(total))}", (xi, total + hi), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=FS["annot"], color="0.15", annotation_clip=False)
    n_of = df.groupby("design")["n_sample_units"].first()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{float(d.rsplit('d', 1)[1]):g}% ({n_of.get(d, 0):,})" for d in DESIGNS])
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)


def plot(df, out_png):
    G.setup_rc(FS["tick"], FS["label"], **{"hatch.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    bars(ax, df, label_range=(-np.inf, np.inf))
    top = df.groupby(["method", "design"])["total_h"].max().max()
    ax.set_ylim(0, np.ceil(top * 1.06 / 10) * 10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Half-width (sample size)", labelpad=2)
    ax.set_ylabel("Time cost (h)")
    handles = [Patch(facecolor=VEHICLE_C, edgecolor="none", label="Vehicle travel"),
               Patch(facecolor=UAV_C, edgecolor="none", label="UAV flight"),
               Patch(facecolor=STOP_C, edgecolor="none", label=f"Vehicle stopping ({STOP_MIN:g} min per stop)")]
    handles += [Patch(facecolor="white", edgecolor="0.3", hatch=h, linewidth=0.6, label=lab)
                for _, lab, h in METHODS]
    ax.legend(handles=handles, ncol=2, loc="upper left", frameon=False,        # time components, methods
              fontsize=FS["legend"], handlelength=1.3, handletextpad=0.4, columnspacing=0.8,
              borderaxespad=0.2, labelspacing=0.3)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load()
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot(df, C.FIGURE_DIR / "Fig4_time_cost.png")
    table = (df.groupby(["design", "label"], sort=False)
               .agg(n_replicates=("total_h", "size"), n_sample_units=("n_sample_units", "first"),
                    n_stops=("n_stops", "mean"), n_uav_sorties=("n_uav_sorties", "mean"),
                    vehicle_h=("vehicle_h", "mean"), uav_h=("uav_h", "mean"), stop_h=("stop_h", "mean"),
                    total_h=("total_h", "mean"), total_min_h=("total_h", "min"), total_max_h=("total_h", "max"))
               .reset_index())
    table.round(3).to_csv(C.ROUTE_DIR / "time_cost_summary.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

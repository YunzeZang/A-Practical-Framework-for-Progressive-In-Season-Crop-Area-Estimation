"""Style and helpers shared by the box-plot figures of the simulation (Figs. 5 and D1)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import common as C  # noqa: E402

FS = {"tick": 10, "label": 10, "annot": 9, "small": 8}
BLUE, ORANGE = "#1F618D", "#D35400"                    # within-stratum, combined ratio
GREY = "0.45"                                          # stratified estimator on the initial map
RED = "#E00000"                                        # empirical SD
PURPLE = "#7D3C98"                                     # RMS of the estimated SEs
ACC_COL = {"F1": "#D35400", "UA": "#1F618D", "PA": "#27AE60"}
ACC_ORDER = ("F1", "UA", "PA")
BAR_10, BAR_W = "0.72", 0.34                           # bars of the flipped substrata
OFF, BW = 0.19, 0.30                                   # box offset from the date and box width
FLIP_FLOOR, FLIP_CAP, FLIP_TOP = 0.1, 100.0, 10 ** 3.1
FAIL_TOP = 140.0
DASH = dict(color="0.6", lw=0.8, ls=(0, (4, 2)), zorder=0)
TRUTH = dict(color="0.1", lw=0.9, ls=(0, (4, 2)), zorder=10)
MOD = dict(color="0.45", lw=0.8, ls=(0, (6, 2, 1.5, 2)), zorder=1)   # |ME_std| = ME_LIM, dash-dotted
ME_LIM, ME_AX = 0.1, 0.2                               # negligible |ME_std|; least half-range of its axis
Z95 = 1.959963984540054
ACC_LO = 0.5
LABEL_GAP = 0.12                                       # gap (cm) between y-axis titles and tick labels
LAST_DATE = "20250809"                                 # last date of the estimator rows
SERIF = ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"]

# estimator index in the replicate arrays (0 = within-stratum, or stratified at t = 0;
# 1 = combined ratio), x offset from the date, colour, marker, label
SERIES = [(0, -OFF, BLUE, "o", "Within-stratum"),
          (1, OFF, ORANGE, "D", "Combined ratio")]


def setup_rc(size=FS["tick"], label_size=FS["label"], **extra):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "stix",
        "font.size": size, "axes.labelsize": label_size, "axes.labelweight": "bold",
        "xtick.labelsize": size, "ytick.labelsize": size,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 300, "savefig.dpi": 300, **extra,
    })


def date_label(d):
    return f"{d[4:6]}-{d[6:]}"


def series_values(values, area, d, t, e):
    """values[d, t, e] over the replicates in which estimator e gives an estimate, and their mask."""
    u = np.isfinite(area[d, t, e])
    return values[d, t, e][u], u


def box(ax, x, lo, hi, wlo, whi, mid, color, mid_color, z=3, mid_lw=1.3):
    """Box from lo to hi, whiskers to wlo and whi, and a horizontal line at mid."""
    ax.add_patch(Rectangle((x - BW / 2, lo), BW, hi - lo, facecolor=color, alpha=0.40,
                           edgecolor=color, lw=0.8, zorder=z))
    ax.plot([x, x], [wlo, lo], color=color, lw=0.8, zorder=z)
    ax.plot([x, x], [hi, whi], color=color, lw=0.8, zorder=z)
    ax.plot([x - BW / 2, x + BW / 2], [mid, mid], color=mid_color, lw=mid_lw, zorder=z + 1,
            solid_capstyle="butt")


def fail_label(v):
    return "0" if round(v, 1) == 0 else (f"{v:.1f}" if v < 9.95 else f"{v:.0f}")


def line_handles(refs):
    """Legend of the line rows, filled column by column: the two estimators, the two reference
    lines refs = [(handle, label), (handle, label)] and the stratified estimator."""
    hs = [Line2D([0], [0], color=c, marker=mk, lw=1.2, ms=3.4) for _, _, c, mk, _ in SERIES]
    names = [lab for *_, lab in SERIES]
    star = Line2D([0], [0], ls="none", marker="*", ms=6.5, color=GREY)
    (r1, l1), (r2, l2) = refs
    return [hs[0], r1, hs[1], r2, star], [names[0], l1, names[1], l2, "Stratified, initial map only"]

"""Fig. 5: Monte Carlo performance of the within-stratum and combined ratio poststratified
estimators under four sample sizes (M = 10,000 replicates per design).

Columns: the Neyman designs for a 95 % confidence interval half-width of 5 % ... 2 %
(n = 237 ... 1,482).
Rows
    (a) UA, PA and F1-score of the initial and updated maps against the 2025 CDL, all pixels
    (b) sample units per replicate in the flipped substrata (0, 1) and (1, 0): bar = mean,
        error bar = 2.5th-97.5th percentiles (log axis, counts above 10^2 cut at 10^2), and
        failure rate of the within-stratum estimator (line, right axis; values printed on top)
    (c) estimated corn proportion of the county area (%): box = interquartile range, whiskers =
        2.5th-97.5th percentiles, black line = mean; dashed line = true (CDL) proportion
    (d) estimated SE of the proportion (%): box and whiskers as in (c), purple line = RMS of the
        estimated SEs, red line = empirical SD of the estimates
    (e) standardized mean error (mean error divided by the empirical SD); dash-dotted lines at
        |ME_std| = 0.1
    (f) coverage of the nominal 95 % confidence interval
Rows (b)-(f) end on 9 August.  The grey box and the star at 20 June are the stratified estimator
on the initial map.  Each estimator is summarised over the replicates in which it gives an
estimate.

Reads   results/area_estimation/mc_precision_replicates.npz   (02_mc_precision_designs.py)
        results/area_estimation/map_accuracy.csv              (01_build_population.py)
Writes  results/figures/Fig5_estimator_performance.png

Usage   python Story_County/figures/fig5_estimator_performance.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, FixedLocator, NullLocator
from matplotlib.transforms import blended_transform_factory

import plot_style as G
from plot_style import (ACC_COL, ACC_LO, ACC_ORDER, BLUE, BW, C, DASH, FAIL_TOP, FLIP_CAP, FLIP_FLOOR, FLIP_TOP,
                        FS, GREY, LABEL_GAP, LAST_DATE, ME_AX, ME_LIM, MOD, PURPLE, RED, SERIES, TRUTH, Z95,
                        box, fail_label, line_handles, series_values)

SEP_STYLE = dict(color="0.55", lw=0.8, ls=(0, (5, 3)))   # dashed separator below row (a)


def main():
    G.setup_rc()
    z = np.load(C.AREA_DIR / "mc_precision_replicates.npz")
    macc = pd.read_csv(C.AREA_DIR / "map_accuracy.csv", dtype={"date": str})
    pct = 100.0 / float(z["county_area"])                  # ha -> % of the county area
    truth = float(z["true_area"]) * pct
    area, se, flips = z["area"] * pct, z["se"] * pct, z["flips"]
    dates = [str(d) for d in z["dates"]]
    labels = [G.date_label(d) for d in dates]
    ts = np.arange(len(dates))                             # row (a): every date
    TN = dates.index(LAST_DATE) + 1
    tb = ts[:TN]                                           # rows (b)-(f)
    order = list(np.argsort(-z["margin"]))                 # columns: 5 % ... 2 %
    conf = C.CFG["confidence"]

    # ------------------------------------------------------------------ layout (cm)
    ncol = len(order)
    LEFT, RIGHT, BOT = 2.15, 1.75, 2.10
    PW, CGAP = 4.60, 0.55
    LEG, LEG_DY = 0.50, 0.04                               # legend band right above its own row
    LEG_H = {"area": 0.95, "err": 0.95, "cov": 0.0}        # two-line legends; (f) shares the legend of (e)
    rows = [("acc", 3.2), ("flips", 3.8), ("area", 5.0), ("se", 5.0), ("err", 3.6), ("cov", 4.0)]
    HEAD = 1.05                                            # column headings (n, design) above legend (b)
    SEP = 0.95                                             # x labels of (a) + dashed separator
    GSEP = 0.70                                            # wider gap between row groups
    gap_above = {"acc": 0.10, "flips": SEP + HEAD, "area": GSEP, "se": 0.45, "err": GSEP, "cov": 0.45}
    XL = [LEFT + j * (PW + CGAP) for j in range(ncol)]
    W = XL[-1] + PW + RIGHT
    H = BOT + sum(h + LEG_H.get(k, LEG) + gap_above[k] for k, h in rows)
    fx, fy = (lambda c: c / W), (lambda c: c / H)
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    y = H
    ybox = {}
    for key, h in rows:
        y -= gap_above[key] + LEG_H.get(key, LEG)
        ybox[key] = (y - h, h)                             # bottom, height
        y -= h

    def legend_above(key, handles, names, ncol_leg, x0=XL[0], x1=XL[-1] + PW):
        b, h = ybox[key]
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(fx((x0 + x1) / 2), fy(b + h + LEG_DY)),
                   ncol=ncol_leg, frameon=False, fontsize=FS["annot"], handlelength=1.8,
                   handletextpad=0.5, columnspacing=1.4, borderaxespad=0, labelspacing=0.35)

    def row_axes(key):
        b, h = ybox[key]
        return [fig.add_axes([fx(XL[j]), fy(b), fx(PW), fy(h)]) for j in range(ncol)]

    def share_y(axs):
        for j, ax in enumerate(axs):
            if j > 0:
                ax.tick_params(axis="y", labelleft=False)

    # ------------------------------------------------------------------ (a) map accuracy, all pixels
    b, h = ybox["acc"]
    xa_c, xa_w = (XL[0] + XL[-1] + PW) / 2, 3 * PW + 2 * CGAP     # centred, three columns wide
    xa0, xa1 = xa_c - xa_w / 2, xa_c + xa_w / 2
    ax_a = fig.add_axes([fx(xa0), fy(b), fx(xa_w), fy(h)])
    w = 0.26
    for off, key in zip((-w, 0.0, w), ACC_ORDER):
        v = macc[key].to_numpy()
        ax_a.bar(macc.t + off, v - ACC_LO, width=w, bottom=ACC_LO, color=ACC_COL[key], alpha=0.75, lw=0, zorder=2)
        for x, val in zip(macc.t + off, v):
            ax_a.text(x, val + 0.01, f"{val:.3f}", rotation=90, ha="center", va="bottom",
                      fontsize=FS["small"], color="0.15")
    ax_a.set_ylim(ACC_LO, 1.2)
    ax_a.set_yticks([0.5, 0.75, 1.0])
    ax_a.set_xticks(ts)
    ax_a.set_xticklabels(labels)
    ax_a.set_xlim(-0.5, ts[-1] + 0.5)
    ax_a.set_ylabel("(a) Map\naccuracy", labelpad=3)
    legend_above("acc", [Patch(facecolor=ACC_COL[k], alpha=0.75, lw=0) for k in ACC_ORDER],
                 ["F1-score", "UA", "PA"], 3, xa0, xa1)

    # ------------------------------------------------------------------ (b) flips and failure rate
    axes_b = row_axes("flips")
    b_, h_ = ybox["flips"]
    for j, d in enumerate(order):
        ax = axes_b[j]
        x = tb[1:]
        ax.set_yscale("log")
        ax.set_ylim(FLIP_FLOOR, FLIP_TOP)
        for c, (dx, fc, ec) in enumerate(((-G.BAR_W / 2, "white", "0.25"), (G.BAR_W / 2, G.BAR_10, "0.45"))):
            f = flips[d, x, c].astype(float)                  # (dates, replicates)
            mean = f.mean(axis=1)
            q = np.percentile(f, [2.5, 97.5], axis=1)
            top = np.minimum(mean, FLIP_CAP)
            ax.bar(x + dx, top - FLIP_FLOOR, width=G.BAR_W, bottom=FLIP_FLOOR, color=fc,
                   edgecolor=ec, linewidth=0.6, zorder=2)
            show = q[0] < FLIP_CAP                            # interval not entirely above the cut
            lo = np.clip(q[0], FLIP_FLOOR, FLIP_CAP)
            hi = np.clip(q[1], FLIP_FLOOR, FLIP_CAP)
            ax.errorbar((x + dx)[show], top[show], yerr=[(top - lo)[show], (hi - top)[show]],
                        fmt="none", ecolor="0.1", elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=3)
        ax.yaxis.set_major_locator(FixedLocator([FLIP_FLOOR, 1, 10, FLIP_CAP]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: {FLIP_FLOOR: "0", 1: r"$10^0$", 10: r"$10^1$", FLIP_CAP: r">$\,10^2$"}.get(v, "")))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        fr = 100 * np.isnan(z["area"][d, 1:TN, 0]).mean(axis=1)  # within-stratum gives no estimate
        ax2.plot(x, fr, color=BLUE, lw=1.2, marker="o", ms=3.0, zorder=4)
        ax2.set_ylim(-4, FAIL_TOP)
        ax2.set_yticks([0, 50, 100])
        ax2.tick_params(axis="x", length=0, labelbottom=False)
        ax2.tick_params(axis="y", labelright=(j == ncol - 1))
        txt = [fail_label(v) for v in fr]                     # failure rate printed on top;
        stagger = any(len(s_) > 2 for s_ in txt)              # two staggered lines if labels are wide
        for k, (t, s_) in enumerate(zip(x, txt)):
            yy = 0.985 - (0.115 if stagger and k % 2 else 0.0)
            ax.text(t, yy, s_, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=FS["small"], color=BLUE)
        if j == ncol - 1:
            ax2.set_ylabel("Failure\nrate (%)", labelpad=4)
        # column headings above the legend of row (b)
        y_head = b_ + h_ + LEG + 0.12
        fig.text(fx(XL[j] + PW / 2), fy(y_head + 0.42), f"n = {int(z['n'][d]):,}", ha="center",
                 va="bottom", fontsize=FS["label"], fontweight="bold")
        fig.text(fx(XL[j] + PW / 2), fy(y_head), f"{conf:.0%} conf., ±{z['margin'][d]:.0%}",
                 ha="center", va="bottom", fontsize=FS["annot"], color="0.35")
    axes_b[0].set_ylabel("(b) Flipped\nsample units", labelpad=3)
    legend_above("flips", [Patch(facecolor="white", edgecolor="0.25", lw=0.6),
                           Patch(facecolor=G.BAR_10, edgecolor="0.45", lw=0.6),
                           Line2D([0], [0], color=BLUE, marker="o", lw=1.2, ms=3)],
                 [r"Flips $0\rightarrow1$", r"Flips $1\rightarrow0$", "Failure rate of within-stratum"], 3)
    # dashed line between row (a) and the design rows
    y_sep = b_ + h_ + LEG + HEAD + 0.18
    fig.add_artist(Line2D([fx(0.3), fx(W - 0.3)], [fy(y_sep)] * 2, transform=fig.transFigure, **SEP_STYLE))

    # ------------------------------------------------------------------ (c) proportion, (d) SE,
    #                                                                    (e) ME_std, (f) coverage
    axes_c, axes_e, axes_d, axes_f = (row_axes(k) for k in ("area", "err", "se", "cov"))
    for j, d in enumerate(order):
        axc, axd, axe, axf = axes_c[j], axes_d[j], axes_e[j], axes_f[j]
        axc.axhline(truth, **TRUTH)
        for yv in (-ME_LIM, ME_LIM):
            axe.axhline(yv, **MOD)
        axe.axhline(0.0, color="0.6", lw=0.6, zorder=1)
        axf.axhline(100 * conf, **DASH)
        for t in tb:
            # t = 0: the stratified estimator on the initial strata alone, one centred box
            series = [(0, 0.0, GREY)] if t == 0 else [(e, dx, c) for e, dx, c, _, _ in SERIES]
            for e, dx, col in series:
                x = t + dx
                a, u = series_values(area, z["area"], d, t, e)
                if a.size < 2:
                    continue
                q = np.percentile(a, [2.5, 25, 75, 97.5])
                box(axc, x, q[1], q[2], q[0], q[3], a.mean(), col, "0.1")
                v = se[d, t, e][u]
                q = np.percentile(v, [2.5, 25, 75, 97.5])
                box(axd, x, q[1], q[2], q[0], q[3], np.sqrt((v ** 2).mean()), col, PURPLE, mid_lw=1.8)
                axd.plot([x - BW / 2, x + BW / 2], [a.std(ddof=1)] * 2, color=RED, lw=0.8, zorder=6,
                         solid_capstyle="butt")
        # rows (e) and (f): one line per estimator
        for i_s, (e, _, col, mk, _) in enumerate(SERIES):
            err, cov = [], []
            for t in tb:
                a, u = series_values(area, z["area"], d, t, e)
                err.append((a.mean() - truth) / a.std(ddof=1) if a.size > 1 else np.nan)
                cov.append(100 * np.mean(np.abs(a - truth) <= Z95 * se[d, t, e][u]) if a.size else np.nan)
            if i_s == 0:                                  # t = 0: stratified estimator
                axe.plot(0, err[0], ls="none", marker="*", ms=6.5, color=GREY, zorder=5)
                axf.plot(0, cov[0], ls="none", marker="*", ms=6.5, color=GREY, zorder=5)
            axe.plot(tb[1:], err[1:], color=col, lw=1.2, marker=mk, ms=3.4, zorder=3 + i_s)
            axf.plot(tb[1:], cov[1:], color=col, lw=1.2, marker=mk, ms=3.4, zorder=3 + i_s)

    # y axes shared across the columns
    for axs, key in ((axes_c, "area"), (axes_d, "se")):
        lo = min(ax.dataLim.y0 for ax in axs)
        hi = max(ax.dataLim.y1 for ax in axs)
        pad = 0.04 * (hi - lo)
        lo = lo - pad if key == "area" else 0.0
        for ax in axs:
            ax.set_ylim(lo, hi + pad)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    m = max(max(abs(l.get_ydata()).max() for l in ax.get_lines() if len(l.get_ydata()) > 2) for ax in axes_e)
    lim = max(ME_AX, m) + 0.06                             # symmetric about 0
    for ax in axes_e:
        ax.set_ylim(-lim, lim)
        ax.yaxis.set_major_locator(FixedLocator([-0.2, -0.1, 0.0, 0.1, 0.2]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if abs(v) > 1e-9 else "0"))
    lo = min(ax.get_ylim()[0] for ax in axes_f)
    hi = max(ax.get_ylim()[1] for ax in axes_f)
    for ax in axes_f:
        ax.set_ylim(min(lo, 93.5), max(hi, 96.5))
        ax.yaxis.set_major_locator(FixedLocator(np.arange(np.ceil(min(lo, 93.5)), 97)))
    for axs in (axes_c, axes_e, axes_d, axes_f):
        share_y(axs)
    axes_c[0].set_ylabel("(c) Corn\nproportion (%)", labelpad=3)
    axes_e[0].set_ylabel("(e) Standardized\nmean error", labelpad=3)
    axes_d[0].set_ylabel("(d) SE of the\nproportion (%)", labelpad=3)
    axes_f[0].set_ylabel(f"(f) {conf:.0%} CI\ncoverage (%)", labelpad=3)

    # legends: box rows (c)-(d) above (c), line rows (e)-(f) above (e); filled column by column
    hs = [Patch(facecolor=c, alpha=0.4, edgecolor=c) for _, _, c, _, _ in SERIES]
    names = [lab for *_, lab in SERIES]
    # column sizes 2, 1, 1: first line = two estimators and the stratified box, second line = truth
    legend_above("area", [hs[0], Line2D([0], [0], **{k: v for k, v in TRUTH.items() if k != "zorder"}), hs[1],
                          Patch(facecolor=GREY, alpha=0.4, edgecolor=GREY)],
                 [names[0], "True proportion (CDL)", names[1], "Stratified, initial map only"], 3)
    legend_above("err", *line_handles([(Line2D([0], [0], **{k: v for k, v in MOD.items() if k != "zorder"}),
                                         r"$|\mathrm{ME}_{\mathrm{std}}|$ = 0.1"),
                                        (Line2D([0], [0], **{k: v for k, v in DASH.items() if k != "zorder"}),
                                         "Nominal level")]), 3)
    legend_above("se", [Line2D([0], [0], color=PURPLE, lw=1.8), Line2D([0], [0], color=RED, lw=0.8)],
                 ["RMS of estimated SE", "Empirical SD"], 2)

    # ------------------------------------------------------------------ shared x axes of rows (b)-(f)
    line_rows = (axes_b, axes_c, axes_d, axes_e, axes_f)       # top to bottom
    for i, axs in enumerate(line_rows):
        for j, ax in enumerate(axs):
            ax.set_xticks(tb)
            ax.set_xlim(-0.5, tb[-1] + 0.5)
            if i == len(line_rows) - 1:
                ax.set_xticklabels(labels[:TN], rotation=60, ha="right", rotation_mode="anchor")
                ax.set_xlabel("Date", labelpad=2)
            else:
                ax.tick_params(axis="x", length=0, labelbottom=False)
            if i == 0 and j > 0:
                ax.tick_params(axis="y", labelleft=False)

    # y-axis titles of all rows on one vertical line, just left of the widest tick labels
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    first = [axs[0] for axs in line_rows]
    x_tick = min(inv.transform(t.get_window_extent())[0, 0]
                 for ax in first for t in ax.get_yticklabels() if t.get_visible() and t.get_text())
    for ax in [ax_a] + first:
        ax.yaxis.set_label_coords(x_tick - fx(LABEL_GAP), 0.5,
                                  transform=blended_transform_factory(fig.transFigure, ax.transAxes))

    out = C.FIGURE_DIR / "Fig5_estimator_performance.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {Path(out).name}  ({W:.1f} x {H:.1f} cm)")


if __name__ == "__main__":
    main()

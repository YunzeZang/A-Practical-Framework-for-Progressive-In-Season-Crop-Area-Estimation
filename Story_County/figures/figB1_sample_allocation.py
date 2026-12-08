"""Fig. B1: effect of the sample allocation on the within-stratum and combined ratio poststratified
estimators, with the total sample size fixed at n = 237 (M = 10,000 replicates per allocation).

Columns: Neyman, proportional and equal allocation; the Neyman column is the 5 % design of Fig. 5.
Rows (all end on 9 August, as in Fig. 5)
    (a) sample units per replicate in the flipped substrata (0, 1) and (1, 0) and failure rate of
        the within-stratum estimator
    (b) estimated corn proportion of the county area (%)
    (c) estimated SE of the proportion (%), RMS of the estimated SEs and empirical SD
    (d) standardized mean error
    (e) coverage of the nominal 95 % confidence interval
Symbols as in Fig. 5 (fig5_estimator_performance.py).

Reads   results/area_estimation/mc_allocation_replicates.npz   (03_mc_sample_allocation.py)
Writes  results/figures/FigB1_sample_allocation.png

Usage   python Story_County/figures/figB1_sample_allocation.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, FixedLocator, NullLocator
from matplotlib.transforms import blended_transform_factory

import plot_style as G
from plot_style import (BLUE, BW, C, DASH, FAIL_TOP, FLIP_CAP, FLIP_FLOOR, FLIP_TOP, FS, GREY, LABEL_GAP,
                        LAST_DATE, ME_AX, ME_LIM, MOD, PURPLE, RED, SERIES, TRUTH, Z95,
                        box, fail_label, line_handles, series_values)

ALLOC_NAME = {"neyman": "Neyman", "proportional": "Proportional", "equal": "Equal"}


def main():
    G.setup_rc()
    z = np.load(C.AREA_DIR / "mc_allocation_replicates.npz")
    pct = 100.0 / float(z["county_area"])                  # ha -> % of the county area
    truth = float(z["true_area"]) * pct
    area, se, flips = z["area"] * pct, z["se"] * pct, z["flips"]
    dates = [str(d) for d in z["dates"]]
    labels = [G.date_label(d) for d in dates]
    TN = dates.index(LAST_DATE) + 1
    tb = np.arange(TN)
    order = list(range(len(z["allocation"])))
    conf = C.CFG["confidence"]

    # ------------------------------------------------------------------ layout (cm), as Fig. 5
    ncol = len(order)
    LEFT, RIGHT, BOT = 2.15, 1.75, 2.10
    PW, CGAP = 4.60, 0.55
    LEG, LEG_DY = 0.50, 0.04
    LEG_H = {"area": 0.95, "err": 0.95, "cov": 0.0}        # (e) shares the legend of (d)
    rows = [("flips", 3.8), ("area", 5.0), ("se", 5.0), ("err", 3.6), ("cov", 4.0)]
    HEAD = 1.05                                            # column headings above legend (a)
    GSEP = 0.70                                            # wider gap between row groups
    gap_above = {"flips": HEAD, "area": GSEP, "se": 0.45, "err": GSEP, "cov": 0.45}
    XL = [LEFT + j * (PW + CGAP) for j in range(ncol)]
    W = XL[-1] + PW + RIGHT
    H = BOT + sum(h + LEG_H.get(k, LEG) + gap_above[k] for k, h in rows)
    fx, fy = (lambda c: c / W), (lambda c: c / H)
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    y = H
    ybox = {}
    for key, h in rows:
        y -= gap_above[key] + LEG_H.get(key, LEG)
        ybox[key] = (y - h, h)
        y -= h

    def legend_above(key, handles, names, ncol_leg):
        b, h = ybox[key]
        fig.legend(handles, names, loc="lower center",
                   bbox_to_anchor=(fx((XL[0] + XL[-1] + PW) / 2), fy(b + h + LEG_DY)),
                   ncol=ncol_leg, frameon=False, fontsize=FS["annot"], handlelength=1.8,
                   handletextpad=0.5, columnspacing=1.4, borderaxespad=0, labelspacing=0.35)

    def row_axes(key):
        b, h = ybox[key]
        return [fig.add_axes([fx(XL[j]), fy(b), fx(PW), fy(h)]) for j in range(ncol)]

    def share_y(axs):
        for j, ax in enumerate(axs):
            if j > 0:
                ax.tick_params(axis="y", labelleft=False)

    # ------------------------------------------------------------------ (a) flips and failure rate
    axes_a = row_axes("flips")
    b_, h_ = ybox["flips"]
    for j, d in enumerate(order):
        ax = axes_a[j]
        x = tb[1:]
        ax.set_yscale("log")
        ax.set_ylim(FLIP_FLOOR, FLIP_TOP)
        for c, (dx, fc, ec) in enumerate(((-G.BAR_W / 2, "white", "0.25"), (G.BAR_W / 2, G.BAR_10, "0.45"))):
            f = flips[d, x, c].astype(float)
            mean = f.mean(axis=1)
            q = np.percentile(f, [2.5, 97.5], axis=1)
            top = np.minimum(mean, FLIP_CAP)
            ax.bar(x + dx, top - FLIP_FLOOR, width=G.BAR_W, bottom=FLIP_FLOOR, color=fc,
                   edgecolor=ec, linewidth=0.6, zorder=2)
            show = q[0] < FLIP_CAP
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
        fr = 100 * np.isnan(z["area"][d, 1:TN, 0]).mean(axis=1)
        ax2.plot(x, fr, color=BLUE, lw=1.2, marker="o", ms=3.0, zorder=4)
        ax2.set_ylim(-4, FAIL_TOP)
        ax2.set_yticks([0, 50, 100])
        ax2.tick_params(axis="x", length=0, labelbottom=False)
        ax2.tick_params(axis="y", labelright=(j == ncol - 1))
        txt = [fail_label(v) for v in fr]
        stagger = any(len(s_) > 2 for s_ in txt)
        for k, (t, s_) in enumerate(zip(x, txt)):
            yy = 0.985 - (0.115 if stagger and k % 2 else 0.0)
            ax.text(t, yy, s_, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=FS["small"], color=BLUE)
        if j == ncol - 1:
            ax2.set_ylabel("Failure\nrate (%)", labelpad=4)
        nh = z["n_h"][d]
        y_head = b_ + h_ + LEG + 0.12
        fig.text(fx(XL[j] + PW / 2), fy(y_head + 0.42), f"{ALLOC_NAME[str(z['allocation'][d])]} allocation",
                 ha="center", va="bottom", fontsize=FS["label"], fontweight="bold")
        fig.text(fx(XL[j] + PW / 2), fy(y_head), f"n = {int(nh.sum())} ({int(nh[0])} / {int(nh[1])})",
                 ha="center", va="bottom", fontsize=FS["annot"], color="0.35")
    axes_a[0].set_ylabel("(a) Flipped\nsample units", labelpad=3)
    legend_above("flips", [Patch(facecolor="white", edgecolor="0.25", lw=0.6),
                           Patch(facecolor=G.BAR_10, edgecolor="0.45", lw=0.6),
                           Line2D([0], [0], color=BLUE, marker="o", lw=1.2, ms=3)],
                 [r"Flips $0\rightarrow1$", r"Flips $1\rightarrow0$", "Failure rate of within-stratum"], 3)

    # ------------------------------------------------------------------ (b) proportion, (c) SE,
    #                                                                    (d) ME_std, (e) coverage
    axes_b, axes_c, axes_d, axes_e = (row_axes(k) for k in ("area", "se", "err", "cov"))
    for j, d in enumerate(order):
        axb, axc, axd, axe = axes_b[j], axes_c[j], axes_d[j], axes_e[j]
        axb.axhline(truth, **TRUTH)
        for yv in (-ME_LIM, ME_LIM):
            axd.axhline(yv, **MOD)
        axd.axhline(0.0, color="0.6", lw=0.6, zorder=1)
        axe.axhline(100 * conf, **DASH)
        for t in tb:
            series = [(0, 0.0, GREY)] if t == 0 else [(e, dx, c) for e, dx, c, _, _ in SERIES]
            for e, dx, col in series:
                x = t + dx
                a, u = series_values(area, z["area"], d, t, e)
                if a.size < 2:
                    continue
                q = np.percentile(a, [2.5, 25, 75, 97.5])
                box(axb, x, q[1], q[2], q[0], q[3], a.mean(), col, "0.1")
                v = se[d, t, e][u]
                q = np.percentile(v, [2.5, 25, 75, 97.5])
                box(axc, x, q[1], q[2], q[0], q[3], np.sqrt((v ** 2).mean()), col, PURPLE, mid_lw=1.8)
                axc.plot([x - BW / 2, x + BW / 2], [a.std(ddof=1)] * 2, color=RED, lw=0.8, zorder=6,
                         solid_capstyle="butt")
        for i_s, (e, _, col, mk, _) in enumerate(SERIES):
            err, cov = [], []
            for t in tb:
                a, u = series_values(area, z["area"], d, t, e)
                err.append((a.mean() - truth) / a.std(ddof=1) if a.size > 1 else np.nan)
                cov.append(100 * np.mean(np.abs(a - truth) <= Z95 * se[d, t, e][u]) if a.size else np.nan)
            if i_s == 0:
                axd.plot(0, err[0], ls="none", marker="*", ms=6.5, color=GREY, zorder=5)
                axe.plot(0, cov[0], ls="none", marker="*", ms=6.5, color=GREY, zorder=5)
            axd.plot(tb[1:], err[1:], color=col, lw=1.2, marker=mk, ms=3.4, zorder=3 + i_s)
            axe.plot(tb[1:], cov[1:], color=col, lw=1.2, marker=mk, ms=3.4, zorder=3 + i_s)

    for axs, key in ((axes_b, "area"), (axes_c, "se")):
        lo = min(ax.dataLim.y0 for ax in axs)
        hi = max(ax.dataLim.y1 for ax in axs)
        pad = 0.04 * (hi - lo)
        lo = lo - pad if key == "area" else 0.0
        for ax in axs:
            ax.set_ylim(lo, hi + pad)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in axes_c:                                      # (c): faint horizontal grid at the SE ticks
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="0.88", lw=0.6)
    m = max(max(abs(l.get_ydata()).max() for l in ax.get_lines() if len(l.get_ydata()) > 2) for ax in axes_d)
    lim = max(ME_AX, m) + 0.06                             # same range rule as Fig. 5 (e)
    for ax in axes_d:
        ax.set_ylim(-lim, lim)
        ax.yaxis.set_major_locator(FixedLocator([-0.2, -0.1, 0.0, 0.1, 0.2]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if abs(v) > 1e-9 else "0"))
    lo = min(ax.get_ylim()[0] for ax in axes_e)
    hi = max(ax.get_ylim()[1] for ax in axes_e)
    for ax in axes_e:
        ax.set_ylim(min(lo, 93.5), max(hi, 96.5))
        ax.yaxis.set_major_locator(FixedLocator(np.arange(np.ceil(min(lo, 93.5)), 97)))
    for axs in (axes_a, axes_b, axes_c, axes_d, axes_e):
        share_y(axs)
    axes_b[0].set_ylabel("(b) Corn\nproportion (%)", labelpad=3)
    axes_c[0].set_ylabel("(c) SE of the\nproportion (%)", labelpad=3)
    axes_d[0].set_ylabel("(d) Standardized\nmean error", labelpad=3)
    axes_e[0].set_ylabel(f"(e) {conf:.0%} CI\ncoverage (%)", labelpad=3)

    hs = [Patch(facecolor=c, alpha=0.4, edgecolor=c) for _, _, c, _, _ in SERIES]
    names = [lab for *_, lab in SERIES]
    # column sizes 2, 1, 1: first line = two estimators and the stratified box, second line = truth
    legend_above("area", [hs[0], Line2D([0], [0], **{k: v for k, v in TRUTH.items() if k != "zorder"}), hs[1],
                          Patch(facecolor=GREY, alpha=0.4, edgecolor=GREY)],
                 [names[0], "True proportion (CDL)", names[1], "Stratified, initial map only"], 3)
    legend_above("se", [Line2D([0], [0], color=PURPLE, lw=1.8), Line2D([0], [0], color=RED, lw=0.8)],
                 ["RMS of estimated SE", "Empirical SD"], 2)
    legend_above("err", *line_handles([(Line2D([0], [0], **{k: v for k, v in MOD.items() if k != "zorder"}),
                                         r"$|\mathrm{ME}_{\mathrm{std}}|$ = 0.1"),
                                        (Line2D([0], [0], **{k: v for k, v in DASH.items() if k != "zorder"}),
                                         "Nominal level")]), 3)

    # ------------------------------------------------------------------ shared x axes
    line_rows = (axes_a, axes_b, axes_c, axes_d, axes_e)       # top to bottom
    for i, axs in enumerate(line_rows):
        for ax in axs:
            ax.set_xticks(tb)
            ax.set_xlim(-0.5, tb[-1] + 0.5)
            if i == len(line_rows) - 1:
                ax.set_xticklabels(labels[:TN], rotation=60, ha="right", rotation_mode="anchor")
                ax.set_xlabel("Date", labelpad=2)
            else:
                ax.tick_params(axis="x", length=0, labelbottom=False)

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    first = [axs[0] for axs in line_rows]
    x_tick = min(inv.transform(t.get_window_extent())[0, 0]
                 for ax in first for t in ax.get_yticklabels() if t.get_visible() and t.get_text())
    for ax in first:
        ax.yaxis.set_label_coords(x_tick - fx(LABEL_GAP), 0.5,
                                  transform=blended_transform_factory(fig.transFigure, ax.transAxes))

    out = C.FIGURE_DIR / "FigB1_sample_allocation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {Path(out).name}  ({W:.1f} x {H:.1f} cm)")


if __name__ == "__main__":
    main()

"""All paper figures, drawn with one shared style and written as vector PDF to paper/figures/.

Reads only result files written by earlier scripts (no new runs):
  results/standalone/standalone.csv                 s1_standalone.py   (encoder alone minus MiniRocket)
  results/standalone/cd_ranks.csv, cd_pairwise_holm_*.csv   s3_cd_winners.py (mean ranks, Holm-adjusted Wilcoxon p)
  results/headline.csv                              16_headline_figure.py (learned-weight B, G at n = 5)
  results/new/twin/e1_w05_intervals.csv             fixed w = 0.5 twin run
Outputs: fig_probe.pdf, fig_standalone.pdf, fig_fusion.pdf, fig_twin.pdf, fig_cd.pdf
Run: python scripts/paper/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/figures"
TEXTWIDTH = 5.5  # inches, ICLR text width: figures are included at \linewidth, so sizes below are final

# Muted cool-warm palette (blue = pretrained / main, red = random twin / contrast, greys = references).
BLUE_D, BLUE_M, BLUE_L, BLUE_XL = "#3b4cc0", "#6f8fe8", "#aac7fd", "#dfe8fb"
RED_D, RED_M, RED_L, RED_XL = "#b40426", "#dd6e55", "#f2a98f", "#fbe3da"
GREY_D, GREY_M, GREY_L = "#333333", "#8c8c8c", "#e6e6e6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.linewidth": 0.6, "axes.edgecolor": GREY_D,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "xtick.direction": "in", "lines.linewidth": 1.1, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def forest_axes(ax, labels, xlabel):
    """Common look of the interval plots: boxed axes, light vertical grid, zero line."""
    y = list(range(len(labels)))[::-1]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.axvline(0, color=GREY_D, lw=0.7, zorder=1)
    ax.grid(axis="x", color=GREY_L, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    return dict(zip(labels, y))


def interval(ax, x, lo, hi, y, color, marker, label=None, filled=True):
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=marker, color=color, ms=4, lw=1.1, capsize=0, zorder=3,
                mfc=color if filled else "white", mec=color, mew=0.9, label=label)


# --------------------------------------------------------------------------- Figure 1: design
def fig_probe():
    W, H = TEXTWIDTH, 2.2  # draw in inches so box and text sizes are final
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, yc, w, h, lines, fc, ec, ls="-"):
        ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=0.8, ls=ls))
        n = len(lines)
        for i, (t, size, weight, col) in enumerate(lines):
            ax.text(x + w / 2, yc + (n - 1) * 0.08 - i * 0.16, t, ha="center", va="center", fontsize=size,
                    weight=weight, color=col)

    def arrow(p, q, color=GREY_D, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=color, ls=ls,
                                     shrinkA=0, shrinkB=0))

    # column 1: support set
    box(0.0, 1.1, 0.75, 0.44, [("Support set", 8.2, "bold", GREY_D), ("$n$ = 5 per class", 7.5, "normal", GREY_D)],
        "white", GREY_D)
    # column 2: feature blocks
    blocks = [("MiniRocket $R$", "random kernels", GREY_L, GREY_D, "-", 1.86),
              ("Pretrained $E_\\mathrm{pre}$", "frozen encoder", BLUE_XL, BLUE_D, "-", 1.36),
              ("Random twin $E_\\mathrm{twin}$", "same shape, random weights", RED_XL, RED_D, "-", 0.86),
              ("Hydra, QUANT", "reference blocks", "white", GREY_M, "--", 0.36)]
    bx, bw, bh = 0.95, 1.55, 0.4
    for title, sub, fc, ec, ls, y in blocks:
        box(bx, y, bw, bh, [(title, 8.2, "bold", GREY_D), (sub, 7.3, "normal", GREY_D)], fc, ec, ls)
        arrow((0.75, 1.1), (bx, y), ec, ls)
    # column 3: probe
    px, pw = 2.75, 1.25
    box(px, 1.1, pw, 0.62, [("Kernel ridge probe", 8.2, "bold", GREY_D),
                            ("$K_w = w K_R + (1-w) K_E$", 7.5, "normal", GREY_D),
                            ("$\\alpha$, $w$ by leave-one-out", 7.0, "normal", GREY_M)], "white", GREY_D)
    for title, sub, fc, ec, ls, y in blocks:
        arrow((bx + bw, y), (px, 1.1 + (y - 1.1) * 0.35), ec, ls)
    # column 4: quantities
    qx = 4.13
    outs = [("$B(E_\\mathrm{pre})$", "acc$(R \\oplus E_\\mathrm{pre})$ $-$ acc$(R)$", BLUE_D, 1.66, "primary"),
            ("$B(E_\\mathrm{twin})$", "acc$(R \\oplus E_\\mathrm{twin})$ $-$ acc$(R)$", RED_D, 1.1, "diagnostic"),
            ("$G_\\mathrm{cond}$", "$B(E_\\mathrm{pre}) - B(E_\\mathrm{twin})$", GREY_D, 0.54, "diagnostic")]
    for name, formula, c, y, role in outs:
        arrow((px + pw, 1.1 + (y - 1.1) * 0.35), (qx, y), c)
        box(qx, y, 1.36, 0.44, [(name + f"  ({role})", 7.9, "bold", c), (formula, 7.3, "normal", GREY_D)],
            "white", c)
    fig.savefig(OUT / "fig_probe.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 2: stand-alone
def fig_standalone():
    s = pd.read_csv(ROOT / "results/standalone/standalone.csv")
    s = s[s.n.astype(str) == "5"]
    order = ["Mantis-8M", "MantisV2", "MOMENT-1-large", "Mantis+", "Chronos-2", "Chronos-T5-large",
             "TimesFM-2.5-200M", "Toto-Open-Base-1.0"]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.82, 2.55))
    y = forest_axes(ax, order, "encoder alone minus MiniRocket alone (accuracy points), $n$ = 5")
    sty = [("UCR", BLUE_D, "o", 0.0), ("UEA", RED_M, "s", -0.24), ("MONSTER", BLUE_M, "D", 0.24)]
    for b, c, m, off in sty:
        d = s[s.benchmark == b]
        for i, r in enumerate(d[d.encoder.isin(order)].itertuples()):
            interval(ax, r.S, r.S_bca_lo95, r.S_bca_hi95, y[r.encoder] + off, c, m,
                     label=f"{b} ({r.n_datasets} datasets)" if i == 0 else None)
    ax.set_xlim(-20, 3)
    ax.axvspan(0, 3, color=GREY_L, alpha=0.5, lw=0)
    ax.text(1.5, len(order) - 0.75, "encoder\nbetter", ha="center", va="top", fontsize=7.5, color=GREY_M)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, frameon=False)
    fig.savefig(OUT / "fig_standalone.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 3: fusion gains
HN = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
      "chronos": "Chronos-T5-large"}


def fig_fusion():
    h = pd.read_csv(ROOT / "results/headline.csv")
    enc = list(HN.values())
    refs = ["Hydra", "QUANT", "Catch22"]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.72, 2.3))
    y = forest_axes(ax, enc + refs, "gain over MiniRocket alone (accuracy points), $n$ = 5")
    for i, e in enumerate(enc):
        r = h[(h.row == e) & (h.quantity == "B(E_pre)")].iloc[0]
        interval(ax, r["mean"], r.lo95, r.hi95, y[e], BLUE_D, "o",
                 label="pretrained encoder, $B(E_\\mathrm{pre})$" if i == 0 else None)
    for i, b in enumerate(refs):
        r = h[(h.row == b) & (h.quantity == "B(block)")].iloc[0]
        interval(ax, r["mean"], r.lo95, r.hi95, y[b], GREY_D, "s", filled=False,
                 label="reference block, $B$" if i == 0 else None)
    ax.axhline(len(refs) - 0.5, color=GREY_M, lw=0.5, ls=":")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, frameon=False)
    fig.savefig(OUT / "fig_fusion.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 4: twin lesson
def fig_twin():
    h = pd.read_csv(ROOT / "results/headline.csv")
    e = pd.read_csv(ROOT / "results/new/twin/e1_w05_intervals.csv")
    enc = list(HN.values())
    Q = [("B(E_pre)", BLUE_D, "o", 0.22, "$B(E_\\mathrm{pre})$", True),
         ("B(E_twin)", RED_D, "D", 0.0, "$B(E_\\mathrm{twin})$", True),
         ("G_cond", GREY_D, "s", -0.22, "$G_\\mathrm{cond}$", False)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25), sharey=True,
                               gridspec_kw=dict(wspace=0.08))
    ya = forest_axes(a, enc, "accuracy points vs. MiniRocket alone")
    forest_axes(b, enc, "accuracy points vs. MiniRocket alone")
    for k, name in HN.items():
        for q, c, m, off, lab, fill in Q:
            r = h[(h.row == name) & (h.quantity == q)].iloc[0]
            interval(a, r["mean"], r.lo95, r.hi95, ya[name] + off, c, m, lab if k == "moment" else None, fill)
            r = e[(e.encoder == k) & (e.quantity == q)].iloc[0]
            interval(b, r["mean"], r.lo95, r.hi95, ya[name] + off, c, m, None, fill)
    a.set_title("(a) learned fusion weight", loc="left")
    b.set_title("(b) fixed fusion weight $w$ = 0.5", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(1.04, -0.2), ncol=3, frameon=False)
    fig.savefig(OUT / "fig_twin.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure A1: CD diagrams
def cd_panel(ax, ranks, P, title, alpha=0.05):
    """Critical-difference diagram (Demsar 2006 layout): rank axis, methods hanging to both sides,
    bars joining methods whose Holm-adjusted pairwise Wilcoxon p exceeds alpha."""
    ranks = ranks.sort_values()
    names, k = list(ranks.index), len(ranks)
    lo, hi = 1, k
    ax.set_xlim(hi + 0.3, lo - 0.3)  # rank 1 on the right, as is conventional
    ax.set_ylim(-0.5 - (k + 1) // 2 * 0.42 - 0.2, 0.8)
    ax.axis("off")
    ax.plot([hi, lo], [0, 0], color=GREY_D, lw=0.7)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [0, 0.09], color=GREY_D, lw=0.7)
        ax.text(t, 0.17, str(t), ha="center", va="bottom", fontsize=8)
    ax.text((lo + hi) / 2, 0.62, title, ha="center", va="bottom", fontsize=8)
    half = (k + 1) // 2
    for i, m in enumerate(names):
        r = ranks[m]
        right = i < half  # best half on the right
        depth = -0.55 - (i if right else k - 1 - i) * 0.42
        xe = lo - 0.25 if right else hi + 0.25
        c = BLUE_D if m == "MiniRocket" else GREY_D
        ax.plot([r, r, xe], [0, depth, depth], color=c, lw=0.7)
        ax.text(xe + (-0.08 if right else 0.08), depth, f"{m}  ({r:.2f})" if right else f"({r:.2f})  {m}",
                ha="left" if right else "right", va="center", fontsize=8, color=c,
                weight="bold" if m == "MiniRocket" else "normal")
    # cliques: maximal runs of rank-adjacent methods that are pairwise not significantly different
    runs = []
    for i in range(k):
        j = i
        while j + 1 < k and all(P.loc[names[a], names[j + 1]] > alpha for a in range(i, j + 1)):
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in runs):
            runs.append((i, j))
    for n, (i, j) in enumerate(runs):
        yb = -0.12 - n * 0.09
        ax.plot([ranks[names[i]], ranks[names[j]]], [yb, yb], color=GREY_D, lw=1.8, solid_capstyle="butt")


def fig_cd():
    R = pd.read_csv(ROOT / "results/standalone/cd_ranks.csv")
    panels = [("n5", "shared linear probe, $n$ = 5"), ("native_n5", "authors' classifiers, $n$ = 5"),
              ("native_all", "authors' classifiers, all labels")]
    fig, axes = plt.subplots(3, 1, figsize=(TEXTWIDTH, 5.6), gridspec_kw=dict(hspace=0.3))
    fig.subplots_adjust(left=0.27, right=0.73)
    for ax, (tag, title) in zip(axes, panels):
        r = R[R.setting == tag].set_index("method").mean_rank
        P = pd.read_csv(ROOT / f"results/standalone/cd_pairwise_holm_{tag}.csv", index_col=0)
        cd_panel(ax, r, P, title)
    fig.savefig(OUT / "fig_cd.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_probe, fig_standalone, fig_fusion, fig_twin, fig_cd):
        f()
        print("wrote", f.__name__)

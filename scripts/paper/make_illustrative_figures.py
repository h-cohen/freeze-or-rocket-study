"""Regenerate the five illustrative figures in paper/figures/:
  - fig1_pipeline.{svg,tikz,png}: Conditional probing & preregistered two-stage flow
  - fig2_power.{svg,pdf,png,tikz}: Statistical power landscape (Table 2)
  - fig3_probe_sensitivity.{svg,pdf,png,tikz}: Linear vs. TabPFN probe sensitivity
  - fig4_heldout_forest.{svg,pdf,png,tikz}: Confirmatory pilot forest plot (Tables 4-5)
  - fig5_boundary_map.{svg,tikz,png}: Boundary-conditions synthesis map

Reads:
  results/steering/6a_trackA_linear.csv
  results/steering/6j_nonlinear_256pc.csv
  (plus frozen Table 2, Table 4, and Table 5 values from paper/main.tex)

Usage:
  python3 scripts/paper/make_illustrative_figures.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})


def _render_svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    """Render an SVG file to PNG via headless Chrome/Chromium if available."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        return
    subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            svg_path.as_uri(),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def make_fig1_pipeline() -> None:
    """Generate Fig. 1: Conditional probing & preregistered two-stage pipeline."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 410" width="960" height="410" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif">
  <defs>
    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748b"/>
    </marker>
    <marker id="arrow-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#eb6834"/>
    </marker>
    <marker id="arrow-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#1baf7a"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2a78d6"/>
    </marker>
    <filter id="card-shadow" x="-3%" y="-3%" width="106%" height="108%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="#0f172a" flood-opacity="0.06"/>
    </filter>
  </defs>

  <rect width="960" height="410" fill="#ffffff"/>

  <!-- Panel (a) -->
  <rect x="14" y="14" width="602" height="382" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>
  <text x="30" y="40" font-size="13.5" font-weight="700" fill="#0f172a">(a) Conditional Probing &amp; Random-Weight Twin Control</text>
  <text x="30" y="57" font-size="10.5" fill="#64748b">Separating pretraining signal from parameter-count effects at n = 5 labels per class</text>

  <rect x="28" y="168" width="96" height="72" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.4" filter="url(#card-shadow)"/>
  <text x="76" y="192" font-size="11" font-weight="700" text-anchor="middle" fill="#1e293b">Time Series</text>
  <text x="76" y="207" font-size="9.5" text-anchor="middle" fill="#475569">Support set</text>
  <text x="76" y="221" font-size="9.5" font-weight="600" text-anchor="middle" fill="#2a78d6">n = 5 / class</text>
  <polyline points="42,232 50,226 58,234 66,223 74,233 82,225 90,231 98,227 108,230" fill="none" stroke="#64748b" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>

  <path d="M 124 188 C 145 188, 145 112, 166 112" fill="none" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrow-slate)"/>
  <path d="M 124 204 L 166 204" fill="none" stroke="#eb6834" stroke-width="1.5" marker-end="url(#arrow-orange)"/>
  <path d="M 124 220 C 145 220, 145 296, 166 296" fill="none" stroke="#1baf7a" stroke-width="1.5" marker-end="url(#arrow-green)"/>

  <rect x="170" y="78" width="154" height="66" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5" filter="url(#card-shadow)"/>
  <text x="247" y="100" font-size="11.5" font-weight="700" text-anchor="middle" fill="#1e293b">MiniRocket (R)</text>
  <text x="247" y="116" font-size="9.5" text-anchor="middle" fill="#475569">9,995 random kernels</text>
  <text x="247" y="131" font-size="9" font-weight="600" text-anchor="middle" fill="#475569">Conditioning baseline (K₁)</text>

  <rect x="170" y="171" width="154" height="66" rx="8" fill="#fff4ef" stroke="#eb6834" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="247" y="193" font-size="11.5" font-weight="700" text-anchor="middle" fill="#9a3412">Pretrained (E_pre)</text>
  <text x="247" y="209" font-size="9.5" text-anchor="middle" fill="#7c2d12">Frozen embeddings (K₂)</text>
  <text x="247" y="224" font-size="8.8" text-anchor="middle" fill="#c2410c">MOMENT · Mantis · Chronos</text>

  <rect x="170" y="264" width="154" height="66" rx="8" fill="#eefbf5" stroke="#1baf7a" stroke-width="1.6" filter="url(#card-shadow)"/>
  <text x="247" y="286" font-size="11.5" font-weight="700" text-anchor="middle" fill="#065f46">Random Twin (E_twin)</text>
  <text x="247" y="302" font-size="9.5" text-anchor="middle" fill="#047857">Same shape, random init</text>
  <text x="247" y="317" font-size="8.8" text-anchor="middle" fill="#059669">5 seeds (diagnostic arm)</text>

  <rect x="170" y="346" width="154" height="34" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4,2"/>
  <text x="247" y="361" font-size="9.2" font-weight="700" text-anchor="middle" fill="#334155">+ Control: Hydra / QUANT</text>
  <text x="247" y="373" font-size="8.5" text-anchor="middle" fill="#64748b">Verifies test sensitivity</text>

  <path d="M 324 112 C 346 112, 346 184, 368 184" fill="none" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrow-slate)"/>
  <path d="M 324 204 L 368 204" fill="none" stroke="#eb6834" stroke-width="1.5" marker-end="url(#arrow-orange)"/>
  <path d="M 324 296 C 346 296, 346 224, 368 224" fill="none" stroke="#1baf7a" stroke-width="1.5" marker-end="url(#arrow-green)"/>

  <rect x="372" y="152" width="112" height="104" rx="10" fill="#eff6ff" stroke="#2a78d6" stroke-width="1.8" filter="url(#card-shadow)"/>
  <text x="428" y="175" font-size="11" font-weight="700" text-anchor="middle" fill="#1e3a8a">Kernel Ridge</text>
  <text x="428" y="190" font-size="11" font-weight="700" text-anchor="middle" fill="#1e3a8a">Probe</text>
  <line x1="386" y1="199" x2="470" y2="199" stroke="#bfdbfe" stroke-width="1"/>
  <text x="428" y="216" font-size="9.5" font-weight="600" text-anchor="middle" fill="#1d4ed8">K_w = wK₁ + (1−w)K₂</text>
  <text x="428" y="232" font-size="8.5" text-anchor="middle" fill="#3b82f6">α via closed-form LOO</text>
  <text x="428" y="245" font-size="8.5" text-anchor="middle" fill="#3b82f6">10 support draws / ds</text>

  <path d="M 484 182 C 500 182, 500 120, 514 120" fill="none" stroke="#eb6834" stroke-width="1.4" marker-end="url(#arrow-orange)"/>
  <path d="M 484 204 L 514 204" fill="none" stroke="#1baf7a" stroke-width="1.4" marker-end="url(#arrow-green)"/>
  <path d="M 484 226 C 500 226, 500 294, 514 294" fill="none" stroke="#2a78d6" stroke-width="1.4" marker-end="url(#arrow-blue)"/>

  <rect x="518" y="84" width="84" height="68" rx="7" fill="#ffffff" stroke="#eb6834" stroke-width="1.5"/>
  <text x="560" y="103" font-size="11" font-weight="700" text-anchor="middle" fill="#c2410c">B(E_pre)</text>
  <text x="560" y="118" font-size="8.5" text-anchor="middle" fill="#475569">acc(R⊕E_pre)</text>
  <text x="560" y="129" font-size="8.5" text-anchor="middle" fill="#475569">− acc(R)</text>
  <rect x="526" y="135" width="68" height="13" rx="3" fill="#ffedd5"/>
  <text x="560" y="144" font-size="7.5" font-weight="700" text-anchor="middle" fill="#9a3412">PRIMARY</text>

  <rect x="518" y="170" width="84" height="68" rx="7" fill="#ffffff" stroke="#1baf7a" stroke-width="1.5"/>
  <text x="560" y="189" font-size="11" font-weight="700" text-anchor="middle" fill="#047857">B(E_twin)</text>
  <text x="560" y="204" font-size="8.5" text-anchor="middle" fill="#475569">acc(R⊕E_twin)</text>
  <text x="560" y="215" font-size="8.5" text-anchor="middle" fill="#475569">− acc(R)</text>
  <rect x="524" y="221" width="72" height="13" rx="3" fill="#d1fae5"/>
  <text x="560" y="230" font-size="7.5" font-weight="700" text-anchor="middle" fill="#065f46">DIAGNOSTIC</text>

  <rect x="518" y="256" width="84" height="78" rx="7" fill="#ffffff" stroke="#2a78d6" stroke-width="1.5"/>
  <text x="560" y="275" font-size="11" font-weight="700" text-anchor="middle" fill="#1d4ed8">G_cond</text>
  <text x="560" y="290" font-size="8.5" text-anchor="middle" fill="#475569">B(E_pre)</text>
  <text x="560" y="301" font-size="8.5" text-anchor="middle" fill="#475569">− B(E_twin)</text>
  <rect x="523" y="309" width="74" height="20" rx="3" fill="#fef3c7" stroke="#f59e0b" stroke-width="0.7"/>
  <text x="560" y="318" font-size="7.2" font-weight="700" text-anchor="middle" fill="#92400e">Twin Lesson:</text>
  <text x="560" y="326" font-size="7" text-anchor="middle" fill="#92400e">beware twin loss</text>

  <!-- Panel (b) -->
  <rect x="628" y="14" width="318" height="382" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>
  <text x="644" y="40" font-size="13.5" font-weight="700" fill="#0f172a">(b) Preregistered Two-Stage Flow</text>
  <text x="644" y="57" font-size="10.5" fill="#64748b">Protocol locked before any held-out score</text>

  <rect x="646" y="78" width="282" height="108" rx="9" fill="#ffffff" stroke="#64748b" stroke-width="1.5" filter="url(#card-shadow)"/>
  <rect x="646" y="78" width="282" height="26" rx="9" fill="#e2e8f0"/>
  <rect x="646" y="95" width="282" height="9" fill="#e2e8f0"/>
  <text x="658" y="96" font-size="11" font-weight="700" fill="#1e293b">Stage 1: Development (96 UCR)</text>
  <rect x="845" y="83" width="74" height="16" rx="4" fill="#ffffff"/>
  <text x="882" y="94" font-size="8" font-weight="700" text-anchor="middle" fill="#475569">EXPLORATORY</text>
  <text x="660" y="122" font-size="9.5" fill="#334155">• Select readout &amp; freeze weights w</text>
  <text x="660" y="138" font-size="9.5" fill="#334155">• Power analysis: Δ = 0.24 pts (80%)</text>
  <text x="660" y="154" font-size="9.5" fill="#334155">• Set pilot margin Δ = 1.00 pt for N = 12</text>
  <text x="660" y="170" font-size="9.5" font-weight="600" fill="#eb6834">• Result: No encoder beats R alone</text>

  <line x1="787" y1="186" x2="787" y2="250" stroke="#2a78d6" stroke-width="2" marker-end="url(#arrow-blue)"/>
  <rect x="676" y="203" width="222" height="32" rx="16" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
  <text x="787" y="218" font-size="9.5" font-weight="700" text-anchor="middle" fill="#92400e">OSF Protocol Freeze (Addendum 3)</text>
  <text x="787" y="229" font-size="8" text-anchor="middle" fill="#b45309">osf.io/f94dx · Frozen before held-out run</text>

  <rect x="646" y="254" width="282" height="126" rx="9" fill="#ffffff" stroke="#2a78d6" stroke-width="1.6" filter="url(#card-shadow)"/>
  <rect x="646" y="254" width="282" height="26" rx="9" fill="#dbeafe"/>
  <rect x="646" y="271" width="282" height="9" fill="#dbeafe"/>
  <text x="658" y="272" font-size="11" font-weight="700" fill="#1e3a8a">Stage 2: Pilot Replication (12 UCR)</text>
  <rect x="840" y="259" width="79" height="16" rx="4" fill="#ffffff"/>
  <text x="879.5" y="270" font-size="8" font-weight="700" text-anchor="middle" fill="#1d4ed8">CONFIRMATORY</text>
  <text x="660" y="298" font-size="9.5" fill="#334155">• Unexposed 2024 UCR additions (single run)</text>
  <text x="660" y="314" font-size="9.5" fill="#334155">• Claims C1 (B_pre &gt; 0), C2 (B_pre &lt; Δ), C3</text>
  <text x="660" y="330" font-size="9.5" fill="#334155">• Validity gates: Planted (pass) · Hydra (fail)</text>
  <text x="660" y="346" font-size="9.5" font-weight="600" fill="#2a78d6">• Result: Inconclusive (needs ~30+ ds)</text>
  <text x="660" y="366" font-size="8.5" font-style="italic" fill="#64748b">Exploratory context: Wearables, MONSTER, UEA</text>
</svg>
"""
    svg_path = OUT / "fig1_pipeline.svg"
    svg_path.write_text(svg)
    _render_svg_to_png(svg_path, OUT / "fig1_pipeline.png", 960, 410)


def make_fig2_power() -> None:
    """Generate Fig. 2: Statistical power landscape (Table 2)."""
    datasets = np.array([12, 27, 96])
    w075_r08 = [1.80, 1.95, 0.24]
    w090_r08 = [0.88, 0.75, 0.24]
    wlrn_r08 = [5.88, 3.13, 0.39]

    r00_w090 = [1.75, 0.64, 0.75]
    r05_w090 = [1.09, 0.40, 0.48]
    r08_w090 = [0.88, 0.75, 0.24]
    r95_w090 = [0.77, 0.34, 0.26]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)

    ax1.axhspan(0, 1.0, color="#fef3c7", alpha=0.45, zorder=0)
    ax1.axhline(1.00, color="#d97706", ls="--", lw=1.1, zorder=1)
    ax1.axhline(0.24, color="#64748b", ls=":", lw=1.0, zorder=1)
    ax1.plot(datasets, wlrn_r08, "o--", color="#64748b", lw=1.8, ms=5.5, label="Learned w (5.88, 3.13 off-scale)")
    ax1.plot(datasets, w075_r08, "s-", color="#eb6834", lw=2.0, ms=6, label="Fixed w = 0.75")
    ax1.plot(datasets, w090_r08, "D-", color="#2a78d6", lw=2.2, ms=6, label="Fixed w = 0.90 (primary)")
    ax1.text(95, 1.07, "Pilot margin Δ = 1.00", fontsize=8.2, fontweight="bold", color="#b45309", ha="right")
    ax1.text(54, 0.08, "Dev resolution (0.24)", fontsize=8.0, color="#475569", ha="center")
    ax1.set_title(r"(a) By fusion weight ($\rho = 0.8$)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Number of datasets (N)", fontsize=9.5)
    ax1.set_ylabel("Min. detectable gain at 80% power (pts)", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    ax2.axhspan(0, 1.0, color="#fef3c7", alpha=0.45, zorder=0)
    ax2.axhline(1.00, color="#d97706", ls="--", lw=1.1, zorder=1)
    ax2.axhline(0.24, color="#64748b", ls=":", lw=1.0, zorder=1)
    ax2.plot(datasets, r00_w090, "^--", color="#94a3b8", lw=1.6, ms=5.5, label=r"$\rho = 0.00$ (orthogonal)")
    ax2.plot(datasets, r05_w090, "o-", color="#1baf7a", lw=1.8, ms=5.5, label=r"$\rho = 0.50$")
    ax2.plot(datasets, r08_w090, "D-", color="#2a78d6", lw=2.2, ms=6, label=r"$\rho = 0.80$ (primary)")
    ax2.plot(datasets, r95_w090, "s-", color="#eb6834", lw=1.8, ms=5.5, label=r"$\rho = 0.95$")
    ax2.annotate("0.88", xy=(12, 0.88), xytext=(16.5, 1.13),
                 fontsize=8.0, fontweight="bold", color="#2a78d6",
                 arrowprops=dict(arrowstyle="-", color="#2a78d6", lw=0.8))
    ax2.text(29, 0.82, "0.75", fontsize=8.0, fontweight="bold", color="#2a78d6")
    ax2.text(95, 0.08, "0.24", fontsize=8.0, fontweight="bold", color="#2a78d6", ha="right")
    ax2.text(95, 1.07, "Δ = 1.00", fontsize=8.2, fontweight="bold", color="#b45309", ha="right")
    ax2.set_title(r"(b) By redundancy $\rho$ (fixed $w = 0.90$)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_xlabel("Number of datasets (N)", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right")

    for ax in (ax1, ax2):
        ax.set_xticks([12, 27, 96])
        ax.set_xticklabels(["12\n(Held-out)", "27\n(Mid)", "96\n(Dev)"])
        ax.set_ylim(0, 2.38)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="both", color="#e2e8f0", lw=0.6)
        ax.set_axisbelow(True)

    fig.suptitle("Statistical Power Landscape: Why 12 Held-Out Datasets Only Resolve Gains ≥ 1.00 pt", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig2_power.svg")
    fig.savefig(OUT / "fig2_power.pdf")
    fig.savefig(OUT / "fig2_power.png", dpi=160)
    plt.close(fig)


def make_fig3_probe_sensitivity() -> None:
    """Generate Fig. 3: Linear vs. TabPFN probe sensitivity on 96 UCR (n=5)."""
    lin = pd.read_csv(ROOT / "results/steering/6a_trackA_linear.csv")
    lin = lin[lin.n.astype(str) == "5"]
    nl = pd.read_csv(ROOT / "results/steering/6j_nonlinear_256pc.csv")
    encs = [
        ("moment", "MOMENT-1-large"),
        ("mantis", "Mantis-8M"),
        ("mantis_plus", "Mantis+"),
        ("mantis_v2", "MantisV2"),
        ("chronos", "Chronos-T5-large"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw={"width_ratios": [1.85, 1.0]})
    ys = np.arange(len(encs))[::-1]
    for i, (e, _nm) in enumerate(encs):
        y = ys[i]
        r_lin = lin[(lin.encoder == e) & (lin.quantity == "B(E_pre)")].iloc[0]
        r_nl_b = nl[(nl.encoder == e) & (nl.quantity == "B(E_pre)")].iloc[0]
        r_nl_g = nl[(nl.encoder == e) & (nl.quantity == "G_cond")].iloc[0]
        ax1.plot([r_lin["mean"], r_nl_b["mean"]], [y + 0.14, y + 0.14], color="#cbd5e1", lw=1.6, zorder=1)
        ax1.errorbar(r_lin["mean"], y + 0.14,
                     xerr=[[r_lin["mean"] - r_lin.lo95], [r_lin.hi95 - r_lin["mean"]]],
                     fmt="s", color="#64748b", ms=5.5, lw=1.5, zorder=3,
                     label=r"Linear ridge $B(E_{\mathrm{pre}})$" if i == 0 else None)
        ax1.errorbar(r_nl_b["mean"], y + 0.14,
                     xerr=[[r_nl_b["mean"] - r_nl_b.lo95], [r_nl_b.hi95 - r_nl_b["mean"]]],
                     fmt="s", color="#eb6834", ms=5.5, lw=1.5, zorder=4,
                     label=r"TabPFN $B(E_{\mathrm{pre}})$" if i == 0 else None)
        ax1.errorbar(r_nl_g["mean"], y - 0.16,
                     xerr=[[r_nl_g["mean"] - r_nl_g.lo95], [r_nl_g.hi95 - r_nl_g["mean"]]],
                     fmt="o", color="#2a78d6", ms=5.5, lw=1.5, zorder=4,
                     label=r"TabPFN $G_{\mathrm{cond}}$" if i == 0 else None)
        if r_nl_g.verdict_prereg == "adds beyond MiniRocket":
            ax1.text(r_nl_g.hi95 + 0.15, y - 0.16, "adds*", fontsize=7.8, fontweight="bold", color="#1d4ed8", va="center")

    ax1.axvline(0, color="#94a3b8", lw=0.9)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([nm for _, nm in encs], fontsize=9)
    ax1.set_xlabel("Gain over MiniRocket baseline (accuracy pts, 95% CI)", fontsize=9)
    ax1.set_xlim(-1.2, 6.4)
    ax1.set_title("(a) Probe-conditional verdicts on 96 UCR (n = 5)", fontsize=10, fontweight="bold", pad=8)
    ax1.grid(axis="x", color="#e2e8f0", lw=0.6)
    ax1.set_axisbelow(True)

    hs, ls = ax1.get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.08, 0.01), ncol=3)

    tab_r = nl[(nl.encoder == "moment") & (nl.quantity == "acc(R)")].iloc[0]["mean"]
    diff_r = nl[(nl.encoder == "moment") & (nl.quantity == "acc(TabPFN R) - acc(linear R)")].iloc[0]["mean"]
    lin_r_acc = tab_r - diff_r
    best_tab = nl[nl.quantity == "acc(R+E_pre)"]["mean"].max()

    bars = ["Linear\nMiniRocket", "TabPFN\n256-PC R", "TabPFN\nBest R+E"]
    vals = [lin_r_acc, tab_r, best_tab]
    cols = ["#475569", "#94a3b8", "#eb6834"]
    b = ax2.bar(bars, vals, color=cols, width=0.56, edgecolor="none", zorder=3)
    for rect, v in zip(b, vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b")

    ax2.annotate("−8.9 pts\nweaker base", xy=(0.72, 65.8), xytext=(1.38, 72.2),
                 fontsize=7.8, color="#b91c1c", fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0, connectionstyle="arc3,rad=0.15"))
    ax2.set_ylim(50, 77)
    ax2.set_ylabel("Mean accuracy on 96 UCR (%)", fontsize=9)
    ax2.set_title("(b) Baseline strength caveat", fontsize=10, fontweight="bold", pad=8)
    ax2.grid(axis="y", color="#e2e8f0", lw=0.6)
    ax2.set_axisbelow(True)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Probe Sensitivity: TabPFN Flips Three Verdicts, But Starts 8.9 Points Below Linear MiniRocket", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(OUT / "fig3_probe_sensitivity.svg")
    fig.savefig(OUT / "fig3_probe_sensitivity.pdf")
    fig.savefig(OUT / "fig3_probe_sensitivity.png", dpi=160)
    plt.close(fig)


def make_fig4_heldout_forest() -> None:
    """Generate Fig. 4: Held-out confirmatory forest plot (Tables 4 & 5)."""
    encoders = [
        ("MOMENT · default",   0.18, -0.51, 1.13, 0.00, 0.65),
        ("MOMENT · chosen",    0.48, -0.29, 1.17, 0.00, 0.57),
        ("Mantis-8M · default",1.98, -0.04, 5.95, 1.06, 0.57),
        ("Mantis-8M · chosen", 1.79,  0.08, 5.03, 1.10, 0.34),
        ("Mantis+ · default",  1.83,  0.39, 5.56, 1.06, 0.09),
        ("Mantis+ · chosen",   1.50,  0.30, 3.68, 1.10, 0.14),
        ("MantisV2 · default", 1.79, -0.29, 5.97, 0.83, 0.57),
        ("MantisV2 · chosen",  1.99,  0.45, 4.92, 0.83, 0.13),
        ("Chronos · default",  2.25,  0.40, 6.58, 0.00, 0.23),
        ("Chronos · chosen",   1.88,  0.22, 5.61, 0.00, 0.24),
    ]
    comparators = [
        ("Hydra (fused, +ctrl)", 0.69, -0.52, 2.34, "p=0.41 (gate failed)"),
        ("MR-Hydra (fused)",     1.62,  0.00, 4.08, ""),
        ("MR-Hydra (alone)",     1.76, -0.28, 4.48, ""),
        ("MultiRocket (alone)",  2.04, -0.06, 5.50, ""),
        ("QUANT (fused)",        2.48,  0.41, 9.22, ""),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    total_rows = len(encoders) + len(comparators)
    ys_enc = np.arange(total_rows - 1, len(comparators) - 1, -1)
    ys_cmp = np.arange(len(comparators) - 1, -1, -1) - 0.35

    ax.axvline(0, color="#64748b", lw=1.0, zorder=1)
    ax.axvline(1.0, color="#d97706", ls="--", lw=1.2, zorder=1)
    ax.text(1.08, total_rows - 0.18, "Margin Δ = 1.00", fontsize=8.2, fontweight="bold", color="#b45309", va="top")

    for idx, (_lab, bpre, lo, hi, btw, pholm) in enumerate(encoders):
        y = ys_enc[idx]
        ax.errorbar(bpre, y + 0.10, xerr=[[bpre - lo], [hi - bpre]],
                    fmt="s", color="#eb6834", ms=5.5, lw=1.7, capsize=0, zorder=4,
                    label=r"$B(E_{\mathrm{pre}})$ (Holm BCa CI)" if idx == 0 else None)
        ax.plot(btw, y - 0.14, "D", color="#1baf7a", ms=5.0, zorder=5,
                label=r"$B(E_{\mathrm{twin}})$ (point est.; 0 = off)" if idx == 0 else None)
        ax.text(9.6, y, f"p={pholm:.2f}", fontsize=7.8, color="#475569", va="center", ha="left")

    ax.axhline(len(comparators) - 0.2, color="#cbd5e1", lw=1.0)

    for idx, (lab, bval, lo, hi, note) in enumerate(comparators):
        y = ys_cmp[idx]
        is_hydra = lab.startswith("Hydra")
        col = "#b91c1c" if is_hydra else "#475569"
        ax.errorbar(bval, y, xerr=[[bval - lo], [hi - bval]],
                    fmt="^", color=col, ms=6.0, lw=1.7, capsize=0, zorder=4,
                    label="Comparator (95% BCa CI)" if idx == 1 else None)
        if note:
            ax.text(hi + 0.18, y, note, fontsize=7.8, fontweight="bold", color="#b91c1c", va="center")

    all_ys = list(ys_enc) + list(ys_cmp)
    all_labs = [e[0] for e in encoders] + [c[0] for c in comparators]
    ax.set_yticks(all_ys)
    ax.set_yticklabels(all_labs, fontsize=8.8)
    for ticklabel in ax.get_yticklabels():
        if ticklabel.get_text().startswith("Hydra"):
            ticklabel.set_color("#b91c1c")
            ticklabel.set_fontweight("bold")

    ax.set_xlim(-1.4, 10.6)
    ax.set_ylim(-1.0, total_rows - 0.1)
    ax.set_xlabel("Gain over MiniRocket alone (accuracy points, 12 held-out datasets, n = 5)", fontsize=9.5)
    ax.set_title("Confirmatory Pilot (12 Held-Out UCR): Wide Intervals & Failed Hydra Gate", fontsize=10.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e2e8f0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_heldout_forest.svg")
    fig.savefig(OUT / "fig4_heldout_forest.pdf")
    fig.savefig(OUT / "fig4_heldout_forest.png", dpi=160)
    plt.close(fig)


def make_fig5_boundary_map() -> None:
    """Generate Fig. 5: Boundary-conditions synthesis map."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 400" width="960" height="400" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif">
  <rect width="960" height="400" fill="#ffffff"/>
  <text x="20" y="30" font-size="14.5" font-weight="700" fill="#0f172a">Boundary Conditions: Where Frozen Encoders Add vs. Where They Do Not (n = 5 labels/class)</text>
  <text x="20" y="48" font-size="10.5" fill="#64748b">Synthesis of confirmatory (Section 6) and exploratory (Sections 4, 7 &amp; Appendix B) evidence across benchmarks, probes, and controls</text>

  <rect x="20" y="64" width="920" height="34" rx="6" fill="#f1f5f9"/>
  <text x="36" y="85" font-size="10.5" font-weight="700" fill="#1e293b">Setting / Benchmark</text>
  <text x="230" y="85" font-size="10.5" font-weight="700" fill="#1e293b">Stage</text>
  <text x="348" y="85" font-size="10.5" font-weight="700" fill="#1e293b">vs. MiniRocket (R)</text>
  <text x="520" y="85" font-size="10.5" font-weight="700" fill="#1e293b">vs. MR-Hydra / Controls</text>
  <text x="720" y="85" font-size="10.5" font-weight="700" fill="#1e293b">Key Takeaway</text>

  <rect x="20" y="104" width="920" height="42" rx="6" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>
  <text x="36" y="123" font-size="10.5" font-weight="700" fill="#0f172a">UCR-96 (Linear Probe)</text>
  <text x="36" y="137" font-size="9" fill="#64748b">5 encoders · Sec. 4.1</text>
  <rect x="230" y="115" width="84" height="20" rx="10" fill="#f1f5f9"/>
  <text x="272" y="129" font-size="8.8" font-weight="700" text-anchor="middle" fill="#475569">Exploratory</text>
  <rect x="348" y="114" width="136" height="22" rx="5" fill="#fee2e2" stroke="#fca5a5" stroke-width="0.8"/>
  <text x="416" y="129" font-size="9.2" font-weight="700" text-anchor="middle" fill="#991b1b">No encoder adds</text>
  <text x="520" y="129" font-size="9.5" fill="#334155">Hydra +ctrl detected (+1.39)</text>
  <text x="720" y="123" font-size="9.2" font-weight="600" fill="#1e293b">Well-powered null (Δ = 0.24)</text>
  <text x="720" y="136" font-size="8.5" fill="#64748b">G_cond &gt; 0 is twin degradation</text>

  <rect x="20" y="152" width="920" height="42" rx="6" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>
  <text x="36" y="171" font-size="10.5" font-weight="700" fill="#0f172a">UCR-96 (TabPFN Probe)</text>
  <text x="36" y="185" font-size="9" fill="#64748b">256-PC R · Sec. 4.2</text>
  <rect x="230" y="163" width="84" height="20" rx="10" fill="#f1f5f9"/>
  <text x="272" y="177" font-size="8.8" font-weight="700" text-anchor="middle" fill="#475569">Exploratory</text>
  <rect x="348" y="162" width="136" height="22" rx="5" fill="#dcfce7" stroke="#86efac" stroke-width="0.8"/>
  <text x="416" y="177" font-size="9.2" font-weight="700" text-anchor="middle" fill="#166534">3/5 add (+1.7 to +3.4)</text>
  <text x="520" y="177" font-size="9.5" fill="#334155">Base is −8.9 pts vs linear R</text>
  <text x="720" y="171" font-size="9.2" font-weight="600" fill="#1e293b">Verdicts are probe-conditional</text>
  <text x="720" y="184" font-size="8.5" fill="#64748b">MOMENT, Mantis-8M, Chronos flip</text>

  <rect x="20" y="200" width="920" height="42" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.2"/>
  <text x="36" y="219" font-size="10.5" font-weight="700" fill="#1e3a8a">UCR-12 Held-Out (2024)</text>
  <text x="36" y="233" font-size="9" fill="#3b82f6">Unexposed · Sec. 6</text>
  <rect x="230" y="211" width="84" height="20" rx="10" fill="#2a78d6"/>
  <text x="272" y="225" font-size="8.8" font-weight="700" text-anchor="middle" fill="#ffffff">Confirmatory</text>
  <rect x="348" y="210" width="136" height="22" rx="5" fill="#fef3c7" stroke="#fcd34d" stroke-width="0.8"/>
  <text x="416" y="225" font-size="9.2" font-weight="700" text-anchor="middle" fill="#92400e">Inconclusive (0/10 sig.)</text>
  <text x="520" y="225" font-size="9.5" fill="#1e3a8a">Hydra gate failed; C3 ns (−0.49)</text>
  <text x="720" y="219" font-size="9.2" font-weight="600" fill="#1e3a8a">Too small for Δ &lt; 1.00</text>
  <text x="720" y="232" font-size="8.5" fill="#3b82f6">Needs ~30+ datasets for Δ ≤ 0.75</text>

  <rect x="20" y="248" width="920" height="42" rx="6" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>
  <text x="36" y="267" font-size="10.5" font-weight="700" fill="#0f172a">Wearables (HAR)</text>
  <text x="36" y="281" font-size="9" fill="#64748b">Capture-24, HHAR, PAMAP2</text>
  <rect x="230" y="259" width="84" height="20" rx="10" fill="#f1f5f9"/>
  <text x="272" y="273" font-size="8.8" font-weight="700" text-anchor="middle" fill="#475569">Exploratory</text>
  <rect x="348" y="258" width="136" height="22" rx="5" fill="#dcfce7" stroke="#86efac" stroke-width="0.8"/>
  <text x="416" y="273" font-size="9.2" font-weight="700" text-anchor="middle" fill="#166534">7/9 pairs add</text>
  <text x="520" y="273" font-size="9.5" fill="#334155">5/9 survive vs MR-Hydra</text>
  <text x="720" y="267" font-size="9.2" font-weight="600" fill="#1e293b">Real but unconfirmed signal</text>
  <text x="720" y="280" font-size="8.5" fill="#64748b">Motivated C4 (not executed)</text>

  <rect x="20" y="296" width="920" height="42" rx="6" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>
  <text x="36" y="315" font-size="10.5" font-weight="700" fill="#0f172a">MONSTER &amp; UEA</text>
  <text x="36" y="329" font-size="9" fill="#64748b">22 ds / multivariate · App. B</text>
  <rect x="230" y="307" width="84" height="20" rx="10" fill="#f1f5f9"/>
  <text x="272" y="321" font-size="8.8" font-weight="700" text-anchor="middle" fill="#475569">Exploratory</text>
  <rect x="348" y="306" width="136" height="22" rx="5" fill="#fef3c7" stroke="#fcd34d" stroke-width="0.8"/>
  <text x="416" y="321" font-size="9.2" font-weight="700" text-anchor="middle" fill="#92400e">Concentrated / Weak</text>
  <text x="520" y="321" font-size="9.5" fill="#334155">0 add vs MR-Hydra (MONSTER)</text>
  <text x="720" y="315" font-size="9.2" font-weight="600" fill="#1e293b">Driven by WISDM2 &amp; LenDB</text>
  <text x="720" y="328" font-size="8.5" fill="#64748b">UEA: MiniRocket adds everywhere</text>

  <rect x="20" y="344" width="920" height="42" rx="6" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>
  <text x="36" y="363" font-size="10.5" font-weight="700" fill="#0f172a">Recent Encoders (UCR-96)</text>
  <text x="36" y="377" font-size="9" fill="#64748b">Chronos-2, TimesFM-2.5, Toto</text>
  <rect x="230" y="355" width="84" height="20" rx="10" fill="#f1f5f9"/>
  <text x="272" y="369" font-size="8.8" font-weight="700" text-anchor="middle" fill="#475569">Exploratory</text>
  <rect x="348" y="354" width="136" height="22" rx="5" fill="#fee2e2" stroke="#fca5a5" stroke-width="0.8"/>
  <text x="416" y="369" font-size="9.2" font-weight="700" text-anchor="middle" fill="#991b1b">None add (B_pre ≤ 0)</text>
  <text x="520" y="369" font-size="9.5" fill="#334155">Chronos-2 G_cond = +1.00</text>
  <text x="720" y="363" font-size="9.2" font-weight="600" fill="#1e293b">Twin Lesson repeats</text>
  <text x="720" y="376" font-size="8.5" fill="#64748b">B_pre = −0.01 vs B_twin = −1.01</text>
</svg>
"""
    svg_path = OUT / "fig5_boundary_map.svg"
    svg_path.write_text(svg)
    _render_svg_to_png(svg_path, OUT / "fig5_boundary_map.png", 960, 400)


def main() -> None:
    make_fig1_pipeline()
    make_fig2_power()
    make_fig3_probe_sensitivity()
    make_fig4_heldout_forest()
    make_fig5_boundary_map()
    print(f"Regenerated all 5 illustrative figures in {OUT}")


if __name__ == "__main__":
    main()

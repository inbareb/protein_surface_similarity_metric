"""Six diagnostic plots for pair mode.

No scientific logic — pure visualization.
All plots saved as both PNG (screen) and SVG (print/vector quality).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

if TYPE_CHECKING:
    from surface_similarity.pipeline import PairResult

# ---------------------------------------------------------------------------
# Global seaborn theme
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font_scale=1.05)

REGIME_PALETTE = {"A": "#2166ac", "B": "#d6604d", "C": "#f4a582", "buried": "#cccccc"}
CHARGE_POS  = "#2166ac"
CHARGE_NEG  = "#d6604d"
CHARGE_NEU  = "#b0b0b0"


def generate_pair_plots(result: "PairResult", output_dir: str, top_n: int = 10) -> None:
    """Generate all 5 pair-mode plots into output_dir/plots/ as PNG + SVG."""
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = result.per_residue_df
    _plot_per_residue_track(df, plots_dir, top_n)
    _plot_top_divergent(df, plots_dir, top_n)
    _plot_score_decomposition(result, plots_dir)
    _plot_sasa_scatter(df, plots_dir, top_n)
    _plot_charge_map(df, plots_dir, result.charge_summary)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _save(base_path: str) -> None:
    """Save current figure as both PNG (150 dpi) and SVG, then close."""
    plt.savefig(base_path + ".png", dpi=150, bbox_inches="tight")
    plt.savefig(base_path + ".svg", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot 1 — Per-residue score track
# ---------------------------------------------------------------------------

def _plot_per_residue_track(df: pd.DataFrame, plots_dir: str, top_n: int) -> None:
    surface = df[df["regime"].isin(["A", "B", "C"])].copy()
    if surface.empty:
        return

    n_pos = len(surface)
    fig_w = max(12, n_pos // 3)

    # constrained_layout avoids y-axis label clipping without manual padding
    fig, (ax_score, ax_sasa) = plt.subplots(
        2, 1, figsize=(fig_w, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
        constrained_layout=True,
    )

    positions  = surface["position"].values
    s_vals     = surface["s_i"].values.astype(float)
    regimes    = surface["regime"].values
    bar_colors = [REGIME_PALETTE.get(r, "#cccccc") for r in regimes]
    ep_mask    = surface["in_epitope"].values

    # Epitope shading
    has_epitope = ep_mask.any()
    for xi, is_ep in enumerate(ep_mask):
        if is_ep:
            ax_score.axvspan(xi - 0.5, xi + 0.5, color="#ffe0b2", alpha=0.45, zorder=1)

    # Score bars
    ax_score.bar(range(n_pos), s_vals, color=bar_colors, alpha=0.88, zorder=2, width=0.85)
    ax_score.axhline(0, color="#333333", linewidth=0.9, linestyle="--", zorder=3)
    ax_score.set_ylim(-1.15, 1.15)
    ax_score.set_ylabel("$s_i$ score\n(−1 divergent → 1 identical)")

    # Annotate top-N most negative s_i
    valid = ~np.isnan(s_vals)
    if valid.any():
        order = np.argsort(np.where(valid, s_vals, np.inf))[:top_n]
        for xi in order:
            label = (f"{surface['aa_ref'].iloc[xi]}"
                     f"{int(surface['residue_number_ref'].iloc[xi]) if pd.notna(surface['residue_number_ref'].iloc[xi]) else '?'}"
                     f"{surface['aa_test'].iloc[xi]}")
            ax_score.annotate(label, xy=(xi, s_vals[xi]),
                              xytext=(0, -20), textcoords="offset points",
                              fontsize=5.5, ha="center", rotation=45, color="#222222")

    if has_epitope:
        ep_patch = mpatches.Patch(color="#ffe0b2", alpha=0.8, label="Epitope")
        ax_score.legend(handles=[ep_patch], loc="upper left", fontsize=8, framealpha=0.85)
    ax_score.set_title("Per-residue surface similarity score track", fontweight="bold", pad=6)

    # SASA sub-panel (bottom strip) — cleaner than twin-axis
    sasa_r = pd.to_numeric(surface["sasa_ref"],  errors="coerce").values
    sasa_v = pd.to_numeric(surface["sasa_test"], errors="coerce").values
    ax_sasa.fill_between(range(n_pos), sasa_r, alpha=0.4, color="#555555", label="Ref")
    ax_sasa.fill_between(range(n_pos), sasa_v, alpha=0.4, color="#999999", label="Variant")
    ax_sasa.set_ylabel("SASA\n(Å²)", fontsize=8)
    ax_sasa.legend(fontsize=7, loc="upper right", framealpha=0.7)
    ax_sasa.set_xticks(range(n_pos))
    ax_sasa.set_xticklabels(positions, rotation=90, fontsize=4.5)
    ax_sasa.set_xlabel("Surface residue (alignment position)")

    _save(os.path.join(plots_dir, "per_residue_track"))


# ---------------------------------------------------------------------------
# Plot 2 — Top divergent positions
# ---------------------------------------------------------------------------

def _plot_top_divergent(df: pd.DataFrame, plots_dir: str, top_n: int) -> None:
    surface = df[df["regime"].isin(["A", "B", "C"])].dropna(subset=["weighted_contribution"])
    top = surface.nsmallest(top_n, "weighted_contribution")
    if top.empty:
        return

    def _label(row) -> str:
        aa_v   = "b" if row["aa_test"] == "-" else row["aa_test"]
        resnum = int(row["residue_number_ref"]) if pd.notna(row["residue_number_ref"]) else "?"
        return f"{row['aa_ref']}{resnum}{aa_v}  [{row['regime']}]"

    labels = [_label(row) for _, row in top.iterrows()]
    values = top["weighted_contribution"].values.astype(float)
    bar_colors = [REGIME_PALETTE.get(r, "#aaaaaa") for r in top["regime"].values]

    fig, ax = plt.subplots(figsize=(8, max(3.5, len(labels) * 0.52)), constrained_layout=True)
    bars = ax.barh(range(len(labels)), values, color=bar_colors, alpha=0.88,
                   edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        xpos = val - 0.005 if val < 0 else val + 0.002
        ha   = "right" if val < 0 else "left"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha=ha, fontsize=7.5, color="#222222")

    ax.set_xlabel(
        "Weighted divergence  (w\u1d62 \u00d7 s\u1d62)\n"
        "w\u1d62 = SASA-based exposure weight [0\u20131]   \u00b7   "
        "s\u1d62 = substitution score from matrix [\u22121 to 1]\n"
        "More negative \u2192 residue contributes more to surface divergence",
        fontsize=8, labelpad=10,
    )
    ax.set_title(f"Top {top_n} most divergent surface positions  (worst first)", fontweight="bold")
    sns.despine(left=True)
    _save(os.path.join(plots_dir, "top_divergent"))


# ---------------------------------------------------------------------------
# Plot 3 — Score decomposition
# ---------------------------------------------------------------------------

def _plot_score_decomposition(result: "PairResult", plots_dir: str) -> None:
    active = set(result.active_components)
    alpha  = result.alpha

    palette = sns.color_palette("muted")

    # Only include active components (skip disabled ones entirely)
    components: list[tuple[str, float, object]] = []
    if "cov" in active:
        components.append(("COV\n(surface coverage)", result.cov, palette[0]))
    if "q" in active:
        components.append((f"\u03b1\u00b7Q_norm\n(substitution quality, \u03b1={alpha:.2f})",
                           alpha * result.q_norm, palette[2]))
    if "t" in active:
        components.append((f"(1\u2212\u03b1)\u00b7T_norm\n(topology change, 1\u2212\u03b1={(1-alpha):.2f})",
                           (1 - alpha) * result.t_norm, palette[4]))
    # Final score always shown
    components.append(("S  (final score)", result.s_global, palette[5]))

    fig, ax = plt.subplots(figsize=(8.5, max(3.5, len(components) * 0.7)), constrained_layout=True)

    for i, (name, val, color) in enumerate(components):
        ax.barh(i, val, color=color, alpha=0.88, edgecolor="white")
        ax.text(val + 0.012, i, f"{val:.3f}", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(range(len(components)))
    ax.set_yticklabels([c[0] for c in components], fontsize=9)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("Score value  (0 = completely different,  1 = identical)", fontsize=9)
    ax.set_title("Score decomposition", fontweight="bold")
    ax.axvline(result.s_global, color="#333333", linewidth=1.2, linestyle=":",
               alpha=0.6, label=f"S = {result.s_global:.3f}")
    ax.legend(fontsize=8)
    sns.despine(left=True)
    _save(os.path.join(plots_dir, "score_decomposition"))


# ---------------------------------------------------------------------------
# Plot 4 — SASA scatter
# ---------------------------------------------------------------------------

def _plot_sasa_scatter(df: pd.DataFrame, plots_dir: str, top_n: int) -> None:
    surface = df[df["regime"].isin(["A", "B", "C"])].copy()
    if surface.empty:
        return

    x = pd.to_numeric(surface["sasa_ref"],  errors="coerce").values
    y = pd.to_numeric(surface["sasa_test"], errors="coerce").values

    fig, ax = plt.subplots(figsize=(6.5, 6.5), constrained_layout=True)

    for regime, grp in surface.groupby("regime"):
        xi = pd.to_numeric(grp["sasa_ref"],  errors="coerce").values
        yi = pd.to_numeric(grp["sasa_test"], errors="coerce").values
        sns.scatterplot(x=xi, y=yi, ax=ax,
                        color=REGIME_PALETTE[regime], label=f"Regime {regime}",
                        s=55, alpha=0.75, edgecolor="white", linewidth=0.4)

    lim = max(np.nanmax(x), np.nanmax(y)) * 1.05 if len(x) > 0 else 100
    ax.plot([0, lim], [0, lim], color="#555555", linewidth=1,
            linestyle="--", alpha=0.6, label="Equal exposure")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("SASA — Reference (Å²)")
    ax.set_ylabel("SASA — Test protein (Å²)")
    ax.set_title("SASA comparison\nAbove diagonal = gained exposure in variant   ·   Below = lost exposure",
                 fontweight="bold")

    deviations = np.abs(x - y)
    order = np.argsort(-np.where(np.isnan(deviations), -np.inf, deviations))[:top_n]
    for idx in order:
        row = surface.iloc[idx]
        resnum = int(row["residue_number_ref"]) if pd.notna(row["residue_number_ref"]) else "?"
        ax.annotate(f"{row['aa_ref']}{resnum}",
                    xy=(x[idx], y[idx]), xytext=(6, 4),
                    textcoords="offset points", fontsize=6.5, color="#222222")

    ax.legend(fontsize=8, framealpha=0.85)
    sns.despine()
    _save(os.path.join(plots_dir, "sasa_scatter"))


# ---------------------------------------------------------------------------
# Plot 5 — Charge map
# ---------------------------------------------------------------------------

def _plot_charge_map(df: pd.DataFrame, plots_dir: str, charge_summary: dict) -> None:
    surface = df[df["regime"].isin(["A", "B", "C"])].copy()
    if surface.empty:
        return

    charge_r = surface["charge_ref"].values.astype(float)
    charge_v = surface["charge_test"].values.astype(float)
    n = len(surface)

    def _bar_color(val: float) -> str:
        return CHARGE_POS if val > 0 else (CHARGE_NEG if val < 0 else CHARGE_NEU)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(9, n // 3), 5),
                                   sharex=True, constrained_layout=True)

    for i, (cr, cv) in enumerate(zip(charge_r, charge_v)):
        ax1.bar(i, cr, color=_bar_color(cr), alpha=0.85, width=0.85)
        ax2.bar(i, cv, color=_bar_color(cv), alpha=0.85, width=0.85)
        if cr != 0 and cv != 0 and (cr > 0) != (cv > 0):
            for ax in (ax1, ax2):
                ax.axvline(i, color="#111111", linewidth=1.8, alpha=0.4)

    ref_net = charge_summary["ref_net_surface_charge"]
    var_net = charge_summary["test_net_surface_charge"]
    n_rev   = len(charge_summary.get("charge_reversals", []))

    ax1.set_ylabel("Formal charge")
    ax1.set_title(f"Reference  (net surface charge = {ref_net:+.1f})", fontsize=9)
    ax1.axhline(0, color="#555555", linewidth=0.6)

    ax2.set_ylabel("Formal charge")
    ax2.set_title(f"Test protein  (net = {var_net:+.1f}  |  {n_rev} charge reversal{'s' if n_rev != 1 else ''})",
                  fontsize=9)
    ax2.axhline(0, color="#555555", linewidth=0.6)
    ax2.set_xticks(range(n))
    ax2.set_xticklabels(surface["residue_number_ref"].values, rotation=90, fontsize=4.5)
    ax2.set_xlabel("Surface residue (reference numbering)")

    pos_patch = mpatches.Patch(color=CHARGE_POS, label="Positive (+)")
    neg_patch = mpatches.Patch(color=CHARGE_NEG, label="Negative (−)")
    neu_patch = mpatches.Patch(color=CHARGE_NEU, label="Neutral")
    ax1.legend(handles=[pos_patch, neg_patch, neu_patch], fontsize=7, loc="upper right")

    plt.suptitle("Surface charge map  (vertical lines = charge reversals)", fontweight="bold")
    sns.despine()
    _save(os.path.join(plots_dir, "charge_map"))


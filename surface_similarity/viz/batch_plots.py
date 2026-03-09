"""Five diagnostic plots for batch mode.

No scientific logic — pure visualization.
All plots saved as both PNG (screen) and SVG (print/vector quality).
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Global seaborn theme — applied once at import time
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font_scale=1.05)


def generate_batch_plots(
    summary_df: pd.DataFrame,
    per_residue_data: dict[str, pd.DataFrame],
    batch_dir: str,
) -> None:
    """Generate all 5 batch plots into batch_dir/plots/ as PNG + SVG."""
    plots_dir = os.path.join(batch_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    _plot_variant_ranking(summary_df, plots_dir)
    _plot_component_heatmap(summary_df, plots_dir)
    _plot_per_residue_heatmap(summary_df, per_residue_data, plots_dir)
    _plot_top_divergent_across_variants(summary_df, per_residue_data, plots_dir)
    _plot_charge_map_comparison(summary_df, plots_dir)


# ---------------------------------------------------------------------------
# Shared save helper
# ---------------------------------------------------------------------------

def _save(base_path: str) -> None:
    """Save current figure as both PNG (150 dpi) and SVG, then close."""
    plt.savefig(base_path + ".png", dpi=150, bbox_inches="tight")
    plt.savefig(base_path + ".svg", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Batch Plot 1 — Variant ranking bar chart
# ---------------------------------------------------------------------------

def _plot_variant_ranking(df: pd.DataFrame, plots_dir: str) -> None:
    df_sorted = df.dropna(subset=["S_global"]).sort_values("S_global", ascending=True)
    if df_sorted.empty:
        return

    n = len(df_sorted)
    fig, ax = plt.subplots(figsize=(9, max(3.5, n * 0.48)))

    has_groups = ("group" in df_sorted.columns
                  and df_sorted["group"].notna().any()
                  and df_sorted["group"].ne("").any())

    if has_groups:
        groups = df_sorted["group"].unique()
        group_palette = sns.color_palette("tab10", len(groups))
        group_colors = {g: group_palette[i] for i, g in enumerate(groups)}
        bar_colors = [group_colors[g] for g in df_sorted["group"]]
        handles = [plt.Rectangle((0, 0), 1, 1, color=group_colors[g]) for g in groups]
        ax.legend(handles, groups, title="Group", loc="lower right", fontsize=7)
    else:
        scores = df_sorted["S_global"].values
        normed = (scores - scores.min()) / max(scores.max() - scores.min(), 1e-9)
        bar_colors = [sns.color_palette("RdYlGn", 256)[int(v * 255)] for v in normed]

    bars = ax.barh(range(n), df_sorted["S_global"].values, color=bar_colors, alpha=0.88,
                   edgecolor="white", linewidth=0.5)

    # Inline score labels
    for bar, val in zip(bars, df_sorted["S_global"].values):
        ax.text(val + 0.012, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8, fontweight="bold")

    ax.set_yticks(range(n))
    ax.set_yticklabels(df_sorted["name"].values, fontsize=9)
    ax.set_xlabel("S_global (0 = completely different, 1 = identical)", fontsize=9)
    ax.set_xlim(0, 1.18)
    ax.set_title("Test protein ranking by final similarity score (S_global)", fontweight="bold")

    if "S_epitope" in df_sorted.columns:
        for yi, ep_val in enumerate(df_sorted["S_epitope"].values):
            if pd.notna(ep_val):
                ax.plot(ep_val, yi, "k^", markersize=6,
                        label="S_epitope" if yi == 0 else "", zorder=5)
        ax.legend(fontsize=7, loc="lower right")

    sns.despine(left=True)
    plt.tight_layout()
    _save(os.path.join(plots_dir, "batch_ranking"))


# ---------------------------------------------------------------------------
# Batch Plot 2 — Component heatmap (seaborn)
# ---------------------------------------------------------------------------

def _plot_component_heatmap(df: pd.DataFrame, plots_dir: str) -> None:
    cols = ["COV", "Q_norm", "T_norm", "S_global"]
    available = [c for c in cols if c in df.columns]
    df_sorted = df.dropna(subset=["S_global"]).sort_values("S_global", ascending=False)
    if df_sorted.empty:
        return

    mat = df_sorted.set_index("name")[available].astype(float)
    if mat.empty:
        return

    fig_h = max(3.5, len(df_sorted) * 0.52)
    fig_w = max(5, len(available) * 1.4 + 1)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        mat,
        ax=ax,
        cmap="RdYlBu",
        vmin=0, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 8},
        linewidths=0.4, linecolor="#dddddd",
        cbar_kws={"label": "Score (0–1)", "shrink": 0.8},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=9, rotation=0)
    ax.tick_params(axis="y", labelsize=8, rotation=0)
    ax.set_title("Score component heatmap per variant", fontweight="bold", pad=10)
    plt.tight_layout()
    _save(os.path.join(plots_dir, "batch_component_heatmap"))


# ---------------------------------------------------------------------------
# Batch Plot 3 — Per-residue score heatmap (seaborn)
# ---------------------------------------------------------------------------

def _plot_per_residue_heatmap(
    summary_df: pd.DataFrame,
    per_residue_data: dict[str, pd.DataFrame],
    plots_dir: str,
) -> None:
    df_sorted = summary_df.dropna(subset=["S_global"]).sort_values("S_global", ascending=False)
    names = [n for n in df_sorted["name"].values if n in per_residue_data]
    if not names:
        return

    all_positions: list[int] = []
    for name in names:
        d = per_residue_data[name]
        all_positions.extend(d[d["regime"].isin(["A", "B", "C"])]["position"].tolist())
    positions = sorted(set(all_positions))
    if not positions:
        return

    mat = np.full((len(names), len(positions)), np.nan)
    for ri, name in enumerate(names):
        d = per_residue_data[name]
        for pi, pos in enumerate(positions):
            row = d[d["position"] == pos]
            if not row.empty and row["regime"].iloc[0] != "buried":
                mat[ri, pi] = pd.to_numeric(row["s_i"].iloc[0], errors="coerce")

    mat_df = pd.DataFrame(mat, index=names, columns=positions)

    fig_w = max(9, len(positions) * 0.28)
    fig_h = max(3.5, len(names) * 0.52)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(
        mat_df,
        ax=ax,
        cmap=cmap,
        vmin=-1, vmax=1,
        mask=np.isnan(mat),
        linewidths=0.0,
        cbar_kws={"label": "$s_i$ (−1 = divergent, 1 = identical)", "shrink": 0.6},
        xticklabels=True,
    )
    ax.set_xlabel("Surface alignment position", fontsize=9)
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=5, rotation=90)
    ax.tick_params(axis="y", labelsize=8, rotation=0)
    ax.set_title("Per-residue score heatmap across variants (surface positions only)", fontweight="bold")
    plt.tight_layout()
    _save(os.path.join(plots_dir, "batch_per_residue_heatmap"))


# ---------------------------------------------------------------------------
# Batch Plot 4 — Top divergent positions across variants
# ---------------------------------------------------------------------------

def _plot_top_divergent_across_variants(
    summary_df: pd.DataFrame,
    per_residue_data: dict[str, pd.DataFrame],
    plots_dir: str,
    top_n: int = 10,
) -> None:
    df_sorted = summary_df.dropna(subset=["S_global"]).sort_values("S_global", ascending=False)
    names = [n for n in df_sorted["name"].values if n in per_residue_data]
    if not names:
        return

    wc_by_pos: dict[int, list[float]] = {}
    for name in names:
        d = per_residue_data[name]
        surf = d[d["regime"].isin(["A", "B", "C"])].dropna(subset=["weighted_contribution"])
        for _, row in surf.iterrows():
            pos = int(row["position"])
            wc_by_pos.setdefault(pos, []).append(float(row["weighted_contribution"]))

    mean_wc = {pos: np.mean(vals) for pos, vals in wc_by_pos.items()}
    top_positions = sorted(mean_wc, key=lambda p: mean_wc[p])[:top_n]
    if not top_positions:
        return

    fig, ax = plt.subplots(figsize=(max(7, len(top_positions) * 1.2), 4.5))
    x_offsets = np.linspace(-0.3, 0.3, len(names))
    palette = sns.color_palette("tab10", len(names))

    for vi, name in enumerate(names):
        d = per_residue_data[name]
        vals = []
        for pos in top_positions:
            row = d[d["position"] == pos]
            if not row.empty and row["regime"].iloc[0] != "buried":
                vals.append(pd.to_numeric(row["s_i"].iloc[0], errors="coerce"))
            else:
                vals.append(np.nan)
        ax.plot(
            np.array(range(len(top_positions))) + x_offsets[vi],
            vals, "o", color=palette[vi], label=name, markersize=6, alpha=0.85,
        )

    ax.set_xticks(range(len(top_positions)))
    ax.set_xticklabels([str(p) for p in top_positions], fontsize=9)
    ax.axhline(0, color="#444444", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Surface alignment position (selected by lowest mean weighted divergence)", fontsize=8)
    ax.set_ylabel("$s_i$  (substitution score, −1 to 1)", fontsize=9)
    ax.set_title(f"Top {top_n} most divergent positions — per-variant $s_i$ comparison",
                 fontweight="bold")
    ax.legend(fontsize=7, loc="upper right", framealpha=0.85)
    sns.despine()
    plt.tight_layout()
    _save(os.path.join(plots_dir, "batch_top_divergent"))


# ---------------------------------------------------------------------------
# Batch Plot 5 — Charge map comparison
# ---------------------------------------------------------------------------

def _plot_charge_map_comparison(df: pd.DataFrame, plots_dir: str) -> None:
    df_sorted = df.dropna(subset=["S_global"]).sort_values("S_global", ascending=False)
    if df_sorted.empty or "net_charge_ref" not in df_sorted.columns:
        return

    charge_delta = df_sorted["net_charge_test"].values - df_sorted["net_charge_ref"].values
    names        = df_sorted["name"].values
    reversals    = df_sorted["n_charge_reversals"].values

    colors = [sns.color_palette("muted")[3] if d < 0 else sns.color_palette("muted")[0]
              for d in charge_delta]

    n = len(names)
    fig, ax = plt.subplots(figsize=(9, max(3.5, n * 0.48)))
    bars = ax.barh(range(n), charge_delta, color=colors, alpha=0.88, edgecolor="white")

    for bar, delta, rev in zip(bars, charge_delta, reversals):
        # Inline delta label
        xpos = delta + (0.06 if delta >= 0 else -0.06)
        ha   = "left" if delta >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                f"{delta:+.1f}", va="center", ha=ha, fontsize=8)
        # Reversal annotation
        if pd.notna(rev) and int(rev) > 0:
            xann = delta + (0.25 if delta >= 0 else -0.25)
            ax.text(xann, bar.get_y() + bar.get_height() / 2,
                    f"⚡ {int(rev)} reversal{'s' if int(rev) > 1 else ''}",
                    va="center", ha=ha, fontsize=7, color="#cc0000")

    ax.axvline(0, color="#444444", linewidth=0.9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Net surface charge change  (test − reference)\n"
                  "Blue = gained positive charge   Red = gained negative charge", fontsize=8)
    ax.set_title("Surface charge comparison across test proteins", fontweight="bold")
    sns.despine(left=True)
    plt.tight_layout()
    _save(os.path.join(plots_dir, "batch_charge_map"))

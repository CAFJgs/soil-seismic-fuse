"""Colour code, plotting style and one function per figure.

Colour roles (used consistently in every figure and in the presentation):
  GREEN  = inputs and measurements (campaigns, sands, measured points)
  BLUE   = model outputs (predictions, bands, clusters, laboratory factors, laws)
  GREY   = axes, text and reference lines (1:1 line, limits)
  CORAL  = attention (a measurement outside the promised band, a threshold, a physical limit)
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon, Rectangle

# 2. Colour code and plotting style
# ======================================================================================
# The colour carries meaning in every figure:
#   GREEN  = inputs and measurements: what the experiments are and what they measured (campaigns, sands, data points)
#   BLUE   = outputs: what a model computes or predicts (predictions, bands, clusters, lab factors, laws)
#   GREY   = neutral: axes, text, reference lines (1:1 line, limits)
#   CORAL  = attention: a measurement outside the promised band, a threshold, the positive side of a matrix
#   TEAL ↔ WHITE ↔ CORAL = signed matrices (correlations, PCA loadings): teal negative, coral positive
PALETTE = {"slate": "#2D3F54", "steel": "#52647A", "green": "#73CC80", "navy": "#004C94", "blue": "#006ECF",
           "sky": "#3C93FA", "aqua": "#00D4C6", "teal": "#0FA69D", "deep_teal": "#028183"}
GREENS = ["#0B5D3B", "#1B8A4C", "#4CAF6E", "#73CC80", "#A8E0B0", "#028183", "#0FA69D", "#9BC53D"]
BLUES = ["#0B2545", "#004C94", "#006ECF", "#3C93FA", "#8DB8F0", "#00D4C6", "#5E60CE"]
GREYS = ["#1F2933", "#4B5563", "#6B7280", "#9CA3AF", "#C9CED6", "#E5E7EB"]
CORAL = "#E4572E"
MEASURED, MEASURED_DARK = "#4CAF6E", "#0B5D3B"           # measured data points / lines
MODEL, MODEL_LIGHT = "#004C94", "#3C93FA"                # model outputs / bands
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]
INK, MUTED, GRID = "#1F2933", "#6B7280", "#E5E7EB"
CLUSTER_COLORS = ["#004C94", "#00D4C6", "#5E60CE", "#8DB8F0", "#0B2545", "#3C93FA", "#028183"]   # blue family, high contrast
SAND_COLORS = {"Nevada Sand": "#0B5D3B", "Longstone Sand": "#73CC80", "Ticino Sand": "#028183", "Toyoura Sand": "#9BC53D"}
CMAP_INPUT = LinearSegmentedColormap.from_list("inputs", ["#E8F6EA", "#73CC80", "#1B8A4C", "#0B5D3B"])
CMAP_OUTPUT = LinearSegmentedColormap.from_list("outputs", ["#E3EEFB", "#3C93FA", "#004C94", "#0B2545"])
CMAP_SIGNED = LinearSegmentedColormap.from_list("signed", ["#028183", "#8FD3CF", "#FFFFFF", "#F4A38A", CORAL])
FIG_DIR = Path("reports/figures")


def apply_style():
    """Grey axes and text, white background, 300-dpi export; the colour roles above for the data."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "axes.labelcolor": MUTED, "axes.labelsize": 9.5, "axes.edgecolor": "#C9CED6", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.prop_cycle": cycler(color=BLUES), "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK,
        "lines.linewidth": 1.8, "scatter.edgecolors": "none", "patch.edgecolor": "white"})


def gridxy(ax):
    """Light grid on both axes (log-log plots)."""
    ax.grid(True, axis="both", color=GRID, lw=0.8)


def set_fig_dir(path):
    """Folder where every figure is saved as a 200-dpi PNG."""
    global FIG_DIR
    FIG_DIR = Path(path)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def finish(name):
    """Save the current figure; show it in a notebook, close it in a script (non-interactive backend)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    if "agg" in mpl.get_backend().lower():
        plt.close()
    else:
        plt.show()


def colour_note(ax, text, y=-0.28):
    """Small grey line under a plot that says what the colours mean."""
    ax.text(0, y, text, transform=ax.transAxes, fontsize=7.5, color=MUTED, ha="left", va="top")


def campaign_styles(series):
    """One green shade + one marker per campaign (a campaign is an experiment → green)."""
    return {s: dict(color=GREENS[i % 6], marker=MARKERS[i % len(MARKERS)]) for i, s in enumerate(series)}


# ======================================================================================

# 5. Schematic of the mechanism
# ======================================================================================
def draw_schematic():
    """Two panels: footing at rest, and rocking on yielding soil (contact zone, uplift, yielding wedge, settlement)."""
    SOILC, SOIL_EDGE, FTG, COL, MASS, YIELD = "#EEF0F3", "#9CA3AF", "#6B7280", "#2D3F54", "#004C94", "#3C93FA"
    B, t, h = 2.0, 0.28, 2.6

    def arrow(ax, p0, p1, color="k", lw=1.6, ms=12, style="-|>"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw))

    def dim(ax, p0, p1, text, off=(0, 0)):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<->", mutation_scale=9, color="0.25", lw=0.9))
        ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, ha="center", va="center", fontsize=9, color="0.15")

    def draw(ax, tilt_deg, settle, AAc):
        th = np.deg2rad(-tilt_deg); Bc = B / AAc
        piv = np.array([B / 2 - Bc, -settle])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        T = lambda p: R @ (np.array(p, float) - np.array([B / 2 - Bc, 0])) + piv
        xs = np.linspace(-3.2, 3.2, 400); surf = np.zeros_like(xs)
        if tilt_deg:
            surf -= settle * np.exp(-((xs - 0.2) / 0.9) ** 6); surf += 0.10 * np.exp(-((xs - 1.45) / 0.28) ** 2)
        ax.add_patch(Polygon(np.c_[np.r_[xs, 3.2, -3.2], np.r_[surf, -2.6, -2.6]], color=SOILC, zorder=0))
        ax.plot(xs, surf, color=SOIL_EDGE, lw=1.2, zorder=1)
        rng = np.random.default_rng(0)
        ax.plot(rng.uniform(-3.1, 3.1, 260), rng.uniform(-2.5, -0.15, 260), ".", ms=1.2, color=SOIL_EDGE, alpha=0.5, zorder=1)
        corners = [(-B / 2, 0), (B / 2, 0), (B / 2, t), (-B / 2, t)]
        if tilt_deg:
            x0, x1 = B / 2 - Bc, B / 2; u = np.linspace(0, 1, 60)
            xw = x0 + (x1 + 0.75 - x0) * u; yw = -settle - 0.62 * np.sin(np.pi * u) ** 0.9 * (1 - 0.35 * u)
            ax.add_patch(Polygon(np.c_[np.r_[xw, x1 + 0.45, x1], np.r_[yw, 0.06, -settle - 0.06]], closed=True,
                                 fc=YIELD, alpha=0.18, ec=YIELD, ls="--", lw=1.2, zorder=2))
            ax.annotate("yielding soil under the loaded edge\n(bearing-capacity mechanism):\nenergy dissipated", xy=(B / 2 + 0.35, -0.4),
                        xytext=(0.6, -1.45), fontsize=8.5, color="#006ECF", ha="left", va="top",
                        arrowprops=dict(arrowstyle="->", lw=0.9, color="#006ECF"))
        foot = np.array([T(p) for p in corners]) if tilt_deg else np.array(corners)
        ax.add_patch(Polygon(foot, color=FTG, zorder=4))
        base_c, top_c = (foot[0] + foot[1]) / 2, (foot[2] + foot[3]) / 2
        up = (top_c - base_c) / np.linalg.norm(top_c - base_c); side = np.array([up[1], -up[0]])
        col_top = top_c + up * (h - t - 0.25)
        ax.add_patch(Polygon([top_c - 0.09 * side, top_c + 0.09 * side, col_top + 0.09 * side, col_top - 0.09 * side], color=COL, zorder=4))
        mass_c = base_c + up * h
        ax.add_patch(Circle(mass_c, 0.24, color=MASS, zorder=5))
        arrow(ax, mass_c + [-0.32, 0.05], mass_c + np.array([-0.32, -0.75]), lw=1.4)
        ax.text(mass_c[0] - 0.42, mass_c[1] - 0.45, "N = mg", ha="right", fontsize=9)
        if tilt_deg:
            arrow(ax, mass_c + [0.24, 0], mass_c + [1.25, 0], color="#004C94", lw=2.2, ms=16)
            ax.text(mass_c[0] + 0.75, mass_c[1] + 0.18, "inertia Q", color="#004C94", fontsize=9, ha="center")
            ax.add_patch(Arc(base_c + [0, 0.05], 0.9, 0.9, angle=0, theta1=200, theta2=340, color="#028183", lw=1.6))
            arrow(ax, base_c + [0.42, -0.10], base_c + [0.45, 0.02], color="#028183", lw=1.6, ms=11)
            ax.text(base_c[0] - 0.62, base_c[1] - 0.42, "M = Q·h", color="#028183", fontsize=9)
            for x in np.linspace(B / 2 - Bc + 0.04, B / 2 - 0.04, 5):
                p = T((x, 0)); arrow(ax, p + [0, -0.38], p + [0, -0.02], color="#0FA69D", lw=1.0, ms=7)
            pa, pb = T((B / 2 - Bc, 0)) + [0, -0.52], T((B / 2, 0)) + [0, -0.52]
            dim(ax, pa, pb, "")
            ax.text((pa[0] + pb[0]) / 2, pa[1] - 0.25, r"contact width $B_c = B/(A/A_c)$", fontsize=8.5, color="#0FA69D", ha="center", va="top")
            gl = T((-B / 2, 0))
            ax.annotate("uplift gap\n(no tension in soil)", xy=(gl[0] + 0.12, gl[1] - 0.04), xytext=(-3.0, 0.65), fontsize=8.5,
                        arrowprops=dict(arrowstyle="->", lw=0.9))
            ax.annotate("rotation centre: inside the footing,\nnot at the corner; moves towards the\nloaded edge as $A/A_c$ increases\n(lighter footing, Deng & Kutter 2012)",
                        xy=piv, xytext=(0.75, 1.75), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.9))
            ax.plot(*piv, "o", ms=4, color="k", zorder=6)
            ax.annotate("settlement s", xy=(-0.2, -settle), xytext=(-2.9, -0.55), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.9))
            for x0, ang in [(-0.6, -120), (0.2, -75)]:
                u = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))]); s_ = np.linspace(0, 1, 60)
                pts = np.array([x0, -0.7]) + np.outer(s_ * 0.8, u) + np.outer(0.05 * np.sin(s_ * 24), [u[1], -u[0]])
                ax.plot(pts[:, 0], pts[:, 1], color="0.35", lw=0.9); arrow(ax, pts[-3], pts[-1] + 0.05 * u, color="0.35", lw=0.9, ms=8)
            ax.text(-2.9, -2.4, "waves radiated into the ground (radiation damping)", fontsize=8, color="0.3")
        else:
            for x in np.linspace(-B / 2 + 0.1, B / 2 - 0.1, 9):
                arrow(ax, (x, -0.38), (x, -0.02), color="#0FA69D", lw=1.0, ms=7)
            ax.text(0, -0.62, "uniform contact pressure q over the whole area A", ha="center", fontsize=8.5, color="#0FA69D")
            dim(ax, (-B / 2, t + 0.15), (B / 2, t + 0.15), "B", off=(-0.55, 0.15))
            dim(ax, (-B / 2 - 0.35, 0), (-B / 2 - 0.35, h), "h", off=(-0.15, 0))
            dim(ax, (B / 2 + 0.2, 0), (B / 2 + 0.2, t), "t", off=(0.15, 0))
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-2.6, 3.4); ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6))
    draw(axs[0], 0, 0, 1); axs[0].set_title("At rest: full contact, static load only", fontsize=10.5)
    draw(axs[1], 6, 0.10, 4); axs[1].set_title("Rocking on yielding soil ($A/A_c$ = 4, tilt exaggerated)", fontsize=10.5)
    plt.tight_layout(); finish("01_schematic")


# ======================================================================================
# 6. Figures — green = inputs/measured, blue = outputs/model, grey = reference, coral = attention
# ======================================================================================
def fig_data_checks(fc, flags_G1):
    """Left: every reported A/Ac (log scale) with the impossible ones (< 1) in coral.
    Right: peak normalised moment m_max per campaign with the rigid-block limit m = 1."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax = axs[0]; aac = fc["AAc"]
    ok, bad = aac[~flags_G1 & (aac > 0)], fc.loc[flags_G1, "AAc"]
    ax.hist(np.log10(ok), bins=30, color=MEASURED, label=f"physically possible (A/Ac ≥ 1): {len(ok)}")
    ax.axvline(0, color=GREYS[1], ls="--", lw=1); ax.text(0.02, 2, "A/Ac = 1", fontsize=8, color=MUTED, rotation=90, va="bottom")
    ax.set(xlabel="log10(A/Ac) [-]", ylabel="packets", title=f"A/Ac as reported: {int(flags_G1.sum())} impossible values (G1)")
    ax.text(0.98, 0.95, f"impossible: {int(flags_G1.sum())} packets,\nall P2011SQF, Ac/A = −0.108\n→ A/Ac = −9.3 (removed)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=CORAL)
    ax.legend(loc="center right", fontsize=7.5)
    ax = axs[1]; series = sorted(fc["series"].unique()); sty = campaign_styles(series)
    for i, s in enumerate(series):
        v = fc.loc[fc["series"] == s, "m_max"].dropna()
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.25, 0.25, len(v)), v, s=10, alpha=0.7, **sty[s])
    ax.axhline(1, color=CORAL, lw=1.2, ls="--"); ax.text(-0.4, 2.12, "coral line m = 1: tipping moment of a rigid block (G2)", ha="left", fontsize=8, color=CORAL)
    ax.set_xticks(range(len(series))); ax.set_xticklabels(series, rotation=30, ha="right", fontsize=8)
    ax.set(ylabel="m_max = 2M_max/(P·L) [-]", title="Peak normalised moment per campaign")
    colour_note(axs[1], "green = measured packets (one shade + marker per campaign); coral = physical limit", y=-0.42)
    plt.tight_layout(); finish("02_data_checks")


def fig_campaigns(fc_ok, series_order):
    """Three views of the test conditions; one green shade + marker per campaign."""
    sty = campaign_styles(series_order)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for s, g in fc_ok.groupby("series"):
        axs[0].scatter(g["q"], g["Dr"], s=26, alpha=0.85, label=s, **sty[s])
        axs[1].scatter(g["L"], g["AAc"], s=26, alpha=0.85, **sty[s])
        axs[2].scatter(g["th_cum"], g["sL"], s=16, alpha=0.7, **sty[s])
    axs[0].set(xscale="log", xlabel="bearing pressure q [kPa] (stress level)", ylabel="relative density Dr [%]", title="Soil state differs by campaign")
    axs[1].set(xscale="log", yscale="log", xlabel="footing length L [m] (prototype scale)", ylabel="A/Ac [-]", title="Scales span 2 orders of magnitude")
    axs[2].set(xscale="log", xlabel="cumulative rotation θ_cum [rad]", ylabel="residual settlement s/L [% of L]", title="Responses cluster by campaign")
    for ax in axs: gridxy(ax)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="center right", fontsize=7.5, title="campaign (measured)", title_fontsize=8)
    plt.tight_layout(rect=(0, 0, 0.85, 1)); finish("03_campaigns")


def fig_clustering(ks, inertia, bic, sil, ari_km, ari_gmm, n_series, k_sel):
    """How many clusters? Elbow of k-means (chosen k in coral), BIC of the GMM, silhouette, and agreement with the campaigns (ARI)."""
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.5))
    axs[0].plot(ks, inertia, "o-", color=MODEL); axs[0].axvline(k_sel, color=CORAL, lw=1.2, ls="--")
    axs[0].text(k_sel + 0.2, max(inertia) * 0.9, f"elbow: k = {k_sel}", color=CORAL, fontsize=8)
    axs[0].set(xlabel="number of clusters k", ylabel="inertia (within-cluster scatter)", title="k-means elbow")
    axs[1].plot(ks, bic, "s-", color=MODEL_LIGHT); axs[1].set(xlabel="number of clusters k", ylabel="BIC (lower = better)", title="GMM: BIC")
    axs[2].plot(ks, sil, "o-", color=MODEL); axs[2].axvline(k_sel, color=CORAL, lw=1.2, ls="--")
    axs[2].set(xlabel="number of clusters k", ylabel="silhouette (higher = better)", title="k-means: silhouette")
    axs[3].plot(ks, ari_km, "o-", color=MODEL, label="k-means"); axs[3].plot(ks, ari_gmm, "s--", color=MODEL_LIGHT, label="GMM")
    axs[3].axvline(n_series, ls=":", c=GREYS[2], lw=1); axs[3].text(n_series + 0.2, 0.05, "# campaigns", color=MUTED, fontsize=8)
    axs[3].set(xlabel="number of clusters k", ylabel="ARI vs. campaigns", title="Clusters = campaigns?", ylim=(0, 1)); axs[3].legend()
    colour_note(axs[0], "blue = model output (clustering); coral = chosen number of clusters", y=-0.3)
    plt.tight_layout(); finish("04_clustering")


def fig_clusters_plane(Z, series, labels, k_sel, series_order):
    """PCA plane of the distinct test configurations: left coloured by campaign (green, input), right by k-means cluster (blue, model)."""
    sty = campaign_styles(series_order)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for s in series_order:
        m = (series == s)
        axs[0].scatter(Z[m, 0], Z[m, 1], s=30, alpha=0.9, label=s, **sty[s])
    cl_colors = CLUSTER_COLORS[:k_sel] if k_sel <= len(CLUSTER_COLORS) else plt.cm.Blues(np.linspace(0.35, 1, k_sel))
    for c in range(k_sel):
        m = labels == c
        axs[1].scatter(Z[m, 0], Z[m, 1], s=30, alpha=0.9, color=cl_colors[c], edgecolors="white", linewidths=0.4,
                       label=f"cluster {c + 1} ({m.sum()} configurations)")
    for ax in axs: gridxy(ax)
    axs[0].set(title="True campaigns (input)", xlabel="PC1 [-]", ylabel="PC2 [-]"); axs[0].legend(fontsize=7, ncol=2)
    axs[1].set(title=f"k-means clusters, k = {k_sel} (model output)", xlabel="PC1 [-]"); axs[1].legend(fontsize=7)
    plt.tight_layout(); finish("05_clusters_pca_plane")


def fig_pca(ev, LOAD):
    """Scree plot (variance per component, coral fading with rank) + signed loadings (teal negative, coral positive)."""
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    k = np.arange(1, len(ev) + 1); fade = [mpl.colors.to_rgba(CORAL, a) for a in np.linspace(1, 0.25, len(ev))]
    axs[0].bar(k, ev, color=fade); axs[0].plot(k, np.cumsum(ev), "o-", color=PALETTE["deep_teal"], label="cumulative")
    axs[0].axhline(0.9, ls=":", color=GREYS[3]); axs[0].text(len(ev), 0.91, "90 %", ha="right", fontsize=8, color=MUTED)
    axs[0].set(xlabel="principal component", ylabel="explained variance [-]", title="Scree: bars = each component, line = cumulative", xticks=k)
    axs[0].legend(loc="center right")
    im = axs[1].imshow(LOAD.T.values, cmap=CMAP_SIGNED, norm=TwoSlopeNorm(0, -0.7, 0.7), aspect="auto"); axs[1].grid(False)
    axs[1].set_xticks(range(len(LOAD))); axs[1].set_xticklabels(LOAD.index, rotation=45, ha="right")
    axs[1].set_yticks(range(LOAD.shape[1])); axs[1].set_yticklabels(LOAD.columns)
    for i in range(LOAD.shape[1]):
        for j in range(len(LOAD)):
            axs[1].text(j, i, f"{LOAD.iloc[j, i]:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(LOAD.iloc[j, i]) > 0.45 else INK)
    plt.colorbar(im, ax=axs[1], label="loading (teal −, coral +)")
    axs[1].set_title("Loadings: how much each input builds each component")
    plt.tight_layout(); finish("06_pca_loadings")


def fig_xgb_three_tests(P, y, yd):
    """Measured (x) vs predicted (y) settlement for the three tests; points = model predictions (blue shades)."""
    from sklearn.metrics import r2_score
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (k, p), col in zip(axs, P.items(), [BLUES[3], BLUES[1], BLUES[0]]):
        yy = yd if k == "earthquake tests" else y
        ax.scatter(yy, p, s=12, alpha=0.7, color=col); lim = [-6, 27]; ax.plot(lim, lim, "--", color=GREYS[2], lw=0.9)
        ax.set(xlim=lim, ylim=lim, xlabel="measured s/L [% of L]", ylabel="predicted s/L [% of L]", title=f"{k}: R² = {r2_score(yy, p):.2f}"); gridxy(ax)
    colour_note(axs[0], "blue = XGBoost prediction (darker = harder test); grey dashed = perfect prediction", y=-0.22)
    plt.tight_layout(); finish("07_xgb_three_tests")


def fig_shap(SV, X, names, share):
    """SHAP beeswarm (colour = input value, green scale) + share of the credit per group (bar shade proportional to the share)."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]; order = np.argsort(np.abs(SV).mean(0)); rng = np.random.default_rng(0)
    for row, j in enumerate(order):
        v = X[:, j]; c = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v) + 1e-12)
        ax.scatter(SV[:, j], row + rng.uniform(-0.3, 0.3, len(v)), c=c, cmap=CMAP_INPUT, s=8, lw=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([names[j] for j in order]); ax.axvline(0, color=GREYS[2], lw=0.8)
    ax.set(xlabel="SHAP value = push on predicted s/L [% of L]", title="SHAP: contribution of each input")
    sm = plt.cm.ScalarMappable(cmap=CMAP_INPUT); cb = plt.colorbar(sm, ax=ax, ticks=[0, 1]); cb.ax.set_yticklabels(["low", "high"]); cb.set_label("input value")
    sh = share.sort_values()                                           # bar colour on the SAME scale as its length: darker = larger share
    axs[1].barh(sh.index, sh.values, color=CMAP_INPUT(0.25 + 0.75 * sh.values / sh.values.max()))
    for k_, v_ in sh.items():
        axs[1].text(v_ + 0.01, k_, f"{100 * v_:.0f} %", va="center", fontsize=9, color=INK)
    axs[1].grid(True, axis="x", color=GRID); axs[1].grid(False, axis="y")
    axs[1].set(xlabel="share of mean |SHAP| [-]", title="Soil vs. structure vs. demand")
    plt.tight_layout(); finish("08_shap")


def fig_lab_factors(labs, q, qs, order, grid_th, bands):
    """Left: lab factor per campaign (median + 90 % interval), model without (navy) and with (sky) soil terms.
    Right: one footing in the least-settling lab, the most-settling lab and a lab never seen."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]; y_ = np.arange(len(labs))
    ax.hlines(y_ + 0.15, q[0][order], q[2][order], color=MODEL, lw=2.2, label="without soil terms"); ax.plot(q[1][order], y_ + 0.15, "o", color=MODEL)
    ax.hlines(y_ - 0.15, qs[0][order], qs[2][order], color=MODEL_LIGHT, lw=2.2, label="with soil terms (Dr, I_R)")
    ax.plot(qs[1][order], y_ - 0.15, "o", color=MODEL_LIGHT)
    ax.axvline(1, color=GREYS[2], ls="--", lw=0.9); ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"]); ax.minorticks_off()
    ax.set_yticks(y_); ax.set_yticklabels([labs[i] for i in order], fontsize=8.5); gridxy(ax)
    ax.set(xlabel="campaign factor on settlement [-] (dot = median, bar = 90 % credible interval)", title="Same physics, different campaign")
    ax.legend(loc="lower right")
    ax = axs[1]
    for (label, (lo, md, hi)), col, alpha in zip(bands.items(), [MODEL, BLUES[5], BLUES[3]], [0.15, 0.35, 0.35]):
        ax.fill_between(1000 * grid_th, lo, hi, color=col, alpha=alpha, lw=0); ax.plot(1000 * grid_th, md, color=col, lw=1.8, label=label)
    ax.set(xlabel="cumulative rotation θ_cum [mrad]", ylabel="residual settlement s/L [% of L]", ylim=(-2, 16),
           title="One footing (A/Ac = 4, surface, centrifuge)"); ax.legend(fontsize=7.5, loc="upper left")
    colour_note(axs[0], "all blue = model output (posterior); grey dashed = average campaign", y=-0.22)
    plt.tight_layout(); finish("09_lab_factors")


def fig_calibration(curves, Qm, yv, levels):
    """Left: observed vs promised coverage. Right: every packet predicted as if its campaign were new (band, median, measured)."""
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4))
    ax = axs[0]
    for (label, nom, emp), col in zip(curves, [BLUES[3], BLUES[1]]):
        ax.plot(nom, emp, "o-", color=col, label=label)
    ax.plot([0, 100], [0, 100], "--", color=GREYS[2], lw=0.9, label="perfect calibration")
    ax.set(xlabel="promised coverage of the band [%]", ylabel="observed coverage [%]", title="Does the model keep its promise?"); ax.legend()
    ax = axs[1]; L = list(levels); o = np.argsort(Qm[L.index(50)]); inside = (yv >= Qm[0]) & (yv <= Qm[-1])
    ax.fill_between(np.arange(len(o)), Qm[0][o], Qm[-1][o], color=MODEL_LIGHT, alpha=0.2, lw=0, label="90 % band (model)")
    ax.plot(np.arange(len(o)), Qm[L.index(50)][o], color=MODEL, lw=1.2, label="median (model)")
    ax.scatter(np.arange(len(o))[inside[o]], yv[o][inside[o]], s=7, color=MEASURED, label="measured, inside")
    ax.scatter(np.arange(len(o))[~inside[o]], yv[o][~inside[o]], s=10, color=CORAL, marker="x", label="measured, outside")
    ax.set(yscale="symlog", xlabel="packets sorted by predicted median", ylabel="s/L [% of L] (symlog)",
           title="Every campaign predicted as if it were new"); ax.legend(fontsize=7.5, loc="upper left")
    plt.tight_layout(); finish("10_calibration")


def fig_fordy_bands(Qfd, yfd, levels):
    """FoRCy-trained model on FoRDy earthquake events: median ± 90 % band (blue) vs measured (green inside, coral outside)."""
    L = list(levels); med = Qfd[L.index(50)]; inside = (yfd >= Qfd[0]) & (yfd <= Qfd[-1])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.errorbar(med, yfd, xerr=[med - Qfd[0], Qfd[-1] - med], fmt="none", ecolor=MODEL_LIGHT, alpha=0.35, lw=1)
    ax.scatter(med[inside], yfd[inside], s=14, color=MEASURED, label=f"inside the 90 % band ({inside.mean():.0%})")
    ax.scatter(med[~inside], yfd[~inside], s=16, color=CORAL, marker="x", label="outside")
    lim = [-1.5, 25]; ax.plot(lim, lim, "--", color=GREYS[2], lw=0.9)
    ax.set(xscale="symlog", yscale="symlog", xlim=lim, ylim=lim, xlabel="predicted median s/L [% of L] (bars: 90 % band)",
           ylabel="measured s/L [% of L]", title="FoRCy-trained model on FoRDy shaking"); gridxy(ax); ax.legend(loc="upper left")
    plt.tight_layout(); finish("11_fordy_transfer")


def fig_desilva(LV, inK, inB):
    """Measured stiffness and damping of every cycle vs the de Silva et al. (2023) laws, by sand (green shades)."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for sand, gg in LV.groupby("sand"):
        col = SAND_COLORS.get(sand, GREYS[2]); gk, gb_ = gg[inK.loc[gg.index]], gg[inB.loc[gg.index]]
        axs[0].scatter(gk["K_dS_pred"], gk["K_dS_meas"], s=10, alpha=0.6, color=col, label=f"{sand} (n={len(gk)})")
        axs[1].scatter(gb_["beta_dS_pred"], gb_["beta"], s=10, alpha=0.6, color=col, label=f"{sand} (n={len(gb_)})")
    for ax, lo, hi in [(axs[0], 5, 1000), (axs[1], 0.01, 1)]:
        ax.plot([lo, hi], [lo, hi], "--", color=GREYS[2], lw=0.9); ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi)); gridxy(ax)
    axs[0].set(xlabel="de Silva law: Kyy/(N·B) [1/rad]", ylabel="measured K/2 [1/rad]", title="Rocking stiffness (A/Ac ≤ 10)")
    axs[1].set(xlabel="de Silva law: damping ratio β [-]", ylabel="measured β [-]", title="Damping ratio (3 < A/Ac < 10)")
    axs[0].legend(fontsize=7); colour_note(axs[0], "green shades = measured cycles by sand; grey dashed = law = measurement", y=-0.2)
    plt.tight_layout(); finish("12_desilva_laws")


def fig_cann_loops(LT, TH, MM, MP, OK):
    """One typical test per sand: measured loop (green) and the learned macro-element (blue) on the same rotation history."""
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, sand in zip(axs, ["Nevada Sand", "Longstone Sand", "Ticino Sand", "Toyoura Sand"]):
        cand = LT[(LT["sand"] == sand) & (LT["n_branch"] >= 6)]
        i = cand["nrmse_fit"].sub(cand["nrmse_fit"].median()).abs().idxmin(); ok = OK[i]
        ax.plot(1000 * TH[i][ok].ravel(), MM[i][ok].ravel(), color=MEASURED, lw=1.3, label="measured")
        ax.plot(1000 * TH[i][ok].ravel(), MP[i][ok].ravel(), color=MODEL, lw=1.4, label="CANN macro-element")
        for s_ in (1, -1): ax.axhline(s_ * LT.loc[i, "m_lim"], ls=":", color=GREYS[2], lw=0.8)
        ax.set(title=f"{sand} — {LT.loc[i, 'series']}\nA/Ac={LT.loc[i, 'AAc']:.1f}, Dr={LT.loc[i, 'Dr']:.0f}%, η={LT.loc[i, 'eta']:.2f}, NRMSE={LT.loc[i, 'nrmse_fit']:.2f}",
               xlabel="rotation θ [mrad]")
    axs[0].set_ylabel("m = 2M/(P·L) [-]"); axs[0].legend(loc="upper left")
    colour_note(axs[0], "green = measured; blue = model; dotted = ±m_lim", y=-0.2)
    plt.tight_layout(); finish("13_cann_loops")


def fig_cann_parameters(LT):
    """Learned parameters per test (model output on y) against inputs on x; colour = sand (input)."""
    from matplotlib.ticker import FixedLocator, NullFormatter
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    for sand, g in LT.groupby("sand"):
        kw = dict(color=SAND_COLORS.get(sand, GREYS[2]), s=18, alpha=0.8, label=sand)
        axs[0].scatter(g["AAc"], g["eta"], **kw); axs[1].scatter(g["Dr"], g["eta"], **kw); axs[2].scatter(g["AAc"], g["cap"], **kw)
    axs[0].set(xscale="log", xlabel="A/Ac [-]", ylabel="η = share of soil yielding [-]", title="Heavier footings yield the soil more")
    axs[1].set(xlabel="relative density Dr [%]", ylabel="η [-]", title="…but density alone does not order η")
    axs[2].axhline(1, color=GREYS[2], ls="--", lw=0.9)
    axs[2].set(xscale="log", xlabel="A/Ac [-]", ylabel="m_cap / m_lim [-]", title="Capacity vs. Housner/Gajan limit")
    for a in axs: gridxy(a)
    for a in (axs[0], axs[2]):
        a.xaxis.set_major_locator(FixedLocator([1.5, 2, 3, 5, 10, 20, 40])); a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticklabels(["1.5", "2", "3", "5", "10", "20", "40"])
    axs[0].legend(); colour_note(axs[0], "colour = sand (input); y = parameter learned by the CANN (output)", y=-0.22)
    plt.tight_layout(); finish("14_cann_parameters")


def fig_cann_unseen(per_series):
    """Median moment error per held-out campaign: CANN (navy) vs one fixed macro-element (sky)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    order = per_series.sort_values("nrmse_fixed").index; x = np.arange(len(order))
    ax.bar(x - 0.2, per_series.loc[order, "nrmse_cann"], 0.4, color=MODEL, label="CANN (inputs → parameters)")
    ax.bar(x + 0.2, per_series.loc[order, "nrmse_fixed"], 0.4, color=MODEL_LIGHT, label="one fixed macro-element")
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    ax.set(ylabel="median NRMSE of m(θ)", title="Constitutive law on an unseen campaign"); ax.legend()
    plt.tight_layout(); finish("15_cann_unseen")


def fig_uncertainty(UNC_T):
    """Size of each error source (1 standard deviation, ln units): green = from the experiments, blue = from the simplified laws."""
    ln_terms = UNC_T[UNC_T.index.str.contains(r"\(ln\)")].iloc[:, 0].sort_values()
    cols = [MODEL_LIGHT if "simplified" in k else GREENS[1] for k in ln_terms.index]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(ln_terms.index, ln_terms.values, color=cols); ax.grid(True, axis="x", color=GRID); ax.grid(False, axis="y")
    ax.axvline(np.log(2), color=CORAL, ls="--", lw=1); ax.text(np.log(2) + 0.01, -0.6, "factor 2", color=CORAL, fontsize=8)
    ax.set(xlabel="1 standard deviation in ln units (0.69 = a factor of 2)", title="Where the uncertainty comes from")
    colour_note(ax, "green = from the experiments (sensors, laboratory); blue = from simplified laws (models)", y=-0.25)
    plt.tight_layout(); finish("16_uncertainty_budget")


def fig_campaign_curve(per):
    """Learning curve over campaigns: each point = median over the ten test campaigns (shade = interquartile range)."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    x = sorted(per["n_train"].unique())

    def band(ax, model, metric, color, label, marker):
        g = per[per["model"] == model].groupby("n_train")[metric]
        md, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
        ax.fill_between(md.index, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(md.index, md.values, marker + "-", color=color, label=label)
    band(axs[0], "XGBoost", "MAE", MODEL_LIGHT, "XGBoost", "s")
    band(axs[0], "Bayesian", "MAE", MODEL, "Bayesian model (median)", "o")
    axs[0].set(xlabel="campaigns used for training", ylabel="MAE on the new campaign [% of L]",
               title="Error on a campaign never seen", xticks=x, ylim=(0, None))
    axs[0].legend(loc="upper right")
    band(axs[1], "Bayesian", "coverage90", MODEL, "Bayesian 90 % band", "o")
    axs[1].axhline(90, color=CORAL, ls="--", lw=1)
    axs[1].text(4, 84, "promised 90 %", color=CORAL, fontsize=8, ha="center")
    axs[1].set(xlabel="campaigns used for training", ylabel="inside the 90 % band [%]", ylim=(0, 105),
               title="Coverage on the new campaign", xticks=x)
    band(axs[2], "Bayesian", "width90", MODEL, "Bayesian 90 % band", "o")
    axs[2].set(xlabel="campaigns used for training", ylabel="median width of the 90 % band [% of L]",
               title="Width of the band", xticks=x, ylim=(0, None))
    colour_note(axs[0], "blue = model output; line = median over the 10 test campaigns, shade = interquartile range", y=-0.24)
    plt.tight_layout(); finish("17_campaign_curve")


def fig_univariate(fc_ok):
    """Distributions of the target and the main inputs (measured → green); log scale where the range spans decades."""
    spec = [("sL", "residual settlement s/L [% of L]", False), ("th_cum", "cumulative rotation θ_cum [rad]", True),
            ("AAc", "A/Ac [-]", True), ("Dr", "relative density Dr [%]", False),
            ("q", "bearing pressure q [kPa]", True), ("L", "footing length L [m] (prototype)", True)]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 6.2))
    for ax, (c, lab, lg) in zip(axs.ravel(), spec):
        v = fc_ok[c].dropna()
        v = v[v > 0] if lg else v
        bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 30) if lg else 30
        ax.hist(v, bins=bins, color=MEASURED, edgecolor="white", linewidth=0.4)
        ax.axvline(v.median(), color=GREYS[1], ls="--", lw=1)
        ax.text(0.98, 0.92, f"median {v.median():.3g}\nn = {len(v)}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
        if lg:
            ax.set_xscale("log")
        ax.set(xlabel=lab, ylabel="packets")
    axs[0, 0].axvline(0, color=CORAL, lw=1)
    axs[0, 0].text(0.02, 0.92, "s/L < 0: net uplift", transform=axs[0, 0].transAxes, fontsize=8, color=CORAL, va="top")
    colour_note(axs[1, 0], "green = measured packets (402, ten campaigns); dashed = median", y=-0.3)
    plt.tight_layout(); finish("02b_univariate")


def fig_correlations(fc_ok, cols, names):
    """Spearman rank correlations between inputs and the target (teal negative, coral positive)."""
    C = fc_ok[cols].corr("spearman")
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(C.values, cmap=CMAP_SIGNED, norm=TwoSlopeNorm(0, -1, 1))
    ax.grid(False)
    lab = [names.get(c, c) for c in cols]
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(lab, rotation=45, ha="right")
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(lab)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{C.iloc[i, j]:+.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(C.iloc[i, j]) > 0.6 else INK)
    plt.colorbar(im, ax=ax, fraction=0.046, label="Spearman ρ (teal −, coral +)")
    ax.set_title("Rank correlations, all campaigns pooled")
    plt.tight_layout(); finish("03b_correlations")


def fig_density_deep_dive(fc_ok):
    """Does denser sand settle less? Pooled view (confounded by campaign) vs the one clean comparison inside a campaign."""
    d = fc_ok.assign(rate=fc_ok["sL"] / np.sqrt(fc_ok["th_cum"]))
    sty = campaign_styles(sorted(d["series"].unique()))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
    for s, g in d.groupby("series"):
        axs[0].scatter(g["Dr"], g["rate"], s=16, alpha=0.75, label=s, **sty[s])
    rho = d[["Dr", "rate"]].corr("spearman").iloc[0, 1]
    axs[0].set(xlabel="relative density Dr [%]", ylabel="settlement per √rotation, s/L / √θ_cum",
               title=f"Pooled: ρ = {rho:+.2f}, but each campaign sits apart")
    axs[0].legend(fontsize=6.5, ncol=2)
    p = d[d["series"] == "P2011SQF"]
    for (q, dr), g in p.groupby(["q", "Dr"]):
        col = {45.0: GREENS[3], 65.0: GREENS[1], 93.0: GREENS[0]}.get(dr, GREENS[2])
        axs[1].scatter(g["th_cum"], g["sL"], s=18, alpha=0.8, color=col, marker="o" if q > 30 else "^",
                       label=f"Dr = {dr:.0f} %, q = {q:.1f} kPa (n = {len(g)})")
    axs[1].set(xscale="log", xlabel="cumulative rotation θ_cum [rad]", ylabel="s/L [% of L]",
               title="Inside P2011SQF: same sand, three densities, two loads")
    axs[1].legend(fontsize=7.5)
    for a in axs:
        gridxy(a)
    colour_note(axs[1], "green = measured (darker = denser); triangles = the lighter load", y=-0.2)
    plt.tight_layout(); finish("03c_density_deep_dive")


# ======================================================================================
# 9. Extension (notebook 03): validation design, Bayesian neural network, four-model comparison, seeds, plausibility
# ======================================================================================
EXT_TEST_COLORS = {"known campaign": BLUES[3], "unseen campaign": BLUES[1], "earthquake (FoRDy)": BLUES[0]}
EXT_MODEL_COLORS = {"Linear baseline": GREYS[3], "XGBoost": MODEL_LIGHT, "BNN-HMC": MODEL, "Campaign model": BLUES[6]}


def fig_ext_folds(splits, leaky, fc, example_fold=0, example_campaign="MAHS-1"):
    """Top: packets held out in each fold for three ways of splitting. Bottom: one fold of each grouped split, seen in the data."""
    order = np.lexsort((fc["event"].to_numpy(), fc["series"].to_numpy()))
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    series = fc["series"].to_numpy()[order]
    edges = np.r_[0, np.where(series[1:] != series[:-1])[0] + 1, len(series)]
    cmap = mpl.colors.ListedColormap(["#DDF0E0", GREENS[0]])
    panels = [("(a) random 5-fold (leaky)", leaky), ("(b) known campaign: whole tests held out", splits["known campaign"]),
              ("(c) unseen campaign: one campaign per fold", splits["unseen campaign"])]
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.3, 1], hspace=0.36, wspace=0.9, left=0.2, right=0.98, top=0.95, bottom=0.1)
    for i, (title, sp) in enumerate(panels):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        M_ = np.zeros((len(series), len(sp)))
        for k, (_, te) in enumerate(sp):
            M_[rank[te], k] = 1
        ax.imshow(M_, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
        ax.grid(False)
        for e in edges[1:-1]:
            ax.axhline(e - 0.5, color="white", lw=1.0)
        ax.set_xticks(range(len(sp)))
        ax.set_xticklabels(range(1, len(sp) + 1))
        ax.set_xlabel("fold")
        ax.set_title(title, fontsize=9.5)
        ax.set_yticks([])
        if i == 0:                                      # campaign names; short campaigns are staggered to stay legible
            small = 0
            for a, b in zip(edges[:-1], edges[1:]):
                small = small + 1 if b - a < 25 else 0
                ax.text(-0.03 - 0.36 * (small % 2 == 0 and small > 0), (a + b) / 2 - 0.5, f"{series[a]} ({b - a})",
                        transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=MUTED)
    te_known = splits["known campaign"][example_fold][1]
    te_unseen = np.where(fc["series"].to_numpy() == example_campaign)[0]
    th, sL = fc["th_cum"].to_numpy(), fc["sL"].to_numpy()
    for j, (title, te) in enumerate([(f"(d) known campaign, fold {example_fold + 1}: held-out tests inside the training cloud", te_known),
                                     (f"(e) unseen campaign, {example_campaign} held out", te_unseen)]):
        ax = fig.add_subplot(gs[1, 3 * j:3 * j + 3])
        m = np.zeros(len(fc), bool)
        m[te] = True
        ax.scatter(th[~m], sL[~m], s=13, color="#B9DFC0", label=f"training packets ({(~m).sum()})")
        ax.scatter(th[m], sL[m], s=17, color=GREENS[0], label=f"held-out packets ({m.sum()})")
        ax.set(xscale="log", xlabel="cumulative rotation θ_cum [rad]", ylabel="residual settlement s/L [% of L]")
        ax.set_title(title, fontsize=9.5)
        ax.legend(loc="upper left", fontsize=8)
        gridxy(ax)
    fig.text(0.2, 0.02, "light green = packets used for training; dark green = packets held out for testing (all are measured data)",
             fontsize=7.5, color=MUTED)
    finish("18_validation_folds")


def fig_ext_leakage(table):
    fig, ax = plt.subplots(figsize=(8.5, 2.5))
    yy = np.arange(len(table))[::-1]
    ax.barh(yy, table["R²"], color=[CORAL, BLUES[3], BLUES[1]], height=0.6)
    for y_, v in zip(yy, table["R²"]):
        ax.text(v + 0.01, y_, f"R² = {v:.2f}", va="center", fontsize=9)
    ax.set_yticks(yy)
    ax.set_yticklabels(table.index)
    ax.set_xlim(0, 1.12)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set(xlabel="R² on held-out packets", title="Same XGBoost, three ways to split the data (coral = leaky split)")
    plt.tight_layout()
    finish("19_leakage")


def fig_ext_hmc(trace_V, trace_acc, rhat_vals, burn, target):
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    for c in range(trace_V.shape[0]):
        axs[0].plot(trace_V[c], lw=0.8, color=BLUES[c % 4], label=f"chain {c + 1}")
    axs[0].axvspan(0, burn, color=GREYS[5], alpha=0.6, lw=0, zorder=0)
    axs[0].text(burn / 2, 0.04, "burn-in", transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=MUTED)
    v_after = trace_V[:, burn // 3:]
    span = v_after.max() - v_after.min()
    axs[0].set(xlabel="iteration", ylabel="V(w) = −log posterior", title="(a) fit on all FoRCy packets: potential energy",
               ylim=(v_after.min() - 0.1 * span, v_after.max() + 0.6 * span))
    axs[0].legend(fontsize=7, ncol=4, loc="upper right")
    axs[1].plot(trace_acc, color=MODEL, lw=0.7)
    axs[1].axhline(target, color=CORAL, ls="--", lw=1)
    axs[1].axvspan(0, burn, color=GREYS[5], alpha=0.6, lw=0)
    axs[1].set(ylim=(0, 1.02), xlabel="iteration", ylabel="Metropolis acceptance (mean)", title=f"(b) acceptance (coral = target {target})")
    axs[2].hist(np.clip(rhat_vals, 1, 1.6), bins=40, color=MODEL_LIGHT, edgecolor="white")
    axs[2].axvline(1.1, color=CORAL, ls="--", lw=1)
    axs[2].set(xlabel="R̂ of predicted s/L (training rows, all fits)", ylabel="count", title="(c) do the chains agree?")
    plt.tight_layout()
    finish("20_bnn_hmc_diagnostics")


def fig_ext_bands(panels, title, name, point="mean"):
    """panels: (title, measured, predicted, lower, upper) for each test; lower/upper = 90 % band."""
    fig, axs = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.3), squeeze=False)
    lim = [-7, 28]
    for ax, (ttl, yt, yp, lo, hi) in zip(axs[0], panels):
        out = (yt < lo) | (yt > hi)
        ax.errorbar(yp, yt, xerr=[yp - lo, hi - yp], fmt="none", ecolor=MODEL_LIGHT, elinewidth=0.6, alpha=0.35, zorder=1)
        ax.scatter(yp[~out], yt[~out], s=12, color=MEASURED, zorder=2, label="measured, inside the 90 % band")
        ax.scatter(yp[out], yt[out], s=16, color=CORAL, marker="x", zorder=3, label="measured, outside")
        ax.legend(loc="upper left", fontsize=7.5)
        ax.plot(lim, lim, "--", color=GREYS[2], lw=0.9)
        ax.set(xlim=lim, ylim=lim, xlabel=f"predicted {point} s/L [% of L] (bar = 90 % band)", ylabel="measured s/L [% of L]")
        ax.set_title(ttl, fontsize=9.5)
        gridxy(ax)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    plt.tight_layout()
    finish(name)


def fig_ext_calibration(curves_by_model, levels):
    """One panel per Bayesian model: observed against promised coverage for the three tests."""
    fig, axs = plt.subplots(1, len(curves_by_model), figsize=(5.2 * len(curves_by_model), 4.3), squeeze=False)
    for ax, (model, curves) in zip(axs[0], curves_by_model.items()):
        ax.plot([0, 100], [0, 100], "--", color=GREYS[2], lw=0.9, label="perfect calibration")
        for test, obs in curves.items():
            ax.plot(levels, obs, "o-", color=EXT_TEST_COLORS[test], ms=4, label=test)
        ax.set(xlabel="promised coverage of the band [%]", ylabel="observed coverage [%]", xlim=(0, 100), ylim=(0, 100),
               title=f"{model}: does the band keep its promise?")
        ax.legend(fontsize=7.5, loc="upper left")
        gridxy(ax)
    plt.tight_layout()
    finish("22_calibration_bnn_vs_campaign")


def fig_ext_compare(table, by_campaign):
    """R² and MAE of the four models under the three tests; coverage per held-out campaign of the Bayesian models."""
    tests = list(table.index.get_level_values(0).unique())
    models = list(table.index.get_level_values(1).unique())
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    x = np.arange(len(tests))
    w = 0.8 / len(models)
    for ax, metric in [(axs[0], "R²"), (axs[1], "MAE [% of L]")]:
        for i, m in enumerate(models):
            v = np.array([table.loc[(t, m), metric] for t in tests])
            xx = x + (i - (len(models) - 1) / 2) * w
            ax.bar(xx, np.clip(v, -0.2, None), w, color=EXT_MODEL_COLORS[m], label=m)
            for a, b in zip(xx, v):
                ax.text(a, max(b, 0) + 0.02, f"{b:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace(" (", "\n(") for t in tests], fontsize=8.5)
        ax.axhline(0, color=GREYS[3], lw=0.8)
        ax.set_title(f"{metric} ({'higher' if metric == 'R²' else 'lower'} is better)")
    axs[0].set_ylim(-0.25, 1.1)
    axs[0].legend(loc="upper right", fontsize=7.5)
    bc = by_campaign
    yy = np.arange(len(bc))
    cols = [c for c in bc.columns if c in EXT_MODEL_COLORS]
    for i, m in enumerate(cols):
        axs[2].barh(yy + (0.2 if i == 0 else -0.2), 100 * bc[m], 0.4, color=EXT_MODEL_COLORS[m], label=m)
    axs[2].axvline(90, color=CORAL, ls="--", lw=1.1)
    axs[2].set_yticks(yy)
    axs[2].set_yticklabels(bc.index, fontsize=8)
    axs[2].grid(axis="y", visible=False)
    axs[2].grid(axis="x", visible=True)
    axs[2].set(xlabel="measurements inside the 90 % band [%]", xlim=(0, 105), title="Unseen campaign: coverage per held-out campaign")
    axs[2].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    plt.tight_layout()
    fig.text(0.72, 0.01, "coral dashed = promised coverage (90 %)", fontsize=7.5, color=MUTED)
    finish("23_four_models")


def fig_ext_seeds(long):
    """long: columns model, test, metric, seed, value. One panel per metric, one dot per seed."""
    metrics = list(long["metric"].unique())
    tests = list(long["test"].unique())
    models = list(long["model"].unique())
    fig, axs = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.8))
    for ax, metric in zip(axs, metrics):
        for i, m in enumerate(models):
            for j, t in enumerate(tests):
                v = long[(long["metric"] == metric) & (long["model"] == m) & (long["test"] == t)]["value"].to_numpy()
                if len(v) == 0:
                    continue
                xx = j + (i - (len(models) - 1) / 2) * 0.18
                ax.plot([xx, xx], [v.min(), v.max()], color=EXT_MODEL_COLORS[m], lw=2.2, alpha=0.45)
                ax.scatter(np.full(len(v), xx), v, s=22, color=EXT_MODEL_COLORS[m], zorder=3, label=m if j == 0 else None)
        if "inside" in metric:
            ax.axhline(0.9, color=CORAL, ls="--", lw=1.0)
            ax.set_ylim(0.5, 1.0)
        ax.set_xticks(range(len(tests)))
        ax.set_xticklabels([t.replace(" (", "\n(") for t in tests], fontsize=8.5)
        ax.set_xlim(-0.5, len(tests) - 0.5)
        ax.set_title(metric)
    axs[0].legend(fontsize=7.5, loc="lower left")
    colour_note(axs[0], "one dot per seed; bar = range over the seeds; coral dashed = promised coverage", y=-0.2)
    plt.tight_layout()
    finish("24_seed_robustness")


def fig_ext_plausibility(sweeps):
    """One panel per varied input, the others at their median. sweeps: label -> (x, {model: curve or (lo, mid, hi)}, expected, xlog)."""
    styles = {"Linear baseline": dict(color=GREYS[3], ls="--", lw=1.4), "XGBoost": dict(color=MODEL_LIGHT, lw=1.8),
              "BNN-HMC": dict(color=MODEL, lw=1.8), "Campaign model": dict(color=BLUES[6], lw=1.8)}
    fig, axs = plt.subplots(1, len(sweeps), figsize=(4.1 * len(sweeps), 3.9))
    for ax, (label, (x, curves, expected, xlog)) in zip(axs, sweeps.items()):
        for name, c in curves.items():
            if isinstance(c, tuple):
                ax.fill_between(x, c[0], c[2], color=styles[name]["color"], alpha=0.13, lw=0)
                ax.plot(x, c[1], label=name, **styles[name])
            else:
                ax.plot(x, c, label=name, **styles[name])
        ax.axhline(0, color=GREYS[3], lw=0.8)
        if xlog:
            ax.set_xscale("log")
            ax.set_xticks([2, 3, 5, 10, 20])
            ax.set_xticklabels(["2", "3", "5", "10", "20"])
            ax.minorticks_off()
        ax.set(xlabel=label, title=f"expected: {expected}")
        ax.title.set_fontsize(9)
        gridxy(ax)
    axs[0].set_ylabel("predicted s/L [% of L]")
    axs[0].legend(fontsize=7.5, loc="upper left")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.01, 0.01, "lines = point prediction (median for the Bayesian models); shaded = their 90 % credible band, without "
             "observation noise; for the campaign model the band includes an unknown campaign factor", fontsize=7.5, color=MUTED)
    finish("25_plausibility")


def fig_ext_effects(change):
    fig, axs = plt.subplots(1, len(change), figsize=(4.4 * len(change), 3.3), sharey=True)
    for ax, (label, d) in zip(axs, change.items()):
        lo, hi = min(d.min(), 0), max(d.max(), 0)
        pad = 0.15 * (hi - lo)
        ax.axvspan(lo - pad, 0, color="#A8E0B0", alpha=0.35, lw=0, zorder=0)
        ax.hist(d, bins=30, color=MODEL_LIGHT, edgecolor="white", linewidth=0.3, zorder=2)
        ax.axvline(0, color=CORAL, lw=1.2, ls="--", zorder=3)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set(xlabel="mean change of s/L [% of L]", title=f"{label}\nP(physical sign) = {np.mean(d < 0):.2f}")
    axs[0].set_ylabel("posterior draws")
    plt.tight_layout()
    finish("26_bnn_effects")

"""
assumptions.py
--------------
Checks the five core assumptions of linear regression and produces
a diagnostic plot for each one.

The five assumptions
--------------------
1. Linearity          – X and Y have a straight-line relationship.
2. Independence       – Residuals are not correlated with each other.
3. Normality          – Residuals are roughly normally distributed.
4. Homoscedasticity   – Residuals have constant variance (no funnel shape).
5. No Influential     – No single observation distorts the fit badly.
   Outliers             (measured with Cook's Distance)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import statsmodels.api as sm
import warnings

warnings.filterwarnings("ignore")

# ── Colour palette ─────────────────────────────────────────────────────────────
BLUE    = "#2563EB"
RED     = "#EF4444"
GREEN   = "#10B981"
ORANGE  = "#F97316"
GREY    = "#9CA3AF"
BG      = "white"


# ── Helper: add a pass / fail badge ───────────────────────────────────────────
def _badge(ax, passed: bool) -> None:
    label  = "✔ LIKELY OK" if passed else "⚠ CHECK THIS"
    color  = GREEN if passed else ORANGE
    ax.annotate(label, xy=(0.98, 0.97), xycoords="axes fraction",
                ha="right", va="top", fontsize=9, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.9))


# ══════════════════════════════════════════════════════════════════════════════
# 1. LINEARITY
# ══════════════════════════════════════════════════════════════════════════════
def check_linearity(x: np.ndarray, y: np.ndarray, results,
                    save_path: str = None) -> None:
    """
    Assumption 1 – Linearity
    -------------------------
    Plot the raw data with the fitted line.
    If the points cluster closely around the line (no curve), the
    linearity assumption is satisfied.

    What to look for:
      ✔ Points scattered randomly around the line → OK
      ✗ Points follow a curve (U-shape, S-shape) → assumption violated
    """
    x_range = np.linspace(x.min(), x.max(), 200)
    X_range = sm.add_constant(x_range)
    y_hat   = results.predict(X_range)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(BG)

    ax.scatter(x, y, color=ORANGE, edgecolors="white", s=60, zorder=3, label="Data")
    ax.plot(x_range, y_hat, color=BLUE, linewidth=2, label="Fitted line")

    # Lowess smoother — if it hugs the line, linearity is fine
    lowess = sm.nonparametric.lowess(y, x, frac=0.6)
    ax.plot(lowess[:, 0], lowess[:, 1], color=RED,
            linewidth=1.5, linestyle="--", label="Smooth trend (LOWESS)")

    ax.set_title("Assumption 1: Linearity", fontsize=13, fontweight="bold")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Simple heuristic: correlation between x and residuals should be near 0
    resid = results.resid
    corr  = np.corrcoef(x, resid)[0, 1]
    _badge(ax, abs(corr) < 0.15)

    ax.annotate(
        "The dashed red LOWESS curve should follow the blue line.\n"
        "A curve or U-shape means the relationship is not linear.",
        xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8, color=GREY)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✔ Saved: {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 2. INDEPENDENCE
# ══════════════════════════════════════════════════════════════════════════════
def check_independence(results, save_path: str = None) -> None:
    """
    Assumption 2 – Independence
    ----------------------------
    Plot residuals in the order they were collected.
    If there is a pattern (oscillation, trend) the residuals are
    autocorrelated, violating independence.

    What to look for:
      ✔ Random scatter around zero → OK
      ✗ Zigzag or drift pattern → autocorrelation present
    """
    resid = results.resid
    n     = len(resid)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(BG)

    ax.plot(range(1, n + 1), resid, color=BLUE,
            marker="o", markersize=4, linewidth=1, label="Residuals")
    ax.axhline(0, color=RED, linewidth=1.5, linestyle="--", label="Zero line")

    ax.set_title("Assumption 2: Independence", fontsize=13, fontweight="bold")
    ax.set_xlabel("Observation order")
    ax.set_ylabel("Residual")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Durbin-Watson statistic (≈2 means no autocorrelation)
    from statsmodels.stats.stattools import durbin_watson
    dw = durbin_watson(resid)
    ok = 1.5 < dw < 2.5
    _badge(ax, ok)

    ax.annotate(
        f"Durbin-Watson = {dw:.3f}  (ideal ≈ 2.0; range 1.5–2.5 is acceptable)\n"
        "Look for random scatter — no wave or trend patterns.",
        xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8, color=GREY)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✔ Saved: {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 3. NORMALITY
# ══════════════════════════════════════════════════════════════════════════════
def check_normality(results, save_path: str = None) -> None:
    """
    Assumption 3 – Normality of Residuals
    ---------------------------------------
    Two plots side by side:
      • Q-Q plot   : residual quantiles vs. theoretical normal quantiles.
                     Points on the diagonal line → residuals are normal.
      • Histogram  : distribution of residuals with a normal curve overlaid.

    What to look for:
      ✔ Q-Q points close to the diagonal → OK
      ✗ S-curve or heavy tails → non-normal residuals
    """
    resid = results.resid

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Assumption 3: Normality of Residuals",
                 fontsize=13, fontweight="bold")

    # ── Q-Q plot ──────────────────────────────────────────────────────────────
    (osm, osr), (slope, intercept, r) = stats.probplot(resid, dist="norm")

    ax1.scatter(osm, osr, color=ORANGE, edgecolors="white", s=40, zorder=3)
    ax1.plot(osm, slope * np.array(osm) + intercept,
             color=BLUE, linewidth=2, label="Reference line")

    ax1.set_title("Q-Q Plot")
    ax1.set_xlabel("Theoretical quantiles")
    ax1.set_ylabel("Sample quantiles")
    ax1.legend(fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)

    ax1.annotate(
        "Points should follow the blue line.\n"
        "Tails curling away = heavy tails / skew.",
        xy=(0.03, 0.04), xycoords="axes fraction", fontsize=8, color=GREY)

    # ── Histogram ─────────────────────────────────────────────────────────────
    ax2.hist(resid, bins=10, color=BLUE, edgecolor="white",
             alpha=0.75, density=True, label="Residuals")

    # Overlay normal curve
    mu, sigma = resid.mean(), resid.std()
    x_curve   = np.linspace(resid.min(), resid.max(), 200)
    ax2.plot(x_curve, stats.norm.pdf(x_curve, mu, sigma),
             color=RED, linewidth=2, label="Normal curve")

    ax2.set_title("Histogram of Residuals")
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)

    # Shapiro-Wilk test
    stat, p = stats.shapiro(resid)
    ok = p > 0.05
    _badge(ax1, ok)

    ax2.annotate(
        f"Shapiro-Wilk p = {p:.4f}\n"
        "(p > 0.05 suggests normality is plausible)",
        xy=(0.03, 0.04), xycoords="axes fraction", fontsize=8, color=GREY)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✔ Saved: {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 4. HOMOSCEDASTICITY
# ══════════════════════════════════════════════════════════════════════════════
def check_homoscedasticity(results, save_path: str = None) -> None:
    """
    Assumption 4 – Homoscedasticity (Equal Variance)
    --------------------------------------------------
    Plot residuals against fitted values.
    The spread of residuals should stay roughly constant across all
    fitted values (no funnel / fan shape).

    What to look for:
      ✔ Horizontal band of constant width → OK
      ✗ Funnel/fan expanding left-to-right → heteroscedasticity
    """
    fitted = results.fittedvalues
    resid  = results.resid

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(BG)

    ax.scatter(fitted, resid, color=BLUE, edgecolors="white", s=55, zorder=3)
    ax.axhline(0, color=RED, linewidth=1.5, linestyle="--")

    # Lowess smoother on residuals — should be flat
    lowess = sm.nonparametric.lowess(resid, fitted, frac=0.6)
    ax.plot(lowess[:, 0], lowess[:, 1], color=ORANGE,
            linewidth=2, linestyle="--", label="Smooth trend")

    ax.set_title("Assumption 4: Homoscedasticity\n(Residuals vs. Fitted values)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Fitted values (ŷ)")
    ax.set_ylabel("Residuals")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Breusch-Pagan test
    from statsmodels.stats.diagnostic import het_breuschpagan
    bp_test = het_breuschpagan(resid, results.model.exog)
    p       = bp_test[1]
    ok      = p > 0.05
    _badge(ax, ok)

    ax.annotate(
        f"Breusch-Pagan p = {p:.4f}   (p > 0.05 → constant variance is plausible)\n"
        "A funnel shape in the scatter means variance is not constant.",
        xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8, color=GREY)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✔ Saved: {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 5. INFLUENTIAL OUTLIERS (Cook's Distance)
# ══════════════════════════════════════════════════════════════════════════════
def check_influential_outliers(results, save_path: str = None) -> None:
    """
    Assumption 5 – No Influential Outliers
    ----------------------------------------
    Cook's Distance measures how much the regression line would change
    if a particular observation were removed.

    Rule of thumb: Cook's D > 4/n is worth investigating.

    What to look for:
      ✔ All bars roughly the same short height → OK
      ✗ One or two bars much taller than the rest → influential points
    """
    influence  = results.get_influence()
    cooks_d, _ = influence.cooks_distance
    n          = len(cooks_d)
    threshold  = 4 / n

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(BG)

    colors = [RED if d > threshold else BLUE for d in cooks_d]
    ax.bar(range(1, n + 1), cooks_d, color=colors, edgecolor="white", width=0.6)
    ax.axhline(threshold, color=RED, linewidth=1.5, linestyle="--",
               label=f"Threshold 4/n = {threshold:.3f}")

    # Label influential points
    for i, d in enumerate(cooks_d):
        if d > threshold:
            ax.text(i + 1, d + 0.002, f"#{i+1}", ha="center",
                    fontsize=8, color=RED, fontweight="bold")

    ax.set_title("Assumption 5: No Influential Outliers\n(Cook's Distance)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Observation number")
    ax.set_ylabel("Cook's Distance")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    n_influential = (cooks_d > threshold).sum()
    ok = n_influential == 0
    _badge(ax, ok)

    ax.annotate(
        f"{n_influential} point(s) above the threshold (shown in red).\n"
        "Red bars = points that disproportionately pull the regression line.",
        xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8, color=GREY)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✔ Saved: {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# Run all checks at once
# ══════════════════════════════════════════════════════════════════════════════
def run_all_checks(x: np.ndarray, y: np.ndarray, results,
                   output_dir: str = "outputs") -> None:
    """
    Run every assumption check and save all plots to output_dir.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  RUNNING ALL ASSUMPTION CHECKS")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    checks = [
        ("1. Linearity",         check_linearity,          f"{output_dir}/1_linearity.png"),
        ("2. Independence",      check_independence,        f"{output_dir}/2_independence.png"),
        ("3. Normality",         check_normality,           f"{output_dir}/3_normality.png"),
        ("4. Homoscedasticity",  check_homoscedasticity,    f"{output_dir}/4_homoscedasticity.png"),
        ("5. Outliers",          check_influential_outliers,f"{output_dir}/5_cooks_distance.png"),
    ]

    for label, fn, path in checks:
        print(f"  Checking {label} …")
        if label.startswith("1"):
            fn(x, y, results, save_path=path)
        elif label.startswith("2") or label.startswith("3") or \
             label.startswith("4") or label.startswith("5"):
            fn(results, save_path=path)

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  All plots saved to: {output_dir}/")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

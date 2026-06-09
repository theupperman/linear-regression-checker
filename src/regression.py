"""
regression.py
-------------
Fits a simple linear regression model and plots the regression line
with a confidence band.

Key concepts:
  - Ordinary Least Squares (OLS): finds the line that minimises the
    sum of squared residuals (vertical distances from each point to
    the line).
  - Confidence band: shows the uncertainty around the predicted line.
"""

import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats


# ── Style ──────────────────────────────────────────────────────────────────────
BLUE   = "#2563EB"
ORANGE = "#F97316"
GREY   = "#6B7280"


def fit_model(x: np.ndarray, y: np.ndarray):
    """
    Fit an OLS linear regression model.

    Parameters
    ----------
    x : 1-D array  –  predictor (independent variable)
    y : 1-D array  –  response  (dependent variable)

    Returns
    -------
    results : statsmodels RegressionResults object
    """
    X = sm.add_constant(x)          # adds the intercept column
    model = sm.OLS(y, X)
    results = model.fit()
    return results


def print_summary(results) -> None:
    """Print a student-friendly regression summary."""
    params = results.params
    pvalues = results.pvalues
    r2 = results.rsquared

    print("\n" + "=" * 50)
    print("  LINEAR REGRESSION SUMMARY")
    print("=" * 50)
    print(f"  Intercept (β₀) : {params[0]:>8.4f}   p = {pvalues[0]:.4f}")
    print(f"  Slope     (β₁) : {params[1]:>8.4f}   p = {pvalues[1]:.4f}")
    print(f"  R²             : {r2:>8.4f}")
    print(f"  Adj. R²        : {results.rsquared_adj:>8.4f}")
    print(f"  F-statistic    : {results.fvalue:>8.4f}   p = {results.f_pvalue:.4f}")
    print("=" * 50)
    print()
    print("  Interpretation:")
    print(f"  • For every 1-unit increase in X, Y increases by {params[1]:.4f} units.")
    print(f"  • R² = {r2:.4f} means the model explains {r2*100:.1f}% of the variance in Y.")

    sig = "statistically significant" if results.f_pvalue < 0.05 else "NOT statistically significant"
    print(f"  • The overall model is {sig} (α = 0.05).")
    print("=" * 50 + "\n")


def plot_regression(x: np.ndarray, y: np.ndarray, results,
                    x_label: str = "X", y_label: str = "Y",
                    save_path: str = None) -> None:
    """
    Scatter plot with the fitted regression line and 95 % confidence band.

    Parameters
    ----------
    x, y       : data arrays
    results    : fitted statsmodels model
    x_label    : label for x-axis
    y_label    : label for y-axis
    save_path  : if given, saves the figure to this path
    """
    # Prediction & confidence interval
    x_range = np.linspace(x.min(), x.max(), 200)
    X_range = sm.add_constant(x_range)
    pred = results.get_prediction(X_range)
    pred_df = pred.summary_frame(alpha=0.05)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("white")

    # Confidence band
    ax.fill_between(x_range,
                    pred_df["mean_ci_lower"],
                    pred_df["mean_ci_upper"],
                    alpha=0.15, color=BLUE, label="95% confidence band")

    # Data points
    ax.scatter(x, y, color=ORANGE, edgecolors="white",
               s=60, zorder=3, label="Data points")

    # Regression line
    ax.plot(x_range, pred_df["mean"], color=BLUE,
            linewidth=2, label=f"Regression line  (R²={results.rsquared:.3f})")

    # Equation annotation
    b0, b1 = results.params
    sign = "+" if b1 >= 0 else "−"
    eq = f"ŷ = {b0:.2f} {sign} {abs(b1):.2f}x"
    ax.annotate(eq, xy=(0.05, 0.92), xycoords="axes fraction",
                fontsize=11, color=BLUE,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=BLUE, alpha=0.8))

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title("Linear Regression", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✔ Saved: {save_path}")
    plt.show()

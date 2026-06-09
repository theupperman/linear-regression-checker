"""
main.py
-------
Entry point — runs the full linear regression analysis from the command line.

Usage
-----
  # Use built-in sample data:
  python main.py

  # Use your own CSV:
  python main.py --file data/my_data.csv --x hours --y score

  # Save plots without displaying them:
  python main.py --no-show
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

# Make sure src/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from regression  import fit_model, print_summary, plot_regression
from assumptions import run_all_checks


# ── CLI argument parser ────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Linear Regression Checker – plot regression & verify assumptions"
    )
    parser.add_argument("--file",    default="data/sample_data.csv",
                        help="Path to CSV file (default: data/sample_data.csv)")
    parser.add_argument("--x",       default=None,
                        help="Column name for the predictor (X). "
                             "Auto-detected from CSV if not given.")
    parser.add_argument("--y",       default=None,
                        help="Column name for the response (Y). "
                             "Auto-detected from CSV if not given.")
    parser.add_argument("--output",  default="outputs",
                        help="Folder to save plots (default: outputs/)")
    parser.add_argument("--no-show", action="store_true",
                        help="Save plots without opening them on screen")
    return parser.parse_args()


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_data(filepath: str, x_col: str, y_col: str):
    """Load CSV and return x, y arrays plus column names."""
    df = pd.read_csv(filepath)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        sys.exit("Error: CSV must contain at least two numeric columns.")

    # Auto-detect columns if not specified
    if x_col is None:
        x_col = numeric_cols[0]
    if y_col is None:
        y_col = numeric_cols[1]

    if x_col not in df.columns:
        sys.exit(f"Error: Column '{x_col}' not found in {filepath}.")
    if y_col not in df.columns:
        sys.exit(f"Error: Column '{y_col}' not found in {filepath}.")

    df = df[[x_col, y_col]].dropna()
    print(f"\n  Dataset : {filepath}")
    print(f"  X column: {x_col}  |  Y column: {y_col}")
    print(f"  Rows    : {len(df)}\n")

    return df[x_col].values, df[y_col].values, x_col, y_col


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Optionally suppress plot display
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # 1. Load data
    x, y, x_label, y_label = load_data(args.file, args.x, args.y)

    # 2. Fit model
    results = fit_model(x, y)

    # 3. Print summary
    print_summary(results)

    # 4. Regression plot
    os.makedirs(args.output, exist_ok=True)
    reg_path = os.path.join(args.output, "0_regression_line.png")
    plot_regression(x, y, results,
                    x_label=x_label, y_label=y_label,
                    save_path=reg_path)

    # 5. Assumption checks
    run_all_checks(x, y, results, output_dir=args.output)

    print(f"  Done! Open the '{args.output}/' folder to see all plots.\n")


if __name__ == "__main__":
    main()

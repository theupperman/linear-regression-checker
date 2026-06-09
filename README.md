# 📈 Linear Regression Checker

A beginner-friendly toolkit to **plot linear regression** and **check its assumptions** using Python.

Designed for students learning linear regression — no fluff, just clear visuals and plain-English explanations.

---

## 🗂️ Project Structure

```
linear-regression-checker/
│
├── data/
│   └── sample_data.csv          # Sample dataset to get started
│
├── src/
│   ├── regression.py            # Core regression fitting & plotting
│   └── assumptions.py           # All assumption checks (with plots)
│
├── notebooks/
│   └── walkthrough.ipynb        # Interactive Jupyter notebook tutorial
│
├── main.py                      # Run everything from the command line
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full analysis on sample data

```bash
python main.py
```

### 3. Or use your own CSV file

```bash
python main.py --file your_data.csv --x column_name_x --y column_name_y
```

### 4. Interactive notebook

```bash
jupyter notebook notebooks/walkthrough.ipynb
```

---

## 📐 The 5 Assumptions of Linear Regression

This tool checks all five classic assumptions:

| # | Assumption | Plot Used |
|---|-----------|-----------|
| 1 | **Linearity** — X and Y have a linear relationship | Scatter plot with regression line |
| 2 | **Independence** — Residuals are not autocorrelated | Residuals vs. Order plot |
| 3 | **Normality** — Residuals are normally distributed | Q-Q Plot + Histogram |
| 4 | **Homoscedasticity** — Residuals have constant variance | Residuals vs. Fitted values |
| 5 | **No Influential Outliers** — No single point dominates the fit | Cook's Distance plot |

---

## 📊 Output Plots

Running `main.py` generates these plots in the `outputs/` folder:

- `regression_line.png` — scatter plot with fitted line and confidence band
- `residuals_vs_fitted.png` — checks homoscedasticity
- `qq_plot.png` — checks normality of residuals
- `residual_histogram.png` — distribution of residuals
- `residuals_vs_order.png` — checks independence
- `cooks_distance.png` — detects influential outliers

---

## 🧪 Sample Data

The included `data/sample_data.csv` contains fictional study hours vs. exam scores.  
You can swap in any CSV with two numeric columns.

---

## 🛠️ Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- scipy
- statsmodels

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 📖 Learn More

- [StatQuest: Linear Regression](https://www.youtube.com/watch?v=nk2CQITm_eo)
- [Khan Academy: Regression](https://www.khanacademy.org/math/statistics-probability/describing-relationships-quantitative-data)
- [Penn State STAT 501 – Regression Analysis](https://online.stat.psu.edu/stat501/)


# ============================================================
# NEXI EQUITY RESEARCH
# Phase 4: Descriptive Statistics and Historical Performance
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "report" / "figures"
TABLES_DIR = ROOT / "report" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["Nexi", "FTSE_MIB", "Adyen", "Worldline"]

TRADING_DAYS = 252

COLORS = {
    "Nexi": "#17365D",
    "FTSE_MIB": "#808080",
    "Adyen": "#25875B",
    "Worldline": "#B54B4B"
}

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

# ------------------------------------------------------------
# 2. Import cleaned datasets
# ------------------------------------------------------------

prices = pd.read_csv(
    PROCESSED_DIR / "aligned_prices.csv",
    index_col="Date",
    parse_dates=True
)

log_returns = pd.read_csv(
    PROCESSED_DIR / "aligned_log_returns.csv",
    index_col="Date",
    parse_dates=True
)

simple_returns = pd.read_csv(
    PROCESSED_DIR / "aligned_simple_returns.csv",
    index_col="Date",
    parse_dates=True
)

nexi = pd.read_csv(
    PROCESSED_DIR / "Nexi_clean.csv",
    index_col="Date",
    parse_dates=True
)

# ------------------------------------------------------------
# 3. Sample period
# ------------------------------------------------------------

years = (
    prices.index[-1] - prices.index[0]
).days / 365.25

print("\nSAMPLE INFORMATION")
print("Start:", prices.index.min().date())
print("End:", prices.index.max().date())
print("Years:", round(years, 4))
print("Price observations:", len(prices))
print("Return observations:", len(log_returns))

# ------------------------------------------------------------
# 4. Descriptive statistics
# ------------------------------------------------------------

results = []

for asset in ASSETS:

    r = log_returns[asset]
    s = simple_returns[asset]
    p = prices[asset]

    cumulative_return = p.iloc[-1] / p.iloc[0] - 1

    cagr = (
        p.iloc[-1] / p.iloc[0]
    ) ** (1 / years) - 1

    drawdown = p / p.cummax() - 1

    results.append({
        "Asset": asset,
        "Observations": len(r),
        "Mean_Daily_Pct": r.mean() * 100,
        "Median_Daily_Pct": r.median() * 100,
        "Daily_Volatility_Pct": r.std() * 100,
        "Annual_Volatility_Pct":
            r.std() * np.sqrt(TRADING_DAYS) * 100,
        "Cumulative_Return_Pct":
            cumulative_return * 100,
        "CAGR_Pct": cagr * 100,
        "Minimum_Log_Return_Pct": r.min() * 100,
        "Maximum_Log_Return_Pct": r.max() * 100,
        "Skewness": r.skew(),
        "Excess_Kurtosis": r.kurt(),
        "Max_Drawdown_Pct": drawdown.min() * 100,
        "Positive_Returns_Pct": (s > 0).mean() * 100
    })

statistics = pd.DataFrame(results)

print("\nDESCRIPTIVE STATISTICS")
print(statistics.round(4).to_string(index=False))

statistics.to_csv(
    PROCESSED_DIR / "descriptive_statistics.csv",
    index=False
)

# ------------------------------------------------------------
# 5. Correlation matrix
# ------------------------------------------------------------

correlation = log_returns.corr()

print("\nRETURN CORRELATION MATRIX")
print(correlation.round(4))

correlation.to_csv(
    PROCESSED_DIR / "correlation_matrix.csv"
)

# ------------------------------------------------------------
# 6. Export LaTeX tables
# ------------------------------------------------------------

performance_table = statistics[[
    "Asset",
    "Cumulative_Return_Pct",
    "CAGR_Pct",
    "Annual_Volatility_Pct",
    "Max_Drawdown_Pct"
]].copy()

performance_table.columns = [
    "Asset",
    "Total Return (%)",
    "CAGR (%)",
    "Volatility (%)",
    "Max DD (%)"
]

performance_table.to_latex(
    TABLES_DIR / "historical_performance.tex",
    index=False,
    float_format="%.2f",
    escape=True
)

distribution_table = statistics[[
    "Asset",
    "Mean_Daily_Pct",
    "Daily_Volatility_Pct",
    "Skewness",
    "Excess_Kurtosis"
]].copy()

distribution_table.columns = [
    "Asset",
    "Mean (%)",
    "Std. Dev. (%)",
    "Skewness",
    "Excess Kurtosis"
]

distribution_table.to_latex(
    TABLES_DIR / "descriptive_statistics.tex",
    index=False,
    float_format="%.4f",
    escape=True
)

correlation.to_latex(
    TABLES_DIR / "correlation_matrix.tex",
    float_format="%.4f",
    escape=True
)

# ------------------------------------------------------------
# 7. Figure 1: Nexi historical share price
# ------------------------------------------------------------

fig, ax = plt.subplots()

ax.plot(
    nexi.index,
    nexi["Close"],
    color=COLORS["Nexi"],
    linewidth=1.5
)

ax.set_title("Nexi: Historical Share Price")
ax.set_ylabel("Share Price (EUR)")
ax.set_xlabel("Year")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "01_nexi_historical_price.png",
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 8. Figure 2: Normalized historical performance
# ------------------------------------------------------------

normalized = prices.div(prices.iloc[0]) * 100

fig, ax = plt.subplots()

for asset in ASSETS:

    ax.plot(
        normalized.index,
        normalized[asset],
        label=asset.replace("_", " "),
        color=COLORS[asset],
        linewidth=1.8 if asset == "Nexi" else 1.2
    )

ax.axhline(100, color="black", linestyle="--", alpha=0.4)

ax.set_title("Historical Performance: Base 100")
ax.set_ylabel("Normalized Value")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "02_normalized_performance.png",
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 9. Figure 3: Nexi daily logarithmic returns
# ------------------------------------------------------------

fig, ax = plt.subplots()

ax.plot(
    nexi.index,
    nexi["Log_Return"] * 100,
    color=COLORS["Nexi"],
    linewidth=0.6
)

ax.axhline(0, color="black", linewidth=0.7)

ax.set_title("Nexi: Daily Logarithmic Returns")
ax.set_ylabel("Log Return (%)")
ax.set_xlabel("Year")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "03_nexi_daily_returns.png",
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 10. Figure 4: Return distribution
# ------------------------------------------------------------

fig, ax = plt.subplots()

ax.hist(
    nexi["Log_Return"].dropna() * 100,
    bins=70,
    density=True,
    color=COLORS["Nexi"],
    alpha=0.8,
    edgecolor="white"
)

ax.set_title("Nexi: Distribution of Daily Returns")
ax.set_xlabel("Log Return (%)")
ax.set_ylabel("Probability Density")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "04_nexi_return_distribution.png",
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 11. Figure 5: Historical drawdowns
# ------------------------------------------------------------

drawdowns = prices.div(prices.cummax()) - 1

fig, ax = plt.subplots()

for asset in ASSETS:

    ax.plot(
        drawdowns.index,
        drawdowns[asset] * 100,
        label=asset.replace("_", " "),
        color=COLORS[asset],
        linewidth=1.5
    )

ax.set_title("Historical Drawdowns")
ax.set_ylabel("Drawdown (%)")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "05_historical_drawdowns.png",
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 12. Figure 6: Rolling annualized volatility
# ------------------------------------------------------------

rolling_volatility = (
    log_returns.rolling(63).std()
    * np.sqrt(TRADING_DAYS)
    * 100
)

fig, ax = plt.subplots()

for asset in ASSETS:

    ax.plot(
        rolling_volatility.index,
        rolling_volatility[asset],
        label=asset.replace("_", " "),
        color=COLORS[asset],
        linewidth=1.5
    )

ax.set_title("63-Observation Rolling Annualized Volatility")
ax.set_ylabel("Annualized Volatility (%)")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "06_rolling_volatility.png",
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 13. Export additional datasets
# ------------------------------------------------------------

normalized.to_csv(
    PROCESSED_DIR / "normalized_performance.csv"
)

drawdowns.to_csv(
    PROCESSED_DIR / "historical_drawdowns.csv"
)

rolling_volatility.to_csv(
    PROCESSED_DIR / "rolling_volatility.csv"
)

print("\nSix figures successfully generated.")
print("Three LaTeX tables successfully generated.")
print("Descriptive analysis completed.")

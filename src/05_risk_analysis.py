
# ============================================================
# NEXI EQUITY RESEARCH
# Phase 5: Quantitative Risk Analysis
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "report" / "figures"
TABLES_DIR = ROOT / "report" / "tables"

TRADING_DAYS = 252
RISK_FREE_RATE = 0.00
ROLLING_WINDOW = 252

ASSETS = ["Nexi", "FTSE_MIB", "Adyen", "Worldline"]

plt.style.use("seaborn-v0_8-whitegrid")

# ------------------------------------------------------------
# 2. Import data
# ------------------------------------------------------------

prices = pd.read_csv(
    PROCESSED_DIR / "aligned_prices.csv",
    index_col="Date",
    parse_dates=True
)

returns = pd.read_csv(
    PROCESSED_DIR / "aligned_simple_returns.csv",
    index_col="Date",
    parse_dates=True
)

benchmark = returns["FTSE_MIB"]

years = (
    prices.index[-1] - prices.index[0]
).days / 365.25

daily_rf = (
    (1 + RISK_FREE_RATE) ** (1 / TRADING_DAYS)
    - 1
)

results = []

# ------------------------------------------------------------
# 3. Risk and performance measures
# ------------------------------------------------------------

for asset in ASSETS:

    r = returns[asset]
    excess = r - daily_rf
    market_excess = benchmark - daily_rf

    # Annualized return and volatility
    annual_return = r.mean() * TRADING_DAYS

    annual_volatility = (
        r.std() * np.sqrt(TRADING_DAYS)
    )

    # Sharpe ratio
    sharpe = (
        excess.mean() / r.std()
        * np.sqrt(TRADING_DAYS)
    )

    # Sortino ratio
    downside_deviation = np.sqrt(
        np.mean(np.minimum(excess, 0) ** 2)
    )

    sortino = (
        excess.mean() / downside_deviation
        * np.sqrt(TRADING_DAYS)
    )

    # Maximum drawdown
    p = prices[asset]

    drawdown = p / p.cummax() - 1
    max_drawdown = drawdown.min()

    # CAGR and Calmar ratio
    cagr = (
        p.iloc[-1] / p.iloc[0]
    ) ** (1 / years) - 1

    calmar = cagr / abs(max_drawdown)

    # Market beta
    beta = (
        excess.cov(market_excess)
        / market_excess.var()
    )

    # Regression alpha
    alpha_daily = (
        excess.mean()
        - beta * market_excess.mean()
    )

    alpha_annual = alpha_daily * TRADING_DAYS

    # R-squared
    r_squared = r.corr(benchmark) ** 2

    # Historical VaR
    q05 = r.quantile(0.05)
    q01 = r.quantile(0.01)

    var95 = -q05
    var99 = -q01

    # Historical Expected Shortfall
    es95 = -r[r <= q05].mean()
    es99 = -r[r <= q01].mean()

    # Benchmark-relative performance
    active_returns = r - benchmark

    tracking_error = (
        active_returns.std()
        * np.sqrt(TRADING_DAYS)
    )

    if tracking_error > 0:

        information_ratio = (
            active_returns.mean() * TRADING_DAYS
            / tracking_error
        )

    else:

        information_ratio = np.nan

    results.append({
        "Asset": asset,
        "Annual_Mean_Return_Pct":
            annual_return * 100,
        "Annual_Volatility_Pct":
            annual_volatility * 100,
        "Sharpe_Ratio": sharpe,
        "Sortino_Ratio": sortino,
        "Calmar_Ratio": calmar,
        "Beta": beta,
        "Annual_Alpha_Pct":
            alpha_annual * 100,
        "R_Squared": r_squared,
        "VaR_95_Pct": var95 * 100,
        "VaR_99_Pct": var99 * 100,
        "ES_95_Pct": es95 * 100,
        "ES_99_Pct": es99 * 100,
        "Tracking_Error_Pct":
            tracking_error * 100,
        "Information_Ratio":
            information_ratio
    })

risk = pd.DataFrame(results)

print("\nQUANTITATIVE RISK ANALYSIS")
print(risk.round(4).to_string(index=False))

risk.to_csv(
    PROCESSED_DIR / "risk_statistics.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Rolling market beta
# ------------------------------------------------------------

rolling_beta = (
    returns["Nexi"]
    .rolling(ROLLING_WINDOW)
    .cov(benchmark)
    / benchmark.rolling(ROLLING_WINDOW).var()
)

rolling_beta.name = "Nexi_Rolling_Beta"

rolling_beta.to_csv(
    PROCESSED_DIR / "nexi_rolling_beta.csv"
)

print("\nNEXI ROLLING BETA")
print(rolling_beta.dropna().describe().round(4))

print("\nLatest rolling beta:")
print(round(rolling_beta.dropna().iloc[-1], 4))

# ------------------------------------------------------------
# 5. Figure: Rolling market beta
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    rolling_beta.index,
    rolling_beta,
    color="#17365D",
    linewidth=1.5
)

ax.axhline(
    1,
    color="black",
    linestyle="--",
    label="Market Beta = 1"
)

ax.set_title("Nexi: 252-Observation Rolling Market Beta")
ax.set_ylabel("Beta")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "07_nexi_rolling_beta.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 6. Figure: Risk-return comparison
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for _, row in risk.iterrows():

    x = row["Annual_Volatility_Pct"]
    y = row["Annual_Mean_Return_Pct"]

    ax.scatter(
        x,
        y,
        s=100,
        color="#17365D"
    )

    ax.annotate(
        row["Asset"],
        (x, y),
        xytext=(8, 8),
        textcoords="offset points"
    )

ax.axhline(0, color="black", linewidth=0.8)

ax.set_title("Historical Risk-Return Comparison")
ax.set_xlabel("Annualized Volatility (%)")
ax.set_ylabel("Annualized Arithmetic Return (%)")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "08_risk_return_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 7. Figure: VaR and Expected Shortfall
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(ASSETS))
width = 0.20

metrics = [
    "VaR_95_Pct",
    "VaR_99_Pct",
    "ES_95_Pct",
    "ES_99_Pct"
]

labels = [
    "VaR 95%",
    "VaR 99%",
    "ES 95%",
    "ES 99%"
]

for i, metric in enumerate(metrics):

    ax.bar(
        x + (i - 1.5) * width,
        risk[metric],
        width,
        label=labels[i]
    )

ax.set_xticks(x)
ax.set_xticklabels(ASSETS)
ax.set_ylabel("Estimated Loss (%)")
ax.set_title("Historical Downside Risk")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "09_var_expected_shortfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------------------
# 8. Export LaTeX tables
# ------------------------------------------------------------

risk[[
    "Asset",
    "Sharpe_Ratio",
    "Sortino_Ratio",
    "Calmar_Ratio",
    "Beta",
    "R_Squared"
]].to_latex(
    TABLES_DIR / "risk_adjusted_performance.tex",
    index=False,
    float_format="%.3f",
    escape=True
)

risk[[
    "Asset",
    "VaR_95_Pct",
    "VaR_99_Pct",
    "ES_95_Pct",
    "ES_99_Pct"
]].to_latex(
    TABLES_DIR / "downside_risk.tex",
    index=False,
    float_format="%.3f",
    escape=True
)

risk[[
    "Asset",
    "Beta",
    "Annual_Alpha_Pct",
    "Tracking_Error_Pct",
    "Information_Ratio"
]].to_latex(
    TABLES_DIR / "benchmark_analysis.tex",
    index=False,
    float_format="%.3f",
    escape=True
)

print("\nThree risk figures generated.")
print("Three risk tables generated.")
print("Quantitative risk analysis completed.")

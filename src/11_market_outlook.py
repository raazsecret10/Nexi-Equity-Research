
# ============================================================
# NEXI EQUITY RESEARCH
# 11 - MARKET OUTLOOK AND TRADING SCENARIOS
# ============================================================

from pathlib import Path
import contextlib
import io
import runpy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11
})


# ============================================================
# 2. LOAD HISTORICAL DATA
# ============================================================

df = pd.read_csv(
    DATA / "Nexi_clean.csv",
    parse_dates=["Date"]
)

df = df.sort_values("Date").set_index("Date")

assert df.index.is_unique
assert (df["Adj Close"] > 0).all()

factor = df["Adj Close"] / df["Close"]

df["Adjusted_Open"] = df["Open"] * factor
df["Adjusted_High"] = df["High"] * factor
df["Adjusted_Low"] = df["Low"] * factor

price = df["Adj Close"]
volume = df["Volume"]

returns = price.pct_change()

latest_date = df.index[-1]
current_price = price.iloc[-1]

print("\nNEXI MARKET OUTLOOK")
print("=" * 70)
print("Analysis date:", latest_date.date())
print("Latest adjusted close:", round(current_price, 4))
print("Observations:", len(df))


# ============================================================
# 3. WILDER SMOOTHING
# ============================================================

def wilder(series, period):

    result = pd.Series(
        np.nan,
        index=series.index,
        dtype=float
    )

    valid = series.dropna()

    if len(valid) < period:
        return result

    first_date = valid.index[period - 1]

    previous = valid.iloc[:period].mean()

    result.loc[first_date] = previous

    for date, value in valid.iloc[period:].items():

        previous = (
            previous * (period - 1) + value
        ) / period

        result.loc[date] = previous

    return result


# ============================================================
# 4. TREND INDICATORS
# ============================================================

for period in [20, 50, 200]:

    df[f"SMA_{period}"] = (
        price.rolling(period).mean()
    )

df["EMA_12"] = price.ewm(
    span=12,
    adjust=False
).mean()

df["EMA_26"] = price.ewm(
    span=26,
    adjust=False
).mean()

df["MACD"] = (
    df["EMA_12"] - df["EMA_26"]
)

df["MACD_Signal"] = df["MACD"].ewm(
    span=9,
    adjust=False
).mean()

df["MACD_Histogram"] = (
    df["MACD"] - df["MACD_Signal"]
)


# ============================================================
# 5. MOMENTUM INDICATORS
# ============================================================

delta = price.diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

average_gain = wilder(gain, 14)
average_loss = wilder(loss, 14)

total = average_gain + average_loss

df["RSI_14"] = (
    100 * average_gain
    / total.replace(0, np.nan)
)

df.loc[total == 0, "RSI_14"] = 50

df["ROC_10"] = (
    price.pct_change(10) * 100
)

df["ROC_20"] = (
    price.pct_change(20) * 100
)


# ============================================================
# 6. ATR AND ADX
# ============================================================

high = df["Adjusted_High"]
low = df["Adjusted_Low"]

previous_close = price.shift(1)

true_range = pd.concat([
    high - low,
    (high - previous_close).abs(),
    (low - previous_close).abs()
], axis=1).max(axis=1)

df["ATR_14"] = wilder(true_range, 14)

df["ATR_Pct"] = (
    df["ATR_14"] / price * 100
)

up_move = high.diff()
down_move = -low.diff()

plus_dm = pd.Series(
    np.where(
        (up_move > down_move)
        & (up_move > 0),
        up_move,
        0.0
    ),
    index=df.index
)

minus_dm = pd.Series(
    np.where(
        (down_move > up_move)
        & (down_move > 0),
        down_move,
        0.0
    ),
    index=df.index
)

df["Plus_DI"] = (
    100 * wilder(plus_dm, 14)
    / df["ATR_14"]
)

df["Minus_DI"] = (
    100 * wilder(minus_dm, 14)
    / df["ATR_14"]
)

di_sum = (
    df["Plus_DI"] + df["Minus_DI"]
)

dx = (
    100
    * (df["Plus_DI"] - df["Minus_DI"]).abs()
    / di_sum.replace(0, np.nan)
)

df["ADX_14"] = wilder(dx, 14)


# ============================================================
# 7. BOLLINGER BANDS
# ============================================================

df["BB_Middle"] = price.rolling(20).mean()

rolling_std = price.rolling(20).std(ddof=0)

df["BB_Upper"] = (
    df["BB_Middle"] + 2 * rolling_std
)

df["BB_Lower"] = (
    df["BB_Middle"] - 2 * rolling_std
)

df["BB_Percent_B"] = (
    (price - df["BB_Lower"])
    / (df["BB_Upper"] - df["BB_Lower"])
      .replace(0, np.nan)
)


# ============================================================
# 8. VOLUME AND LIQUIDITY
# ============================================================

df["ADV_20"] = volume.rolling(20).mean()
df["ADV_252"] = volume.rolling(252).mean()

df["RVOL_20"] = (
    volume
    / df["ADV_20"].shift(1)
      .replace(0, np.nan)
)

df["Turnover_EUR"] = (
    df["Close"] * volume
)

df["Turnover_20"] = (
    df["Turnover_EUR"].rolling(20).mean()
)

df["Turnover_252"] = (
    df["Turnover_EUR"].rolling(252).mean()
)

df["Amihud"] = (
    returns.abs()
    / df["Turnover_EUR"].replace(0, np.nan)
    * 1_000_000
)

df["Amihud_20"] = (
    df["Amihud"].rolling(20).mean()
)

df["Amihud_252"] = (
    df["Amihud"].rolling(252).mean()
)

typical_price = (
    high + low + price
) / 3

money_flow = typical_price * volume

positive_flow = money_flow.where(
    typical_price.diff() > 0,
    0
)

negative_flow = money_flow.where(
    typical_price.diff() < 0,
    0
)

positive_sum = positive_flow.rolling(14).sum()
negative_sum = negative_flow.rolling(14).sum()

df["MFI_14"] = (
    100 * positive_sum
    / (positive_sum + negative_sum)
      .replace(0, np.nan)
)


# ============================================================
# 9. ANCHORED VWAP PROXIES
# ============================================================

annual = df.tail(252)

annual_high_date = annual[
    "Adjusted_High"
].idxmax()

annual_low_date = annual[
    "Adjusted_Low"
].idxmin()

month_start = df.index[
    df.index.to_period("M")
    == latest_date.to_period("M")
][0]

year_start = df.index[
    df.index.year == latest_date.year
][0]


def anchored_vwap(anchor):

    tp = typical_price.loc[anchor:]
    vol = volume.loc[anchor:]

    return (
        (tp * vol).sum()
        / vol.sum()
    )


avwap_month = anchored_vwap(month_start)
avwap_year = anchored_vwap(year_start)
avwap_high = anchored_vwap(annual_high_date)
avwap_low = anchored_vwap(annual_low_date)


# ============================================================
# 10. PRICE LEVELS
# ============================================================

high_20 = high.tail(20).max()
low_20 = low.tail(20).min()

high_50 = high.tail(50).max()
low_50 = low.tail(50).min()

high_252 = high.tail(252).max()
low_252 = low.tail(252).min()

range_position = (
    (current_price - low_252)
    / (high_252 - low_252)
    * 100
)

# Load support and resistance levels
# previously identified in Step 07.

levels_file = DATA / "nexi_key_price_levels.csv"

previous_levels = pd.read_csv(levels_file)

print("\nPREVIOUS SUPPORT AND RESISTANCE LEVELS")
print("=" * 70)
print(previous_levels.to_string(index=False))

# Reference levels selected from Step 07.
# These are specific to the December 2026 snapshot.
# Update these values if the underlying data changes.

immediate_support = 4.439
major_support = 4.057

fib_236 = high_252 - (
    0.236 * (high_252 - low_252)
)

breakout_level = high_20


# ============================================================
# 11. RELATIVE STRENGTH RESULTS
# ============================================================

excess = pd.read_csv(
    DATA / "nexi_excess_returns.csv",
    index_col=0
)

relative_momentum = pd.read_csv(
    DATA / "nexi_relative_momentum_summary.csv"
)

benchmark_excess_6m = excess.loc[
    "FTSE_MIB", "6M"
]

benchmark_excess_1y = excess.loc[
    "FTSE_MIB", "1Y"
]

peer_excess_1m = excess.loc[
    "Peer_Basket", "1M"
]

peer_excess_1y = excess.loc[
    "Peer_Basket", "1Y"
]


# ============================================================
# 12. CONSOLIDATED TECHNICAL DASHBOARD
# ============================================================

latest = df.iloc[-1]

dashboard_rows = []


def add_indicator(
    category,
    indicator,
    value,
    interpretation
):

    dashboard_rows.append({
        "Category": category,
        "Indicator": indicator,
        "Value": value,
        "Interpretation": interpretation
    })


for period in [20, 50, 200]:

    sma = latest[f"SMA_{period}"]

    add_indicator(
        "Trend",
        f"SMA {period}",
        sma,
        "Price above"
        if current_price > sma
        else "Price below"
    )


add_indicator(
    "Trend",
    "ADX 14",
    latest["ADX_14"],
    "Strong trend"
    if latest["ADX_14"] >= 25
    else "Weak trend"
)

add_indicator(
    "Momentum",
    "RSI 14",
    latest["RSI_14"],
    "Overbought"
    if latest["RSI_14"] > 70
    else "Oversold"
    if latest["RSI_14"] < 30
    else "Positive"
    if latest["RSI_14"] > 50
    else "Negative"
)

add_indicator(
    "Momentum",
    "MACD Histogram",
    latest["MACD_Histogram"],
    "Positive"
    if latest["MACD_Histogram"] > 0
    else "Negative"
)

add_indicator(
    "Momentum",
    "ROC 20 (%)",
    latest["ROC_20"],
    "Positive"
    if latest["ROC_20"] > 0
    else "Negative"
)

add_indicator(
    "Volatility",
    "ATR 14 (%)",
    latest["ATR_Pct"],
    "Daily range proxy"
)

add_indicator(
    "Volatility",
    "Bollinger Percent B",
    latest["BB_Percent_B"],
    "Upper half"
    if latest["BB_Percent_B"] > 0.5
    else "Lower half"
)

add_indicator(
    "Volume",
    "RVOL 20",
    latest["RVOL_20"],
    "Elevated"
    if latest["RVOL_20"] >= 1.5
    else "Not elevated"
)

add_indicator(
    "Volume",
    "MFI 14",
    latest["MFI_14"],
    "Positive"
    if latest["MFI_14"] > 55
    else "Negative"
    if latest["MFI_14"] < 45
    else "Neutral"
)

add_indicator(
    "Liquidity",
    "ADV 20 vs ADV 252 (%)",
    (
        latest["ADV_20"]
        / latest["ADV_252"] - 1
    ) * 100,
    "Recent trading activity comparison"
)

add_indicator(
    "Liquidity",
    "Amihud 20 vs 252 (%)",
    (
        latest["Amihud_20"]
        / latest["Amihud_252"] - 1
    ) * 100,
    "Higher illiquidity"
    if latest["Amihud_20"] > latest["Amihud_252"]
    else "Lower illiquidity"
)

add_indicator(
    "Relative Strength",
    "FTSE MIB excess 6M (pp)",
    benchmark_excess_6m,
    "Outperforming"
    if benchmark_excess_6m > 0
    else "Underperforming"
)

add_indicator(
    "Relative Strength",
    "Peer excess 1M (pp)",
    peer_excess_1m,
    "Outperforming"
    if peer_excess_1m > 0
    else "Underperforming"
)

add_indicator(
    "Relative Strength",
    "Peer excess 1Y (pp)",
    peer_excess_1y,
    "Outperforming"
    if peer_excess_1y > 0
    else "Underperforming"
)

add_indicator(
    "Price Action",
    "Annual range position (%)",
    range_position,
    "Near annual high"
    if range_position >= 80
    else "Within annual range"
)

dashboard = pd.DataFrame(dashboard_rows)

print("\nCONSOLIDATED TECHNICAL DASHBOARD")
print("=" * 70)

print(
    dashboard.round(4)
    .to_string(index=False)
)

dashboard.to_csv(
    DATA / "nexi_market_dashboard.csv",
    index=False
)

dashboard.to_latex(
    TABLES / "nexi_market_dashboard.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 13. PRICE SCENARIOS
# ============================================================

scenario_levels = [
    ("Annual high", high_252),
    ("Breakout threshold", breakout_level),
    ("Latest close", current_price),
    ("Immediate support", immediate_support),
    ("Monthly AVWAP", avwap_month),
    ("Fibonacci 23.6%", fib_236),
    ("Major support", major_support),
    ("SMA 200", latest["SMA_200"]),
    ("Annual low", low_252)
]

scenario_table = pd.DataFrame(
    scenario_levels,
    columns=["Reference", "Price_EUR"]
)

scenario_table["Distance_Pct"] = (
    scenario_table["Price_EUR"]
    / current_price - 1
) * 100

scenario_table["Distance_ATR"] = (
    scenario_table["Price_EUR"]
    - current_price
) / latest["ATR_14"]

print("\nSCENARIO REFERENCE LEVELS")
print("=" * 70)

print(
    scenario_table.round(4)
    .to_string(index=False)
)

scenario_table.to_csv(
    DATA / "nexi_scenario_levels.csv",
    index=False
)

scenario_table.to_latex(
    TABLES / "nexi_scenario_levels.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 14. CONDITIONAL SCENARIO CLASSIFICATION
# ============================================================

if current_price > breakout_level:

    market_scenario = "Bullish breakout"

elif current_price < immediate_support:

    market_scenario = "Bearish breakdown"

else:

    market_scenario = "Neutral range"

print("\nCURRENT SCENARIO")
print("=" * 70)

print("Scenario:", market_scenario)

print(
    "Volume confirmation:",
    "Yes" if latest["RVOL_20"] >= 1.5 else "No"
)

print(
    "RSI entry condition:",
    "Active" if latest["RSI_14"] < 30
    else "Inactive"
)


# ============================================================
# 15. HYPOTHETICAL RISK-REWARD ANALYSIS
# ============================================================

# Illustrative scenarios only.
# These are not trading recommendations.
# Execution gaps and transaction costs are excluded.

hypothetical_setups = [
    {
        "Setup": "Current price to annual high",
        "Entry": current_price,
        "Target": high_252,
        "Stop": immediate_support
    },
    {
        "Setup": "Confirmed breakout",
        "Entry": breakout_level,
        "Target": high_252,
        "Stop": immediate_support
    },
    {
        "Setup": "Current price with wider risk boundary",
        "Entry": current_price,
        "Target": high_252,
        "Stop": avwap_month
    },
    {
        "Setup": "Support rebound illustration",
        "Entry": major_support,
        "Target": breakout_level,
        "Stop": latest["SMA_200"]
    }
]

risk_reward = pd.DataFrame(hypothetical_setups)

risk_reward["Reward_Pct"] = (
    risk_reward["Target"]
    / risk_reward["Entry"] - 1
) * 100

risk_reward["Risk_Pct"] = (
    1 - risk_reward["Stop"]
    / risk_reward["Entry"]
) * 100

risk_reward["Reward_Risk_Ratio"] = (
    risk_reward["Reward_Pct"]
    / risk_reward["Risk_Pct"].where(
        risk_reward["Risk_Pct"] > 0
    )
)

risk_reward["Stop_Distance_ATR"] = (
    risk_reward["Entry"]
    - risk_reward["Stop"]
) / latest["ATR_14"]

print("\nILLUSTRATIVE RISK-REWARD SCENARIOS")
print("=" * 70)

print(
    risk_reward.round(4)
    .to_string(index=False)
)

risk_reward.to_csv(
    DATA / "nexi_risk_reward_scenarios.csv",
    index=False
)

risk_reward.to_latex(
    TABLES / "nexi_risk_reward_scenarios.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 16. HISTORICAL RISK SNAPSHOT
# ============================================================

recent_returns = returns.dropna().tail(252)

historical_var = recent_returns.quantile(0.05)

historical_es = recent_returns[
    recent_returns <= historical_var
].mean()

overnight_gap = (
    df["Adjusted_Open"]
    / price.shift(1) - 1
)

risk_snapshot = pd.DataFrame([
    {
        "Metric": "Annualized volatility 252D (%)",
        "Value": recent_returns.std()
                 * np.sqrt(252) * 100
    },
    {
        "Metric": "Historical daily VaR 95% loss (%)",
        "Value": -historical_var * 100
    },
    {
        "Metric": "Historical daily ES 95% loss (%)",
        "Value": -historical_es * 100
    },
    {
        "Metric": "ATR 14 (%)",
        "Value": latest["ATR_Pct"]
    },
    {
        "Metric": "Worst historical overnight gap (%)",
        "Value": overnight_gap.min() * 100
    },
    {
        "Metric": "Best historical overnight gap (%)",
        "Value": overnight_gap.max() * 100
    },
    {
        "Metric": "Average daily turnover 20D (EUR)",
        "Value": latest["Turnover_20"]
    }
])

print("\nHISTORICAL RISK SNAPSHOT")
print("=" * 70)

print(
    risk_snapshot.round(4)
    .to_string(index=False)
)

risk_snapshot.to_csv(
    DATA / "nexi_outlook_risk_snapshot.csv",
    index=False
)

risk_snapshot.to_latex(
    TABLES / "nexi_outlook_risk_snapshot.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 17. REUSE STEP 10 BACKTESTING ENGINE
# ============================================================

print("\nRUNNING RSI ROBUSTNESS CHECKS")
print("=" * 70)

# Step 10 is a standalone script.
# Loading it reruns its calculations and regenerates
# its existing output files.
# Suppress duplicate terminal output.

with contextlib.redirect_stdout(io.StringIO()):

    engine = runpy.run_path(
        str(ROOT / "src" / "10_strategy_backtesting.py")
    )

backtest = engine["backtest"]
performance_metrics = engine["performance_metrics"]
stateful_signal = engine["stateful_signal"]

market = engine["market"]
targets = engine["targets"]
test_dates = engine["test_dates"]

rsi = engine["df"]["RSI_14"]


# ============================================================
# 18. LATEST STRATEGY TARGET POSITIONS
# ============================================================

latest_signals = engine["signals"].iloc[-1]

signal_table = pd.DataFrame({
    "Strategy": latest_signals.index,
    "Target_Position": [
        "Long" if value == 1 else "Cash"
        for value in latest_signals.values
    ]
})

print("\nLATEST MODEL TARGET POSITIONS")
print("=" * 70)

print(signal_table.to_string(index=False))

signal_table.to_csv(
    DATA / "nexi_latest_strategy_signals.csv",
    index=False
)

signal_table.to_latex(
    TABLES / "nexi_latest_strategy_signals.tex",
    index=False,
    escape=True
)


# ============================================================
# 19. RSI PARAMETER SENSITIVITY
# ============================================================

# Fixed neighboring thresholds.
# No selection or optimization of the best parameters.

robustness_rows = []

for entry_threshold in [25, 30, 35]:

    for exit_threshold in [45, 50, 55]:

        signal = stateful_signal(
            rsi < entry_threshold,
            rsi > exit_threshold
        )

        target = (
            signal.shift(1)
            .loc[market.index]
            .fillna(0)
            .astype(int)
        )

        samples = {
            "Full_Sample": market.index,
            "Holdout": test_dates
        }

        for sample_name, dates in samples.items():

            result, trades = backtest(
                market.loc[dates],
                target.loc[dates],
                cost=0.001
            )

            metrics = performance_metrics(
                result,
                trades
            )

            robustness_rows.append({
                "Sample": sample_name,
                "Entry_RSI": entry_threshold,
                "Exit_RSI": exit_threshold,
                "Total_Return_Pct":
                    metrics["Total_Return_Pct"],
                "CAGR_Pct":
                    metrics["CAGR_Pct"],
                "Sharpe":
                    metrics["Sharpe"],
                "Max_Drawdown_Pct":
                    metrics["Max_Drawdown_Pct"],
                "Trades":
                    metrics["Trades"],
                "Exposure_Pct":
                    metrics["Exposure_Pct"]
            })

robustness = pd.DataFrame(robustness_rows)

print("\nRSI PARAMETER SENSITIVITY")
print("=" * 70)

print(
    robustness.round(4)
    .to_string(index=False)
)

robustness.to_csv(
    DATA / "nexi_rsi_parameter_sensitivity.csv",
    index=False
)

robustness.to_latex(
    TABLES / "nexi_rsi_parameter_sensitivity.tex",
    index=False,
    float_format="%.2f",
    escape=True
)


# ============================================================
# 20. CASH AND EXPOSURE-MATCHED BENCHMARKS
# ============================================================

benchmark_rows = []

for sample_name, dates in {
    "Full_Sample": market.index,
    "Holdout": test_dates
}.items():

    sample = market.loc[dates]

    rsi_result, rsi_trades = backtest(
        sample,
        targets.loc[dates, "RSI_Reversion"]
    )

    rsi_metrics = performance_metrics(
        rsi_result,
        rsi_trades
    )

    exposure = (
        rsi_metrics["Exposure_Pct"] / 100
    )

    # Static stock/cash allocation.
    # Stock weight equals the realized RSI exposure.
    # This is an ex-post diagnostic, not a live strategy.

    buy_hold_result, buy_hold_trades = backtest(
        sample,
        targets.loc[dates, "Buy_Hold"]
    )

    initial_capital = 10000

    mixed_equity = (
        initial_capital * (1 - exposure)
        + buy_hold_result["Equity"] * exposure
    )

    mixed_return = mixed_equity.pct_change()

    mixed_return.iloc[0] = (
        mixed_equity.iloc[0]
        / initial_capital - 1
    )

    mixed_drawdown = (
        mixed_equity
        / mixed_equity.cummax().clip(
            lower=initial_capital
        )
        - 1
    )

    mixed_sharpe = (
        mixed_return.mean()
        / mixed_return.std()
        * np.sqrt(252)
        if mixed_return.std() > 0
        else np.nan
    )

    benchmark_rows.extend([
        {
            "Sample": sample_name,
            "Benchmark": "RSI_Reversion",
            "Total_Return_Pct":
                rsi_metrics["Total_Return_Pct"],
            "Sharpe": rsi_metrics["Sharpe"],
            "Max_Drawdown_Pct":
                rsi_metrics["Max_Drawdown_Pct"]
        },
        {
            "Sample": sample_name,
            "Benchmark": "Cash",
            "Total_Return_Pct": 0.0,
            "Sharpe": np.nan,
            "Max_Drawdown_Pct": 0.0
        },
        {
            "Sample": sample_name,
            "Benchmark": "Static_Stock_Cash_Mix",
            "Total_Return_Pct":
                (mixed_equity.iloc[-1]
                 / initial_capital - 1) * 100,
            "Sharpe": mixed_sharpe,
            "Max_Drawdown_Pct":
                mixed_drawdown.min() * 100
        }
    ])

benchmark_comparison = pd.DataFrame(
    benchmark_rows
)

print("\nADDITIONAL BENCHMARK COMPARISON")
print("=" * 70)

print(
    benchmark_comparison.round(4)
    .to_string(index=False)
)

benchmark_comparison.to_csv(
    DATA / "nexi_rsi_benchmark_comparison.csv",
    index=False
)

benchmark_comparison.to_latex(
    TABLES / "nexi_rsi_benchmark_comparison.tex",
    index=False,
    float_format="%.2f",
    escape=True
)


# ============================================================
# 21. CHART HELPER
# ============================================================

def save_chart(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 22. MARKET OUTLOOK CHART
# ============================================================

recent = df.tail(126)

fig, ax = plt.subplots(figsize=(14, 8))

ax.plot(
    recent.index,
    recent["Adj Close"],
    color="#152D4F",
    linewidth=2,
    label="Nexi"
)

ax.plot(
    recent.index,
    recent["SMA_50"],
    color="#D99A26",
    label="SMA 50"
)

ax.plot(
    recent.index,
    recent["SMA_200"],
    color="#777777",
    label="SMA 200"
)

ax.axhspan(
    immediate_support,
    breakout_level,
    color="#D99A26",
    alpha=0.12,
    label="Neutral reference zone"
)

ax.axhline(
    high_252,
    color="green",
    linestyle="--",
    label=f"Annual high: {high_252:.3f}"
)

ax.axhline(
    major_support,
    color="red",
    linestyle="--",
    label=f"Major support: {major_support:.3f}"
)

ax.axhline(
    avwap_month,
    color="#8E44AD",
    linestyle=":",
    label="Monthly AVWAP"
)

ax.set_title(
    "Nexi - Technical Market Outlook"
)

ax.set_ylabel("Adjusted Price (EUR)")
ax.legend(ncol=2)

save_chart(
    fig,
    "nexi_market_outlook.png"
)


# ============================================================
# 23. PRICE LEVEL DISTANCE CHART
# ============================================================

plot_levels = scenario_table[
    scenario_table["Reference"] != "Latest close"
].sort_values("Distance_Pct")

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(
    plot_levels["Reference"],
    plot_levels["Distance_Pct"],
    color=[
        "#16803C" if value > 0 else "#C62828"
        for value in plot_levels["Distance_Pct"]
    ]
)

ax.axvline(0, color="black")

ax.set_title(
    "Nexi - Distance to Technical Reference Levels"
)

ax.set_xlabel("Distance from Latest Close (%)")

save_chart(
    fig,
    "nexi_scenario_distances.png"
)


# ============================================================
# 24. RSI ROBUSTNESS HEATMAPS
# ============================================================

for sample_name in ["Full_Sample", "Holdout"]:

    sample = robustness[
        robustness["Sample"] == sample_name
    ]

    pivot = sample.pivot(
        index="Entry_RSI",
        columns="Exit_RSI",
        values="Total_Return_Pct"
    )

    values = pivot.to_numpy()

    limit = max(
        np.nanmax(np.abs(values)),
        1
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        values,
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit
    )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            ax.text(
                j,
                i,
                f"{values[i, j]:+.1f}%",
                ha="center",
                va="center",
                fontsize=13
            )

    # Highlight original RSI 30/50 parameters.

    ax.add_patch(
        plt.Rectangle(
            (0.5, 0.5),
            1,
            1,
            fill=False,
            edgecolor="black",
            linewidth=3
        )
    )

    ax.set_xlabel("RSI Exit Threshold")
    ax.set_ylabel("RSI Entry Threshold")

    ax.set_title(
        f"RSI Sensitivity - {sample_name}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Net Total Return (%)"
    )

    save_chart(
        fig,
        f"nexi_rsi_robustness_{sample_name}.png"
    )


# ============================================================
# 25. BENCHMARK COMPARISON CHART
# ============================================================

pivot = benchmark_comparison.pivot(
    index="Benchmark",
    columns="Sample",
    values="Total_Return_Pct"
)

fig, ax = plt.subplots(figsize=(11, 6))

pivot.plot(
    kind="bar",
    ax=ax
)

ax.axhline(0, color="black")

ax.set_title(
    "RSI Strategy vs Additional Benchmarks"
)

ax.set_ylabel("Net Total Return (%)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=15)

save_chart(
    fig,
    "nexi_rsi_benchmark_comparison.png"
)


# ============================================================
# 26. RISK-REWARD CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

positions = np.arange(len(risk_reward))

ax.barh(
    positions,
    risk_reward["Reward_Pct"],
    color="#16803C",
    label="Illustrative upside"
)

ax.barh(
    positions,
    -risk_reward["Risk_Pct"],
    color="#C62828",
    label="Illustrative downside"
)

ax.set_yticks(positions)
ax.set_yticklabels(risk_reward["Setup"])

ax.axvline(0, color="black")

ax.set_title(
    "Nexi - Illustrative Risk-Reward Scenarios"
)

ax.set_xlabel("Distance from Hypothetical Entry (%)")
ax.legend()

save_chart(
    fig,
    "nexi_risk_reward_scenarios.png"
)


# ============================================================
# 27. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("MARKET OUTLOOK ANALYSIS COMPLETED")
print("=" * 70)

print("Analysis date:", latest_date.date())
print("Current scenario:", market_scenario)
print("New figures generated: 6")
print("Processed data:", DATA)
print("Figures:", FIGURES)
print("Tables:", TABLES)

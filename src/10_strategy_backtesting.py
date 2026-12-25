
# ============================================================
# NEXI EQUITY RESEARCH
# 10 - TRADING STRATEGIES AND BACKTESTING
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

INITIAL_CAPITAL = 10000
TRANSACTION_COST = 0.001
TRADING_DAYS = 252
RISK_FREE_RATE = 0.0
TRAIN_RATIO = 0.70

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11
})


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(
    DATA / "Nexi_clean.csv",
    parse_dates=["Date"]
)

df = df.sort_values("Date").set_index("Date")

assert df.index.is_unique
assert (df["Close"] > 0).all()
assert (df["Adj Close"] > 0).all()
assert (df["Open"] > 0).all()
assert (df["Volume"] >= 0).all()

factor = df["Adj Close"] / df["Close"]

df["Adjusted_Open"] = df["Open"] * factor
df["Adjusted_High"] = df["High"] * factor
df["Adjusted_Low"] = df["Low"] * factor

price = df["Adj Close"]
volume = df["Volume"]

print("\nNEXI TRADING STRATEGIES AND BACKTESTING")
print("=" * 70)
print("Raw observations:", len(df))
print("Initial capital:", INITIAL_CAPITAL)
print("Transaction cost per side:", TRANSACTION_COST)
print("Execution: Next session open")
print("Trading direction: Long only")


# ============================================================
# 3. TECHNICAL INDICATORS
# ============================================================

for period in [20, 50, 200]:

    df[f"SMA_{period}"] = (
        price.rolling(period).mean()
    )


# Wilder smoothing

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

    result.loc[first_date] = (
        valid.iloc[:period].mean()
    )

    previous = result.loc[first_date]

    for date, value in valid.iloc[period:].items():

        previous = (
            previous * (period - 1) + value
        ) / period

        result.loc[date] = previous

    return result


# RSI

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


# Relative volume

df["RVOL_20"] = (
    volume
    / volume.rolling(20).mean().shift(1)
      .replace(0, np.nan)
)


# Donchian channels
# Previous sessions only

df["Upper_20"] = (
    df["Adjusted_High"]
    .rolling(20)
    .max()
    .shift(1)
)

df["Lower_20"] = (
    df["Adjusted_Low"]
    .rolling(20)
    .min()
    .shift(1)
)


# ============================================================
# 4. STRATEGY SIGNALS
# ============================================================

# Signals are calculated after the close.
# Execution takes place at the next open.

signals = pd.DataFrame(index=df.index)

signals["Buy_Hold"] = 1

signals["SMA_Crossover"] = (
    df["SMA_20"] > df["SMA_50"]
).astype(int)

signals["Trend_SMA200"] = (
    price > df["SMA_200"]
).astype(int)


# Stateful strategy helper

def stateful_signal(entry, exit_signal):

    position = 0
    values = []

    for enter, leave in zip(
        entry.fillna(False),
        exit_signal.fillna(False)
    ):

        if position == 0 and enter:

            position = 1

        elif position == 1 and leave:

            position = 0

        values.append(position)

    return pd.Series(
        values,
        index=entry.index
    )


# RSI mean reversion

signals["RSI_Reversion"] = stateful_signal(
    df["RSI_14"] < 30,
    df["RSI_14"] > 50
)


# Donchian breakout

signals["Donchian_Breakout"] = stateful_signal(
    price > df["Upper_20"],
    price < df["Lower_20"]
)


# Volume-confirmed breakout

signals["Volume_Breakout"] = stateful_signal(
    (
        (price > df["Upper_20"])
        & (df["RVOL_20"] >= 1.5)
    ),
    price < df["Lower_20"]
)


# ============================================================
# 5. COMMON EVALUATION PERIOD
# ============================================================

# All strategies start after SMA200 warm-up.
# Shift signals by one session to avoid
# executing on information not yet available.

execution_signals = signals.shift(1)

valid = (
    df["SMA_200"].shift(1).notna()
    & df["RSI_14"].shift(1).notna()
    & df["RVOL_20"].shift(1).notna()
)

market = df.loc[valid].copy()

targets = (
    execution_signals.loc[market.index]
    .fillna(0)
    .astype(int)
)

strategies = list(targets.columns)

split = int(len(market) * TRAIN_RATIO)

development_dates = market.index[:split]
test_dates = market.index[split:]

print("\nBACKTEST SAMPLE")
print("=" * 70)

print("Start:", market.index[0].date())
print("End:", market.index[-1].date())
print("Trading sessions:", len(market))

print(
    "Development:",
    development_dates[0].date(),
    "to",
    development_dates[-1].date()
)

print(
    "Out-of-sample:",
    test_dates[0].date(),
    "to",
    test_dates[-1].date()
)


# ============================================================
# 6. BACKTESTING ENGINE
# ============================================================

def backtest(
    market_data,
    target,
    cost=TRANSACTION_COST,
    initial_capital=INITIAL_CAPITAL
):

    cash = float(initial_capital)
    shares = 0.0

    entry_date = None
    entry_price = None
    entry_capital = None

    records = []
    trades = []

    for date, row in market_data.iterrows():

        open_price = row["Adjusted_Open"]
        close_price = row["Adj Close"]

        desired_position = int(target.loc[date])

        action = "Hold"
        trading_cost = 0.0

        # BUY AT OPEN

        if desired_position == 1 and shares == 0:

            entry_capital = cash

            shares = cash / (
                open_price * (1 + cost)
            )

            trading_cost = (
                shares * open_price * cost
            )

            cash = 0.0

            entry_date = date
            entry_price = open_price

            action = "Buy"

        # SELL AT OPEN

        elif desired_position == 0 and shares > 0:

            gross_proceeds = shares * open_price

            trading_cost = gross_proceeds * cost

            cash = gross_proceeds - trading_cost

            trades.append({
                "Entry_Date": entry_date,
                "Exit_Date": date,
                "Entry_Price": entry_price,
                "Exit_Price": open_price,
                "Return_Pct":
                    (cash / entry_capital - 1) * 100,
                "Holding_Days":
                    (date - entry_date).days,
                "Exit_Type": "Signal"
            })

            shares = 0.0

            entry_date = None
            entry_price = None
            entry_capital = None

            action = "Sell"

        invested_during_session = int(shares > 0)

        equity = cash + shares * close_price

        # Liquidate at final close for
        # comparable terminal wealth.

        if date == market_data.index[-1] and shares > 0:

            gross_proceeds = shares * close_price

            exit_cost = gross_proceeds * cost

            cash = gross_proceeds - exit_cost

            trading_cost += exit_cost

            trades.append({
                "Entry_Date": entry_date,
                "Exit_Date": date,
                "Entry_Price": entry_price,
                "Exit_Price": close_price,
                "Return_Pct":
                    (cash / entry_capital - 1) * 100,
                "Holding_Days":
                    (date - entry_date).days,
                "Exit_Type": "End_of_Sample"
            })

            shares = 0.0
            equity = cash

            action = (
                "Buy_and_Final_Sell"
                if action == "Buy"
                else "Final_Sell"
            )

        records.append({
            "Date": date,
            "Equity": equity,
            "Cash": cash,
            "Position": invested_during_session,
            "Action": action,
            "Transaction_Cost": trading_cost
        })

    result = pd.DataFrame(records).set_index("Date")

    trade_columns = [
        "Entry_Date",
        "Exit_Date",
        "Entry_Price",
        "Exit_Price",
        "Return_Pct",
        "Holding_Days",
        "Exit_Type"
    ]

    trade_log = pd.DataFrame(
        trades,
        columns=trade_columns
    )

    result["Return"] = (
        result["Equity"].pct_change()
    )

    result.iloc[
        0,
        result.columns.get_loc("Return")
    ] = (
        result["Equity"].iloc[0]
        / initial_capital - 1
    )

    running_peak = (
        result["Equity"]
        .cummax()
        .clip(lower=initial_capital)
    )

    result["Drawdown"] = (
        result["Equity"] / running_peak - 1
    )

    return result, trade_log


# ============================================================
# 7. PERFORMANCE METRICS
# ============================================================

def performance_metrics(
    result,
    trades,
    initial_capital=INITIAL_CAPITAL
):

    daily_returns = result["Return"]

    final_value = result["Equity"].iloc[-1]

    total_return = (
        final_value / initial_capital - 1
    )

    years = len(result) / TRADING_DAYS

    cagr = (
        (final_value / initial_capital)
        ** (1 / years) - 1
    )

    volatility = (
        daily_returns.std()
        * np.sqrt(TRADING_DAYS)
    )

    daily_rf = (
        (1 + RISK_FREE_RATE)
        ** (1 / TRADING_DAYS) - 1
    )

    excess = daily_returns - daily_rf

    sharpe = (
        excess.mean()
        / excess.std()
        * np.sqrt(TRADING_DAYS)
        if excess.std() > 0
        else np.nan
    )

    downside_deviation = np.sqrt(
        np.mean(
            np.minimum(excess, 0) ** 2
        )
    )

    sortino = (
        excess.mean()
        / downside_deviation
        * np.sqrt(TRADING_DAYS)
        if downside_deviation > 0
        else np.nan
    )

    maximum_drawdown = (
        result["Drawdown"].min()
    )

    calmar = (
        cagr / abs(maximum_drawdown)
        if maximum_drawdown < 0
        else np.nan
    )

    number_trades = len(trades)

    if number_trades > 0:

        trade_returns = trades["Return_Pct"]

        wins = trade_returns[trade_returns > 0]
        losses = trade_returns[trade_returns < 0]

        win_rate = (
            len(wins) / number_trades * 100
        )

        average_trade = trade_returns.mean()

        profit_factor = (
            wins.sum() / abs(losses.sum())
            if len(losses) > 0
            else (
                np.inf if len(wins) > 0
                else np.nan
            )
        )

        best_trade = trade_returns.max()
        worst_trade = trade_returns.min()

        average_holding = (
            trades["Holding_Days"].mean()
        )

    else:

        win_rate = np.nan
        average_trade = np.nan
        profit_factor = np.nan
        best_trade = np.nan
        worst_trade = np.nan
        average_holding = np.nan

    return {
        "Final_Value_EUR": final_value,
        "Total_Return_Pct": total_return * 100,
        "CAGR_Pct": cagr * 100,
        "Volatility_Pct": volatility * 100,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max_Drawdown_Pct": maximum_drawdown * 100,
        "Calmar": calmar,
        "Trades": number_trades,
        "Win_Rate_Pct": win_rate,
        "Average_Trade_Pct": average_trade,
        "Profit_Factor": profit_factor,
        "Best_Trade_Pct": best_trade,
        "Worst_Trade_Pct": worst_trade,
        "Average_Holding_Days": average_holding,
        "Exposure_Pct":
            result["Position"].mean() * 100,
        "Total_Cost_EUR":
            result["Transaction_Cost"].sum()
    }


# ============================================================
# 8. RUN FULL-SAMPLE BACKTESTS
# ============================================================

full_results = {}
full_trades = {}
summary_rows = []

for strategy in strategies:

    result, trades = backtest(
        market,
        targets[strategy]
    )

    full_results[strategy] = result
    full_trades[strategy] = trades

    metrics = performance_metrics(
        result,
        trades
    )

    metrics["Strategy"] = strategy

    summary_rows.append(metrics)

    result.to_csv(
        DATA / f"backtest_{strategy}.csv"
    )

    trades.to_csv(
        DATA / f"trades_{strategy}.csv",
        index=False
    )

summary = pd.DataFrame(
    summary_rows
).set_index("Strategy")

summary["Excess_Return_PP"] = (
    summary["Total_Return_Pct"]
    - summary.loc["Buy_Hold", "Total_Return_Pct"]
)

main_columns = [
    "Final_Value_EUR",
    "Total_Return_Pct",
    "CAGR_Pct",
    "Volatility_Pct",
    "Sharpe",
    "Sortino",
    "Max_Drawdown_Pct",
    "Calmar"
]

trade_columns = [
    "Trades",
    "Win_Rate_Pct",
    "Average_Trade_Pct",
    "Profit_Factor",
    "Best_Trade_Pct",
    "Worst_Trade_Pct",
    "Average_Holding_Days",
    "Exposure_Pct",
    "Total_Cost_EUR"
]

print("\nFULL-SAMPLE PERFORMANCE")
print("=" * 70)

print(
    summary[main_columns]
    .round(4)
    .to_string()
)

print("\nTRADE STATISTICS")
print("=" * 70)

print(
    summary[trade_columns]
    .round(4)
    .to_string()
)

summary.to_csv(
    DATA / "nexi_backtest_summary.csv"
)

summary[main_columns].to_latex(
    TABLES / "nexi_backtest_performance.tex",
    float_format="%.2f",
    escape=True
)

summary[trade_columns].to_latex(
    TABLES / "nexi_backtest_trade_statistics.tex",
    float_format="%.2f",
    escape=True
)


# ============================================================
# 9. DEVELOPMENT AND OUT-OF-SAMPLE TESTING
# ============================================================

period_results = {}
period_rows = []

samples = {
    "Development": development_dates,
    "Out_of_Sample": test_dates
}

for sample_name, dates in samples.items():

    period_results[sample_name] = {}

    for strategy in strategies:

        result, trades = backtest(
            market.loc[dates],
            targets.loc[dates, strategy]
        )

        period_results[sample_name][strategy] = result

        metrics = performance_metrics(
            result,
            trades
        )

        metrics["Sample"] = sample_name
        metrics["Strategy"] = strategy

        period_rows.append(metrics)

period_summary = pd.DataFrame(period_rows)

period_columns = [
    "Sample",
    "Strategy",
    "Total_Return_Pct",
    "CAGR_Pct",
    "Sharpe",
    "Max_Drawdown_Pct",
    "Trades",
    "Exposure_Pct"
]

print("\nDEVELOPMENT AND OUT-OF-SAMPLE PERFORMANCE")
print("=" * 70)

print(
    period_summary[period_columns]
    .round(4)
    .to_string(index=False)
)

period_summary.to_csv(
    DATA / "nexi_out_of_sample_results.csv",
    index=False
)

period_summary[period_columns].to_latex(
    TABLES / "nexi_out_of_sample_results.tex",
    index=False,
    float_format="%.2f",
    escape=True
)


# ============================================================
# 10. TRANSACTION COST SENSITIVITY
# ============================================================

cost_rows = []

for bps in [0, 5, 10, 25]:

    cost = bps / 10000

    for strategy in strategies:

        result, trades = backtest(
            market,
            targets[strategy],
            cost=cost
        )

        metrics = performance_metrics(
            result,
            trades
        )

        cost_rows.append({
            "Strategy": strategy,
            "Cost_BPS_Per_Side": bps,
            "Total_Return_Pct":
                metrics["Total_Return_Pct"],
            "CAGR_Pct": metrics["CAGR_Pct"],
            "Sharpe": metrics["Sharpe"],
            "Final_Value_EUR":
                metrics["Final_Value_EUR"]
        })

cost_summary = pd.DataFrame(cost_rows)

cost_pivot = cost_summary.pivot(
    index="Strategy",
    columns="Cost_BPS_Per_Side",
    values="Total_Return_Pct"
)

print("\nTRANSACTION COST SENSITIVITY")
print("=" * 70)

print(cost_pivot.round(4).to_string())

cost_summary.to_csv(
    DATA / "nexi_transaction_cost_sensitivity.csv",
    index=False
)

cost_pivot.to_latex(
    TABLES / "nexi_transaction_cost_sensitivity.tex",
    float_format="%.2f",
    escape=True
)


# ============================================================
# 11. ANNUAL PERFORMANCE
# ============================================================

annual_returns = pd.DataFrame()

for strategy, result in full_results.items():

    annual_returns[strategy] = (
        (1 + result["Return"])
        .groupby(result.index.year)
        .prod() - 1
    ) * 100

print("\nCALENDAR-YEAR PERFORMANCE (%)")
print("=" * 70)

print(annual_returns.round(4).to_string())

annual_returns.to_csv(
    DATA / "nexi_strategy_annual_returns.csv"
)

annual_returns.to_latex(
    TABLES / "nexi_strategy_annual_returns.tex",
    float_format="%.2f",
    escape=True
)


# ============================================================
# 12. STRATEGY RANKINGS
# ============================================================

ranking = pd.DataFrame(index=summary.index)

ranking["Return_Rank"] = (
    summary["Total_Return_Pct"]
    .rank(ascending=False, method="min")
)

ranking["Sharpe_Rank"] = (
    summary["Sharpe"]
    .rank(ascending=False, method="min")
)

ranking["Drawdown_Rank"] = (
    summary["Max_Drawdown_Pct"]
    .rank(ascending=False, method="min")
)

ranking["Calmar_Rank"] = (
    summary["Calmar"]
    .rank(ascending=False, method="min")
)

ranking["Average_Rank"] = (
    ranking.mean(axis=1, skipna=False)
)

ranking = ranking.sort_values("Average_Rank")

print("\nDESCRIPTIVE STRATEGY RANKINGS")
print("=" * 70)

print(ranking.round(4).to_string())

ranking.to_csv(
    DATA / "nexi_strategy_rankings.csv"
)

ranking.to_latex(
    TABLES / "nexi_strategy_rankings.tex",
    float_format="%.2f",
    escape=True
)


# ============================================================
# 13. EXPORT COMBINED EQUITY CURVES
# ============================================================

equity_curves = pd.DataFrame({
    strategy: result["Equity"]
    for strategy, result in full_results.items()
})

drawdowns = pd.DataFrame({
    strategy: result["Drawdown"] * 100
    for strategy, result in full_results.items()
})

equity_curves.to_csv(
    DATA / "nexi_strategy_equity_curves.csv"
)

drawdowns.to_csv(
    DATA / "nexi_strategy_drawdowns.csv"
)

targets.to_csv(
    DATA / "nexi_strategy_execution_signals.csv"
)


# ============================================================
# 14. CHART SETTINGS
# ============================================================

colors = {
    "Buy_Hold": "#555555",
    "SMA_Crossover": "#1565C0",
    "Trend_SMA200": "#16803C",
    "RSI_Reversion": "#8E44AD",
    "Donchian_Breakout": "#D99A26",
    "Volume_Breakout": "#C62828"
}


def label(name):

    return name.replace("_", " ")


def save_chart(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 15. EQUITY CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

for strategy in strategies:

    ax.plot(
        equity_curves.index,
        equity_curves[strategy],
        color=colors[strategy],
        label=label(strategy),
        linewidth=1.6
    )

ax.axhline(
    INITIAL_CAPITAL,
    color="gray",
    linestyle="--"
)

ax.axvline(
    test_dates[0],
    color="black",
    linestyle=":",
    label="Test period begins"
)

ax.set_title("Nexi - Strategy Equity Curves")
ax.set_ylabel("Portfolio Value (EUR)")
ax.legend(ncol=2)

save_chart(
    fig,
    "nexi_backtest_equity_curves.png"
)


# ============================================================
# 16. DRAWDOWN CHART
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

for strategy in strategies:

    ax.plot(
        drawdowns.index,
        drawdowns[strategy],
        color=colors[strategy],
        label=label(strategy)
    )

ax.set_title("Nexi - Strategy Drawdowns")
ax.set_ylabel("Drawdown (%)")
ax.legend(ncol=2)

save_chart(
    fig,
    "nexi_backtest_drawdowns.png"
)


# ============================================================
# 17. TOTAL RETURN COMPARISON
# ============================================================

ordered = summary.sort_values(
    "Total_Return_Pct"
)

fig, ax = plt.subplots(figsize=(12, 6))

ax.barh(
    [label(s) for s in ordered.index],
    ordered["Total_Return_Pct"],
    color=[colors[s] for s in ordered.index]
)

ax.axvline(0, color="black")

ax.set_title("Nexi - Strategy Total Returns")
ax.set_xlabel("Net Total Return (%)")

save_chart(
    fig,
    "nexi_backtest_total_returns.png"
)


# ============================================================
# 18. RISK-RETURN COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

for strategy in strategies:

    x = summary.loc[
        strategy, "Volatility_Pct"
    ]

    y = summary.loc[
        strategy, "CAGR_Pct"
    ]

    ax.scatter(
        x,
        y,
        color=colors[strategy],
        s=100
    )

    ax.annotate(
        label(strategy),
        (x, y),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=9
    )

ax.axhline(
    0,
    color="gray",
    linestyle="--"
)

ax.set_title("Nexi - Strategy Risk-Return Profile")
ax.set_xlabel("Annualized Volatility (%)")
ax.set_ylabel("CAGR (%)")

save_chart(
    fig,
    "nexi_backtest_risk_return.png"
)


# ============================================================
# 19. SHARPE AND SORTINO RATIOS
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

summary[["Sharpe", "Sortino"]].plot(
    kind="bar",
    ax=ax,
    color=["#1565C0", "#16803C"]
)

ax.axhline(0, color="black")

ax.set_title("Nexi - Risk-Adjusted Performance")
ax.set_ylabel("Ratio")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=25)

save_chart(
    fig,
    "nexi_backtest_risk_adjusted.png"
)


# ============================================================
# 20. OUT-OF-SAMPLE EQUITY CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

for strategy in strategies:

    result = period_results[
        "Out_of_Sample"
    ][strategy]

    ax.plot(
        result.index,
        result["Equity"],
        color=colors[strategy],
        label=label(strategy)
    )

ax.axhline(
    INITIAL_CAPITAL,
    color="gray",
    linestyle="--"
)

ax.set_title("Nexi - Out-of-Sample Performance")
ax.set_ylabel("Portfolio Value (EUR)")
ax.legend(ncol=2)

save_chart(
    fig,
    "nexi_backtest_out_of_sample.png"
)


# ============================================================
# 21. TRANSACTION COST SENSITIVITY CHART
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

for strategy in strategies:

    sample = cost_summary[
        cost_summary["Strategy"] == strategy
    ]

    ax.plot(
        sample["Cost_BPS_Per_Side"],
        sample["Total_Return_Pct"],
        marker="o",
        color=colors[strategy],
        label=label(strategy)
    )

ax.set_title("Nexi - Transaction Cost Sensitivity")
ax.set_xlabel("Transaction Cost (bps per side)")
ax.set_ylabel("Total Return (%)")
ax.legend(ncol=2)

save_chart(
    fig,
    "nexi_backtest_cost_sensitivity.png"
)


# ============================================================
# 22. ANNUAL PERFORMANCE HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7))

values = annual_returns.to_numpy()

limit = max(
    np.nanmax(np.abs(values)),
    1
)

image = ax.imshow(
    values,
    cmap="RdYlGn",
    vmin=-limit,
    vmax=limit,
    aspect="auto"
)

ax.set_xticks(
    range(len(annual_returns.columns))
)

ax.set_xticklabels(
    [label(s) for s in annual_returns.columns],
    rotation=25,
    ha="right"
)

ax.set_yticks(
    range(len(annual_returns.index))
)

ax.set_yticklabels(
    annual_returns.index
)

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        ax.text(
            j,
            i,
            f"{values[i, j]:+.1f}%",
            ha="center",
            va="center",
            fontsize=9
        )

fig.colorbar(
    image,
    ax=ax,
    label="Annual Return (%)"
)

ax.set_title("Nexi - Annual Strategy Performance")

save_chart(
    fig,
    "nexi_backtest_annual_heatmap.png"
)


# ============================================================
# 23. TRADE ENTRY AND EXIT CHARTS
# ============================================================

recent = market.tail(252)

for strategy in strategies:

    if strategy == "Buy_Hold":
        continue

    trades = full_trades[strategy]

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        recent.index,
        recent["Adj Close"],
        color="black",
        linewidth=1.4,
        label="Nexi adjusted close"
    )

    entries = trades[
        trades["Entry_Date"].isin(recent.index)
    ]

    exits = trades[
        trades["Exit_Date"].isin(recent.index)
    ]

    ax.scatter(
        entries["Entry_Date"],
        entries["Entry_Price"],
        color="green",
        marker="^",
        s=90,
        label="Entry"
    )

    ax.scatter(
        exits["Exit_Date"],
        exits["Exit_Price"],
        color="red",
        marker="v",
        s=90,
        label="Exit"
    )

    ax.set_title(
        f"Nexi - {label(strategy)} Trading Signals"
    )

    ax.set_ylabel("Adjusted Price (EUR)")
    ax.legend()

    save_chart(
        fig,
        f"nexi_signals_{strategy}.png"
    )


# ============================================================
# 24. MARKET EXPOSURE
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.barh(
    [label(s) for s in strategies],
    summary.loc[strategies, "Exposure_Pct"],
    color=[colors[s] for s in strategies]
)

ax.set_xlim(0, 105)

ax.set_title("Nexi - Strategy Market Exposure")
ax.set_xlabel("Time Invested (%)")

save_chart(
    fig,
    "nexi_backtest_market_exposure.png"
)


# ============================================================
# 25. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("STRATEGY BACKTESTING COMPLETED")
print("=" * 70)

print("Strategies tested:", len(strategies))
print("Figures generated: 14")
print("Processed data:", DATA)
print("Figures:", FIGURES)
print("Tables:", TABLES)

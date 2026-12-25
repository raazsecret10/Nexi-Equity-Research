
# ============================================================
# NEXI EQUITY RESEARCH
# 09 - RELATIVE STRENGTH AND PEER ANALYSIS
# ============================================================

from pathlib import Path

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
# 2. LOAD AND ALIGN PRICE DATA
# ============================================================

assets = [
    "Nexi",
    "FTSE_MIB",
    "Adyen",
    "Worldline"
]

series = []

for asset in assets:

    temp = pd.read_csv(
        DATA / f"{asset}_clean.csv",
        parse_dates=["Date"]
    )

    temp = temp.sort_values("Date")
    temp = temp.set_index("Date")

    series.append(
        temp["Adj Close"].rename(asset)
    )

prices = pd.concat(
    series,
    axis=1,
    join="inner"
).dropna()

assert prices.index.is_unique
assert (prices > 0).all().all()

returns = prices.pct_change().dropna()

print("\nNEXI RELATIVE STRENGTH ANALYSIS")
print("=" * 65)
print("Start date:", prices.index[0].date())
print("End date:", prices.index[-1].date())
print("Price observations:", len(prices))
print("Return observations:", len(returns))
print("Missing values:", prices.isna().sum().sum())


# ============================================================
# 3. MULTI-PERIOD PERFORMANCE
# ============================================================

periods = {
    "1W": 5,
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "1Y": 252
}

performance = pd.DataFrame(index=assets)

for label, period in periods.items():

    performance[label] = (
        prices.iloc[-1]
        / prices.iloc[-period - 1]
        - 1
    ) * 100

# Year-to-date return from previous year-end.

current_year = prices.index[-1].year

previous_year = prices[
    prices.index.year < current_year
]

performance["YTD"] = (
    prices.iloc[-1]
    / previous_year.iloc[-1]
    - 1
) * 100

performance = performance[
    ["1W", "1M", "3M", "6M", "YTD", "1Y"]
]

performance.index.name = "Asset"

print("\nMULTI-PERIOD PERFORMANCE (%)")
print("=" * 65)
print(performance.round(4).to_string())

performance.to_csv(
    DATA / "relative_performance_summary.csv"
)

performance.to_latex(
    TABLES / "relative_performance_summary.tex",
    float_format="%.2f",
    escape=True
)


# ============================================================
# 4. EQUAL-WEIGHTED PEER BASKET
# ============================================================

# Daily rebalanced equal-weighted basket:
# 50% Adyen and 50% Worldline.
# Transaction costs are excluded.

peer_return = (
    returns["Adyen"]
    + returns["Worldline"]
) / 2

peer_index = pd.concat([
    pd.Series(
        [100.0],
        index=[prices.index[0]]
    ),
    100 * (1 + peer_return).cumprod()
])

peer_index.name = "Peer_Basket"

normalized = prices.div(
    prices.iloc[0]
) * 100

normalized["Peer_Basket"] = peer_index

returns["Peer_Basket"] = peer_return

normalized.to_csv(
    DATA / "nexi_relative_normalized_prices.csv"
)


# ============================================================
# 5. RELATIVE PERFORMANCE RATIOS
# ============================================================

relative = pd.DataFrame(
    index=prices.index
)

comparators = [
    "FTSE_MIB",
    "Adyen",
    "Worldline",
    "Peer_Basket"
]

for asset in comparators:

    ratio = (
        normalized["Nexi"]
        / normalized[asset]
    )

    relative[f"Nexi_vs_{asset}"] = (
        ratio / ratio.iloc[0] * 100
    )

relative.to_csv(
    DATA / "nexi_relative_strength_ratios.csv"
)

print("\nLATEST RELATIVE STRENGTH RATIOS")
print("=" * 65)
print(relative.iloc[-1].round(4).to_string())


# ============================================================
# 6. EXCESS RETURNS
# ============================================================

# Arithmetic difference between cumulative
# returns, expressed in percentage points.

excess = pd.DataFrame(
    index=comparators
)

for label, period in periods.items():

    cumulative = (
        normalized.iloc[-1]
        / normalized.iloc[-period - 1]
        - 1
    ) * 100

    for asset in comparators:

        excess.loc[asset, label] = (
            cumulative["Nexi"]
            - cumulative[asset]
        )

previous_year_normalized = normalized[
    normalized.index.year < current_year
]

ytd = (
    normalized.iloc[-1]
    / previous_year_normalized.iloc[-1]
    - 1
) * 100

for asset in comparators:

    excess.loc[asset, "YTD"] = (
        ytd["Nexi"] - ytd[asset]
    )

excess = excess[
    ["1W", "1M", "3M", "6M", "YTD", "1Y"]
]

excess.index.name = "Comparator"

print("\nNEXI EXCESS RETURNS (PERCENTAGE POINTS)")
print("=" * 65)
print(excess.round(4).to_string())

excess.to_csv(
    DATA / "nexi_excess_returns.csv"
)

excess.to_latex(
    TABLES / "nexi_excess_returns.tex",
    float_format="%.2f",
    escape=True
)


# ============================================================
# 7. RELATIVE MOMENTUM
# ============================================================

# Percentage change in relative strength ratios.

momentum = pd.DataFrame(
    index=relative.index
)

momentum_summary = []

for asset in comparators:

    ratio = relative[f"Nexi_vs_{asset}"]

    result = {
        "Comparator": asset
    }

    for period in [21, 63, 126]:

        column = f"{asset}_Momentum_{period}"

        momentum[column] = (
            ratio.pct_change(period) * 100
        )

        result[f"Momentum_{period}_Pct"] = (
            momentum[column].iloc[-1]
        )

    momentum_summary.append(result)

momentum_summary = pd.DataFrame(
    momentum_summary
)

print("\nRELATIVE MOMENTUM (%)")
print("=" * 65)

print(
    momentum_summary.round(4)
    .to_string(index=False)
)

momentum.to_csv(
    DATA / "nexi_relative_momentum.csv"
)

momentum_summary.to_csv(
    DATA / "nexi_relative_momentum_summary.csv",
    index=False
)

momentum_summary.to_latex(
    TABLES / "nexi_relative_momentum_summary.tex",
    index=False,
    float_format="%.2f",
    escape=True
)


# ============================================================
# 8. ROLLING CORRELATIONS
# ============================================================

correlations = pd.DataFrame(
    index=returns.index
)

correlation_summary = []

for asset in comparators:

    result = {
        "Comparator": asset,
        "Full_Sample": returns["Nexi"].corr(
            returns[asset]
        )
    }

    for period in [21, 63, 126, 252]:

        column = f"{asset}_Corr_{period}"

        correlations[column] = (
            returns["Nexi"]
            .rolling(period)
            .corr(returns[asset])
        )

        result[f"Correlation_{period}"] = (
            correlations[column].iloc[-1]
        )

    correlation_summary.append(result)

correlation_summary = pd.DataFrame(
    correlation_summary
)

print("\nROLLING CORRELATIONS")
print("=" * 65)

print(
    correlation_summary.round(4)
    .to_string(index=False)
)

correlations.to_csv(
    DATA / "nexi_relative_rolling_correlations.csv"
)

correlation_summary.to_csv(
    DATA / "nexi_relative_correlation_summary.csv",
    index=False
)

correlation_summary.to_latex(
    TABLES / "nexi_relative_correlation_summary.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 9. UPSIDE AND DOWNSIDE MARKET CAPTURE
# ============================================================

# Daily arithmetic capture:
# Mean Nexi return on benchmark up/down days
# divided by mean benchmark return on those days.

capture_results = []

samples = {
    "Full Sample": returns,
    "Last 252 Days": returns.tail(252),
    "Last 63 Days": returns.tail(63)
}

for label, sample in samples.items():

    for benchmark in ["FTSE_MIB", "Peer_Basket"]:

        up = sample[sample[benchmark] > 0]
        down = sample[sample[benchmark] < 0]

        up_capture = (
            up["Nexi"].mean()
            / up[benchmark].mean()
            * 100
        ) if len(up) else np.nan

        down_capture = (
            down["Nexi"].mean()
            / down[benchmark].mean()
            * 100
        ) if len(down) else np.nan

        capture_results.append({
            "Sample": label,
            "Benchmark": benchmark,
            "Up_Days": len(up),
            "Down_Days": len(down),
            "Upside_Capture_Pct": up_capture,
            "Downside_Capture_Pct": down_capture
        })

capture = pd.DataFrame(capture_results)

print("\nDAILY UPSIDE AND DOWNSIDE CAPTURE")
print("=" * 65)
print(capture.round(4).to_string(index=False))

capture.to_csv(
    DATA / "nexi_market_capture.csv",
    index=False
)

capture.to_latex(
    TABLES / "nexi_market_capture.tex",
    index=False,
    float_format="%.2f",
    escape=True
)


# ============================================================
# 10. PERFORMANCE RANKINGS
# ============================================================

rankings = performance.rank(
    axis=0,
    ascending=False,
    method="min"
).astype(int)

print("\nPERFORMANCE RANKINGS")
print("=" * 65)
print("Rank 1 = Best performance")
print(rankings.to_string())

rankings.to_csv(
    DATA / "nexi_performance_rankings.csv"
)

rankings.to_latex(
    TABLES / "nexi_performance_rankings.tex",
    escape=True
)


# ============================================================
# 11. PEER BASKET PERFORMANCE
# ============================================================

basket_summary = []

for label, period in periods.items():

    cumulative = (
        normalized.iloc[-1]
        / normalized.iloc[-period - 1]
        - 1
    ) * 100

    basket_summary.append({
        "Period": label,
        "Nexi_Return_Pct": cumulative["Nexi"],
        "Peer_Return_Pct": cumulative["Peer_Basket"],
        "Excess_Return_PP":
            cumulative["Nexi"]
            - cumulative["Peer_Basket"]
    })

basket_summary.append({
    "Period": "YTD",
    "Nexi_Return_Pct": ytd["Nexi"],
    "Peer_Return_Pct": ytd["Peer_Basket"],
    "Excess_Return_PP":
        ytd["Nexi"] - ytd["Peer_Basket"]
})

basket_summary = pd.DataFrame(basket_summary)

print("\nNEXI VS EQUAL-WEIGHTED PEER BASKET")
print("=" * 65)
print(basket_summary.round(4).to_string(index=False))

basket_summary.to_csv(
    DATA / "nexi_peer_basket_performance.csv",
    index=False
)

basket_summary.to_latex(
    TABLES / "nexi_peer_basket_performance.tex",
    index=False,
    float_format="%.2f",
    escape=True
)


# ============================================================
# 12. CHART SETTINGS
# ============================================================

colors = {
    "Nexi": "#152D4F",
    "FTSE_MIB": "#888888",
    "Adyen": "#16803C",
    "Worldline": "#C62828",
    "Peer_Basket": "#D99A26"
}


def save_chart(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 13. ONE-YEAR COMPARATIVE PERFORMANCE
# ============================================================

recent = normalized.tail(253)

recent = recent.div(
    recent.iloc[0]
) * 100

fig, ax = plt.subplots(figsize=(13, 7))

for asset in assets:

    ax.plot(
        recent.index,
        recent[asset],
        color=colors[asset],
        linewidth=2 if asset == "Nexi" else 1.3,
        label=asset.replace("_", " ")
    )

ax.axhline(
    100,
    color="gray",
    linestyle="--"
)

ax.set_title("Nexi - One-Year Comparative Performance")
ax.set_ylabel("Indexed Performance (Base = 100)")
ax.legend()

save_chart(
    fig,
    "nexi_one_year_comparative_performance.png"
)


# ============================================================
# 14. MULTI-PERIOD PERFORMANCE CHART
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

performance.T.plot(
    kind="bar",
    ax=ax,
    color=[colors[a] for a in assets],
    width=0.8
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_title("Nexi - Multi-Period Performance")
ax.set_ylabel("Return (%)")
ax.set_xlabel("Period")
ax.tick_params(axis="x", rotation=0)
ax.legend()

save_chart(
    fig,
    "nexi_multi_period_performance.png"
)


# ============================================================
# 15. RELATIVE STRENGTH CHART
# ============================================================

recent_relative = relative.tail(253)

recent_relative = recent_relative.div(
    recent_relative.iloc[0]
) * 100

fig, ax = plt.subplots(figsize=(13, 7))

for asset in comparators:

    ax.plot(
        recent_relative.index,
        recent_relative[f"Nexi_vs_{asset}"],
        color=colors[asset],
        label=f"Nexi vs {asset.replace('_', ' ')}"
    )

ax.axhline(
    100,
    color="black",
    linestyle="--"
)

ax.set_title("Nexi - Relative Strength")
ax.set_ylabel("Relative Performance (Base = 100)")
ax.legend()

save_chart(
    fig,
    "nexi_relative_strength.png"
)


# ============================================================
# 16. EXCESS RETURNS HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(12, 5))

values = excess.to_numpy()

limit = max(
    np.abs(values).max(),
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
    range(len(excess.columns))
)

ax.set_xticklabels(excess.columns)

ax.set_yticks(
    range(len(excess.index))
)

ax.set_yticklabels([
    name.replace("_", " ")
    for name in excess.index
])

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        ax.text(
            j,
            i,
            f"{values[i, j]:+.1f}",
            ha="center",
            va="center",
            color="black"
        )

fig.colorbar(
    image,
    ax=ax,
    label="Excess Return (Percentage Points)"
)

ax.set_title("Nexi - Relative Performance Heatmap")

save_chart(
    fig,
    "nexi_excess_return_heatmap.png"
)


# ============================================================
# 17. RELATIVE MOMENTUM CHART
# ============================================================

recent_momentum = momentum.tail(252)

fig, ax = plt.subplots(figsize=(13, 6))

for asset in comparators:

    ax.plot(
        recent_momentum.index,
        recent_momentum[f"{asset}_Momentum_63"],
        color=colors[asset],
        label=asset.replace("_", " ")
    )

ax.axhline(
    0,
    color="black",
    linestyle="--"
)

ax.set_title("Nexi - 63-Day Relative Momentum")
ax.set_ylabel("Relative Momentum (%)")
ax.legend()

save_chart(
    fig,
    "nexi_relative_momentum.png"
)


# ============================================================
# 18. NEXI VS PEER BASKET
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    recent.index,
    recent["Nexi"],
    color=colors["Nexi"],
    linewidth=2,
    label="Nexi"
)

ax.plot(
    recent.index,
    recent["Peer_Basket"],
    color=colors["Peer_Basket"],
    linewidth=2,
    label="Equal-Weighted Peer Basket"
)

ax.axhline(
    100,
    color="gray",
    linestyle="--"
)

ax.set_title("Nexi vs European Payments Peer Basket")
ax.set_ylabel("Indexed Performance (Base = 100)")
ax.legend()

save_chart(
    fig,
    "nexi_vs_peer_basket.png"
)


# ============================================================
# 19. ROLLING CORRELATION CHART
# ============================================================

recent_corr = correlations.tail(252)

fig, ax = plt.subplots(figsize=(13, 6))

for asset in comparators:

    ax.plot(
        recent_corr.index,
        recent_corr[f"{asset}_Corr_63"],
        color=colors[asset],
        label=asset.replace("_", " ")
    )

ax.axhline(
    0,
    color="black",
    linestyle="--"
)

ax.set_ylim(-1, 1)

ax.set_title("Nexi - 63-Day Rolling Correlations")
ax.set_ylabel("Correlation")
ax.legend()

save_chart(
    fig,
    "nexi_relative_rolling_correlations.png"
)


# ============================================================
# 20. MARKET CAPTURE CHART
# ============================================================

market_capture = capture[
    capture["Benchmark"] == "FTSE_MIB"
].set_index("Sample")

fig, ax = plt.subplots(figsize=(11, 6))

market_capture[
    ["Upside_Capture_Pct", "Downside_Capture_Pct"]
].plot(
    kind="bar",
    ax=ax,
    color=["#16803C", "#C62828"]
)

ax.axhline(
    100,
    color="black",
    linestyle="--",
    label="Benchmark = 100%"
)

ax.set_title("Nexi - FTSE MIB Market Capture")
ax.set_ylabel("Capture (%)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=0)
ax.legend()

save_chart(
    fig,
    "nexi_market_capture.png"
)


# ============================================================
# 21. PERFORMANCE RANKING HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

image = ax.imshow(
    rankings.to_numpy(),
    cmap="RdYlGn_r",
    vmin=1,
    vmax=len(assets),
    aspect="auto"
)

ax.set_xticks(
    range(len(rankings.columns))
)

ax.set_xticklabels(rankings.columns)

ax.set_yticks(
    range(len(rankings.index))
)

ax.set_yticklabels([
    name.replace("_", " ")
    for name in rankings.index
])

for i in range(rankings.shape[0]):

    for j in range(rankings.shape[1]):

        ax.text(
            j,
            i,
            str(rankings.iloc[i, j]),
            ha="center",
            va="center",
            fontweight="bold"
        )

fig.colorbar(
    image,
    ax=ax,
    ticks=[1, 2, 3, 4],
    label="Rank (1 = Best)"
)

ax.set_title("Nexi - Comparative Performance Rankings")

save_chart(
    fig,
    "nexi_performance_rankings.png"
)


# ============================================================
# 22. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("RELATIVE STRENGTH ANALYSIS COMPLETED")
print("=" * 65)

print("Figures generated: 9")
print("Processed data:", DATA)
print("Figures:", FIGURES)
print("Tables:", TABLES)

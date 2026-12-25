
# ============================================================
# NEXI EQUITY RESEARCH
# 07 - PRICE ACTION AND KEY MARKET LEVELS
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf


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
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(
    DATA / "Nexi_clean.csv",
    parse_dates=["Date"]
)

df = df.sort_values("Date").set_index("Date")

assert df.index.is_unique
assert (df["Close"] > 0).all()
assert (df["High"] >= df["Low"]).all()

# Adjust historical OHLC prices for corporate actions.
# The latest adjusted price is expressed on the current
# market-price scale.

factor = df["Adj Close"] / df["Close"]

ohlc = pd.DataFrame(index=df.index)

for column in ["Open", "High", "Low", "Close"]:
    ohlc[column] = df[column] * factor

ohlc["Volume"] = df["Volume"]

price = ohlc["Close"]
current_price = price.iloc[-1]

print("\nNEXI PRICE ACTION ANALYSIS")
print("=" * 60)
print("Date:", df.index[-1].date())
print("Observations:", len(df))
print("Current market price:", round(df["Close"].iloc[-1], 4))
print("Adjusted closing price:", round(current_price, 4))


# ============================================================
# 3. HISTORICAL PRICE RANGES
# ============================================================

range_results = []

for period in [20, 50, 100, 252]:

    sample = ohlc.tail(period)

    highest = sample["High"].max()
    lowest = sample["Low"].min()

    position = (
        (current_price - lowest)
        / (highest - lowest)
        * 100
    ) if highest > lowest else np.nan

    range_results.append({
        "Trading_Days": period,
        "High": highest,
        "High_Date": sample["High"].idxmax().date(),
        "Low": lowest,
        "Low_Date": sample["Low"].idxmin().date(),
        "Distance_From_High_Pct":
            (current_price / highest - 1) * 100,
        "Distance_From_Low_Pct":
            (current_price / lowest - 1) * 100,
        "Range_Position_Pct": position
    })

ranges = pd.DataFrame(range_results)

print("\nHISTORICAL PRICE RANGES")
print("=" * 60)
print(ranges.round(4).to_string(index=False))

ranges.to_csv(
    DATA / "nexi_price_ranges.csv",
    index=False
)

ranges.to_latex(
    TABLES / "nexi_price_ranges.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 4. SWING HIGHS AND SWING LOWS
# ============================================================

# A swing is confirmed using five trading days
# before and five trading days after the pivot.

window = 5

swing_high = (
    ohlc["High"]
    == ohlc["High"].rolling(
        2 * window + 1,
        center=True
    ).max()
)

swing_low = (
    ohlc["Low"]
    == ohlc["Low"].rolling(
        2 * window + 1,
        center=True
    ).min()
)

df["Swing_High"] = ohlc["High"].where(swing_high)
df["Swing_Low"] = ohlc["Low"].where(swing_low)

swings = []

for column, label in [
    ("Swing_High", "High"),
    ("Swing_Low", "Low")
]:

    for date, value in df[column].dropna().items():

        location = df.index.get_loc(date)

        swings.append({
            "Pivot_Date": date,
            "Confirmation_Date":
                df.index[location + window],
            "Type": label,
            "Price": value
        })

swings = pd.DataFrame(swings).sort_values(
    "Pivot_Date"
)

swings.to_csv(
    DATA / "nexi_swing_points.csv",
    index=False
)

print("\nLATEST CONFIRMED SWING POINTS")
print("=" * 60)
print(swings.tail(10).round(4).to_string(index=False))


# ============================================================
# 5. SUPPORT AND RESISTANCE ZONES
# ============================================================

# Use confirmed swing points from the last
# 252 trading sessions.
#
# Cluster nearby pivot prices using a 1.5%
# price tolerance.

recent_swings = swings[
    swings["Pivot_Date"] >= df.index[-252]
].copy()

tolerance = 0.015

clusters = []

for value in sorted(recent_swings["Price"]):

    if not clusters:
        clusters.append([value])
        continue

    center = np.median(clusters[-1])

    if abs(value / center - 1) <= tolerance:
        clusters[-1].append(value)
    else:
        clusters.append([value])

levels = []

for cluster in clusters:

    if len(cluster) < 2:
        continue

    level = np.median(cluster)

    levels.append({
        "Level": level,
        "Zone_Low": min(cluster),
        "Zone_High": max(cluster),
        "Pivot_Count": len(cluster),
        "Type": (
            "Support"
            if level < current_price
            else "Resistance"
        ),
        "Distance_Pct":
            (level / current_price - 1) * 100
    })

levels = pd.DataFrame(
    levels,
    columns=[
        "Level",
        "Zone_Low",
        "Zone_High",
        "Pivot_Count",
        "Type",
        "Distance_Pct"
    ]
)

support = levels[
    levels["Type"] == "Support"
].sort_values(
    "Level", ascending=False
).head(3)

resistance = levels[
    levels["Type"] == "Resistance"
].sort_values(
    "Level"
).head(3)

key_levels = pd.concat(
    [support, resistance],
    ignore_index=True
)

print("\nKEY SUPPORT AND RESISTANCE ZONES")
print("=" * 60)
print(key_levels.round(4).to_string(index=False))

levels.to_csv(
    DATA / "nexi_all_price_levels.csv",
    index=False
)

key_levels.to_csv(
    DATA / "nexi_key_price_levels.csv",
    index=False
)

key_levels.to_latex(
    TABLES / "nexi_key_price_levels.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 6. FIBONACCI RETRACEMENT
# ============================================================

# Use the highest and lowest prices during
# the latest 252 trading sessions.

annual = ohlc.tail(252)

high = annual["High"].max()
low = annual["Low"].min()

high_date = annual["High"].idxmax()
low_date = annual["Low"].idxmin()

price_range = high - low

ratios = [
    0.000,
    0.236,
    0.382,
    0.500,
    0.618,
    0.786,
    1.000
]

if low_date < high_date:

    direction = "Upward range"

    fib_prices = [
        high - ratio * price_range
        for ratio in ratios
    ]

else:

    direction = "Downward range"

    fib_prices = [
        low + ratio * price_range
        for ratio in ratios
    ]

fib = pd.DataFrame({
    "Retracement_Pct": np.array(ratios) * 100,
    "Price_Level": fib_prices
})

fib["Distance_Pct"] = (
    fib["Price_Level"] / current_price - 1
) * 100

print("\nFIBONACCI RETRACEMENT")
print("=" * 60)
print("Range direction:", direction)
print("Range high:", round(high, 4), high_date.date())
print("Range low:", round(low, 4), low_date.date())
print(fib.round(4).to_string(index=False))

fib.to_csv(
    DATA / "nexi_fibonacci_levels.csv",
    index=False
)

fib.to_latex(
    TABLES / "nexi_fibonacci_levels.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 7. BREAKOUTS AND BREAKDOWNS
# ============================================================

# Previous 20-day and 50-day trading ranges.
# Shift by one day to exclude today's information.

for period in [20, 50]:

    upper = ohlc["High"].rolling(period).max().shift(1)
    lower = ohlc["Low"].rolling(period).min().shift(1)

    df[f"Prior_High_{period}"] = upper
    df[f"Prior_Low_{period}"] = lower

    df[f"Breakout_{period}"] = price > upper
    df[f"Breakdown_{period}"] = price < lower

breakout_summary = pd.DataFrame({
    "Period": [20, 50],
    "Breakouts": [
        df["Breakout_20"].sum(),
        df["Breakout_50"].sum()
    ],
    "Breakdowns": [
        df["Breakdown_20"].sum(),
        df["Breakdown_50"].sum()
    ],
    "Latest_Upper_Level": [
        df["Prior_High_20"].iloc[-1],
        df["Prior_High_50"].iloc[-1]
    ],
    "Latest_Lower_Level": [
        df["Prior_Low_20"].iloc[-1],
        df["Prior_Low_50"].iloc[-1]
    ]
})

print("\nBREAKOUT AND BREAKDOWN ANALYSIS")
print("=" * 60)
print(breakout_summary.round(4).to_string(index=False))

breakout_summary.to_csv(
    DATA / "nexi_breakout_summary.csv",
    index=False
)

breakout_summary.to_latex(
    TABLES / "nexi_breakout_summary.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 8. OVERNIGHT PRICE GAPS
# ============================================================

df["Gap_Pct"] = (
    ohlc["Open"] / price.shift(1) - 1
) * 100

df["Gap_Up"] = df["Gap_Pct"] >= 2
df["Gap_Down"] = df["Gap_Pct"] <= -2

gaps = df.loc[
    df["Gap_Up"] | df["Gap_Down"],
    ["Open", "Close", "Gap_Pct", "Volume"]
].copy()

gaps["Adjusted_Open"] = ohlc["Open"]
gaps["Previous_Adjusted_Close"] = price.shift(1)

gaps["Absolute_Gap"] = gaps["Gap_Pct"].abs()

gaps = gaps.sort_values(
    "Absolute_Gap",
    ascending=False
)

gaps.to_csv(
    DATA / "nexi_price_gaps.csv"
)

print("\nOVERNIGHT PRICE GAPS")
print("=" * 60)
print("Gap-ups of at least 2%:", df["Gap_Up"].sum())
print("Gap-downs of at least 2%:", df["Gap_Down"].sum())

print("\nTEN LARGEST OVERNIGHT GAPS")
print(
    gaps[
        ["Gap_Pct", "Volume"]
    ].head(10).round(4).to_string()
)


# ============================================================
# 9. PRICE CONSOLIDATION
# ============================================================

df["Range_High_20"] = (
    ohlc["High"].rolling(20).max()
)

df["Range_Low_20"] = (
    ohlc["Low"].rolling(20).min()
)

df["Range_Width_20_Pct"] = (
    (
        df["Range_High_20"]
        - df["Range_Low_20"]
    ) / price
) * 100

# Define compression relative to the historical
# distribution over the previous 252 sessions.

df["Compression_Threshold"] = (
    df["Range_Width_20_Pct"]
    .rolling(252, min_periods=252)
    .quantile(0.20)
    .shift(1)
)

df["Consolidation"] = (
    df["Range_Width_20_Pct"]
    <= df["Compression_Threshold"]
)

print("\nPRICE CONSOLIDATION")
print("=" * 60)

print(
    "Current 20-day range width (%):",
    round(df["Range_Width_20_Pct"].iloc[-1], 4)
)

print(
    "Compression threshold (%):",
    round(df["Compression_Threshold"].iloc[-1], 4)
)

print(
    "Current consolidation:",
    df["Consolidation"].iloc[-1]
)


# ============================================================
# 10. EXPORT COMPLETE DATASET
# ============================================================

df.to_csv(
    DATA / "Nexi_price_action.csv"
)


# ============================================================
# 11. CANDLESTICK CHART
# ============================================================

market_colors = mpf.make_marketcolors(
    up="#16803C",
    down="#C62828",
    edge="inherit",
    wick="inherit",
    volume="inherit"
)

style = mpf.make_mpf_style(
    marketcolors=market_colors,
    gridstyle=":",
    facecolor="white"
)

recent = ohlc.tail(120)

mpf.plot(
    recent,
    type="candle",
    style=style,
    volume=True,
    mav=(20, 50),
    figsize=(14, 8),
    title="Nexi - Daily Price Action",
    ylabel="Adjusted Price (EUR)",
    savefig=dict(
        fname=str(
            FIGURES / "nexi_candlestick.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
)


# ============================================================
# 12. SUPPORT AND RESISTANCE CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7))

ax.plot(
    annual.index,
    annual["Close"],
    color="black",
    linewidth=1.5,
    label="Nexi"
)

for _, row in key_levels.iterrows():

    color = (
        "green"
        if row["Type"] == "Support"
        else "red"
    )

    ax.axhspan(
        row["Zone_Low"],
        row["Zone_High"],
        color=color,
        alpha=0.10
    )

    ax.axhline(
        row["Level"],
        color=color,
        linestyle="--",
        linewidth=1
    )

    ax.annotate(
        f'{row["Level"]:.3f}',
        xy=(1, row["Level"]),
        xycoords=("axes fraction", "data"),
        xytext=(5, 0),
        textcoords="offset points",
        color=color,
        va="center"
    )

ax.set_title("Nexi - Support and Resistance Zones")
ax.set_ylabel("Adjusted Price (EUR)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "nexi_support_resistance.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 13. FIBONACCI CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7))

ax.plot(
    annual.index,
    annual["Close"],
    color="black",
    linewidth=1.5
)

for _, row in fib.iterrows():

    ax.axhline(
        row["Price_Level"],
        linestyle="--",
        alpha=0.7
    )

    ax.annotate(
        f'{row["Retracement_Pct"]:.1f}% '
        f'({row["Price_Level"]:.3f})',
        xy=(1, row["Price_Level"]),
        xycoords=("axes fraction", "data"),
        xytext=(5, 0),
        textcoords="offset points",
        va="center"
    )

ax.set_title("Nexi - Fibonacci Retracement")
ax.set_ylabel("Adjusted Price (EUR)")

fig.tight_layout()

fig.savefig(
    FIGURES / "nexi_fibonacci.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 14. SWING POINTS CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    annual.index,
    annual["Close"],
    color="black",
    label="Nexi"
)

highs = recent_swings[
    recent_swings["Type"] == "High"
]

lows = recent_swings[
    recent_swings["Type"] == "Low"
]

ax.scatter(
    highs["Pivot_Date"],
    highs["Price"],
    marker="v",
    color="red",
    label="Swing High"
)

ax.scatter(
    lows["Pivot_Date"],
    lows["Price"],
    marker="^",
    color="green",
    label="Swing Low"
)

ax.set_title("Nexi - Market Structure and Swing Points")
ax.set_ylabel("Adjusted Price (EUR)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "nexi_swing_points.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. BREAKOUT CHART
# ============================================================

recent_df = df.tail(252)

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    annual.index,
    annual["Close"],
    color="black",
    label="Nexi"
)

ax.plot(
    recent_df.index,
    recent_df["Prior_High_20"],
    linestyle="--",
    color="green",
    label="Previous 20-day High"
)

ax.plot(
    recent_df.index,
    recent_df["Prior_Low_20"],
    linestyle="--",
    color="red",
    label="Previous 20-day Low"
)

up = recent_df["Breakout_20"]
down = recent_df["Breakdown_20"]

ax.scatter(
    recent_df.index[up],
    annual.loc[up, "Close"],
    marker="^",
    color="green",
    label="Breakout"
)

ax.scatter(
    recent_df.index[down],
    annual.loc[down, "Close"],
    marker="v",
    color="red",
    label="Breakdown"
)

ax.set_title("Nexi - 20-Day Breakouts and Breakdowns")
ax.set_ylabel("Adjusted Price (EUR)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "nexi_breakouts.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 16. PRICE GAP CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

colors = np.where(
    recent_df["Gap_Pct"] >= 0,
    "green",
    "red"
)

ax.bar(
    recent_df.index,
    recent_df["Gap_Pct"],
    color=colors,
    alpha=0.7
)

ax.axhline(2, linestyle="--", color="green")
ax.axhline(-2, linestyle="--", color="red")
ax.axhline(0, color="black", linewidth=0.8)

ax.set_title("Nexi - Overnight Price Gaps")
ax.set_ylabel("Overnight Gap (%)")

fig.tight_layout()

fig.savefig(
    FIGURES / "nexi_price_gaps.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 17. CONSOLIDATION CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    recent_df.index,
    recent_df["Range_Width_20_Pct"],
    label="20-day Range Width"
)

ax.plot(
    recent_df.index,
    recent_df["Compression_Threshold"],
    linestyle="--",
    label="Compression Threshold"
)

ax.fill_between(
    recent_df.index,
    0,
    recent_df["Range_Width_20_Pct"],
    where=recent_df["Consolidation"],
    color="orange",
    alpha=0.25,
    label="Consolidation"
)

ax.set_title("Nexi - Price Consolidation")
ax.set_ylabel("Range Width (%)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "nexi_consolidation.png",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("PRICE ACTION ANALYSIS COMPLETED")
print("=" * 60)

print("Figures generated: 7")
print("Processed data:", DATA)
print("Figures:", FIGURES)
print("Tables:", TABLES)

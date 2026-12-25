
# ============================================================
# NEXI EQUITY RESEARCH
# 06 - TECHNICAL ANALYSIS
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
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "legend.fontsize": 9
})


# ============================================================
# 2. LOAD NEXI DATA
# ============================================================

df = pd.read_csv(
    DATA / "Nexi_clean.csv",
    parse_dates=["Date"]
)

df = df.sort_values("Date").set_index("Date")

assert df.index.is_unique, "Duplicate trading dates"
assert (df["Close"] > 0).all(), "Invalid closing prices"

print("\nNEXI TECHNICAL ANALYSIS")
print("=" * 60)

print("Observations:", len(df))
print("Start date:", df.index.min().date())
print("End date:", df.index.max().date())


# ============================================================
# 3. ADJUSTED PRICE SERIES
# ============================================================

adjustment = df["Adj Close"] / df["Close"]

df["Adj_Open"] = df["Open"] * adjustment
df["Adj_High"] = df["High"] * adjustment
df["Adj_Low"] = df["Low"] * adjustment

price = df["Adj Close"]
high = df["Adj_High"]
low = df["Adj_Low"]
volume = df["Volume"]


# ============================================================
# 4. SIMPLE MOVING AVERAGES
# ============================================================

for window in [20, 50, 200]:

    df[f"SMA_{window}"] = (
        price.rolling(window).mean()
    )


# ============================================================
# 5. EXPONENTIAL MOVING AVERAGES
# ============================================================

for window in [12, 26]:

    df[f"EMA_{window}"] = price.ewm(
        span=window,
        adjust=False,
        min_periods=window
    ).mean()


# ============================================================
# 6. WILDER SMOOTHING
# ============================================================

def wilder_average(series, period=14):

    valid = series.dropna()

    result = pd.Series(
        np.nan,
        index=series.index,
        dtype=float
    )

    if len(valid) < period:
        return result

    seed = valid.iloc[:period].mean()

    seeded = valid.iloc[period - 1:].copy()
    seeded.iloc[0] = seed

    smoothed = seeded.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    result.loc[smoothed.index] = smoothed

    return result


# ============================================================
# 7. RELATIVE STRENGTH INDEX
# ============================================================

delta = price.diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

average_gain = wilder_average(gain, 14)
average_loss = wilder_average(loss, 14)

rs = average_gain / average_loss

df["RSI_14"] = 100 - (100 / (1 + rs))

df.loc[
    (average_loss == 0) & (average_gain > 0),
    "RSI_14"
] = 100

df.loc[
    (average_loss == 0) & (average_gain == 0),
    "RSI_14"
] = 50


# ============================================================
# 8. MACD
# ============================================================

df["MACD"] = df["EMA_12"] - df["EMA_26"]

df["MACD_Signal"] = df["MACD"].ewm(
    span=9,
    adjust=False,
    min_periods=9
).mean()

df["MACD_Histogram"] = (
    df["MACD"] - df["MACD_Signal"]
)


# ============================================================
# 9. BOLLINGER BANDS
# ============================================================

df["BB_Middle"] = price.rolling(20).mean()

rolling_std = price.rolling(20).std(ddof=0)

df["BB_Upper"] = (
    df["BB_Middle"] + 2 * rolling_std
)

df["BB_Lower"] = (
    df["BB_Middle"] - 2 * rolling_std
)

df["BB_Width"] = (
    (df["BB_Upper"] - df["BB_Lower"])
    / df["BB_Middle"]
) * 100

df["BB_Percent_B"] = (
    (price - df["BB_Lower"])
    / (df["BB_Upper"] - df["BB_Lower"])
)


# ============================================================
# 10. AVERAGE TRUE RANGE
# ============================================================

previous_close = price.shift(1)

true_range = pd.concat(
    [
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ],
    axis=1
).max(axis=1)

df["True_Range"] = true_range

df["ATR_14"] = wilder_average(
    true_range, 14
)

df["ATR_Percent"] = (
    df["ATR_14"] / price
) * 100


# ============================================================
# 11. AVERAGE DIRECTIONAL INDEX
# ============================================================

up_move = high.diff()
down_move = -low.diff()

plus_dm = pd.Series(
    np.where(
        (up_move > down_move) & (up_move > 0),
        up_move,
        0.0
    ),
    index=df.index
)

minus_dm = pd.Series(
    np.where(
        (down_move > up_move) & (down_move > 0),
        down_move,
        0.0
    ),
    index=df.index
)

plus_dm.iloc[0] = np.nan
minus_dm.iloc[0] = np.nan

adx_atr = wilder_average(
    true_range.where(price.shift(1).notna()), 14
)

df["Plus_DI"] = (
    100 * wilder_average(plus_dm, 14)
    / adx_atr
)

df["Minus_DI"] = (
    100 * wilder_average(minus_dm, 14)
    / adx_atr
)

di_sum = df["Plus_DI"] + df["Minus_DI"]

dx = (
    100
    * (df["Plus_DI"] - df["Minus_DI"]).abs()
    / di_sum.replace(0, np.nan)
)

dx = dx.mask(di_sum == 0, 0)

df["ADX_14"] = wilder_average(dx, 14)


# ============================================================
# 12. ON-BALANCE VOLUME
# ============================================================

direction = np.sign(price.diff()).fillna(0)

df["OBV"] = (direction * volume).cumsum()

df["OBV_SMA_20"] = (
    df["OBV"].rolling(20).mean()
)


# ============================================================
# 13. RATE OF CHANGE
# ============================================================

for window in [10, 20]:

    df[f"ROC_{window}"] = (
        price / price.shift(window) - 1
    ) * 100


# ============================================================
# 14. EXPORT TECHNICAL DATA
# ============================================================

df.to_csv(
    DATA / "Nexi_technical_indicators.csv"
)

indicators = [
    "Close",
    "Adj Close",
    "SMA_20",
    "SMA_50",
    "SMA_200",
    "EMA_12",
    "EMA_26",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "BB_Upper",
    "BB_Middle",
    "BB_Lower",
    "BB_Width",
    "BB_Percent_B",
    "ATR_14",
    "ATR_Percent",
    "ADX_14",
    "Plus_DI",
    "Minus_DI",
    "OBV",
    "ROC_10",
    "ROC_20"
]

latest = df.iloc[-1][indicators]

summary = latest.rename("Value").to_frame()
summary.index.name = "Indicator"

summary.to_csv(
    DATA / "technical_indicators_summary.csv"
)

summary.to_latex(
    TABLES / "technical_indicators_summary.tex",
    float_format="%.4f",
    escape=True
)

print("\nLATEST TECHNICAL INDICATORS")
print("Date:", df.index[-1].date())
print("=" * 60)
print(summary.round(4).to_string())


# ============================================================
# 15. CHART SETTINGS
# ============================================================

recent = df.loc[
    df.index.max() - pd.DateOffset(years=1):
].copy()


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 16. MOVING AVERAGES
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    recent.index,
    recent["Adj Close"],
    label="Nexi",
    color="black",
    linewidth=1.5
)

for window in [20, 50, 200]:

    plt.plot(
        recent.index,
        recent[f"SMA_{window}"],
        label=f"SMA {window}"
    )

plt.title("Nexi - Price and Moving Averages")
plt.ylabel("Adjusted Price (EUR)")
plt.legend()

save_figure("nexi_moving_averages.png")


# ============================================================
# 17. RSI
# ============================================================

plt.figure(figsize=(12, 4))

plt.plot(
    recent.index,
    recent["RSI_14"],
    label="RSI (14)"
)

plt.axhline(70, color="red", linestyle="--")
plt.axhline(30, color="green", linestyle="--")
plt.axhline(50, color="gray", linestyle=":")

plt.ylim(0, 100)

plt.title("Nexi - Relative Strength Index")
plt.ylabel("RSI")
plt.legend()

save_figure("nexi_rsi.png")


# ============================================================
# 18. MACD
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    recent.index,
    recent["MACD"],
    label="MACD"
)

plt.plot(
    recent.index,
    recent["MACD_Signal"],
    label="Signal Line"
)

colors = np.where(
    recent["MACD_Histogram"] >= 0,
    "green",
    "red"
)

plt.bar(
    recent.index,
    recent["MACD_Histogram"],
    color=colors,
    alpha=0.5,
    label="Histogram"
)

plt.axhline(0, color="black", linewidth=0.7)

plt.title("Nexi - MACD")
plt.legend()

save_figure("nexi_macd.png")


# ============================================================
# 19. BOLLINGER BANDS
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    recent.index,
    recent["Adj Close"],
    color="black",
    label="Nexi"
)

plt.plot(
    recent.index,
    recent["BB_Middle"],
    label="SMA 20"
)

plt.plot(
    recent.index,
    recent["BB_Upper"],
    linestyle="--",
    label="Upper Band"
)

plt.plot(
    recent.index,
    recent["BB_Lower"],
    linestyle="--",
    label="Lower Band"
)

plt.fill_between(
    recent.index,
    recent["BB_Lower"],
    recent["BB_Upper"],
    alpha=0.15
)

plt.title("Nexi - Bollinger Bands")
plt.ylabel("Adjusted Price (EUR)")
plt.legend()

save_figure("nexi_bollinger_bands.png")


# ============================================================
# 20. ATR
# ============================================================

plt.figure(figsize=(12, 4))

plt.plot(
    recent.index,
    recent["ATR_Percent"],
    label="Normalized ATR (14)"
)

plt.title("Nexi - Average True Range")
plt.ylabel("ATR / Price (%)")
plt.legend()

save_figure("nexi_atr.png")


# ============================================================
# 21. ADX
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    recent.index,
    recent["ADX_14"],
    color="black",
    label="ADX (14)"
)

plt.plot(
    recent.index,
    recent["Plus_DI"],
    color="green",
    alpha=0.7,
    label="+DI"
)

plt.plot(
    recent.index,
    recent["Minus_DI"],
    color="red",
    alpha=0.7,
    label="-DI"
)

plt.axhline(
    25,
    linestyle="--",
    color="gray",
    label="Trend Threshold"
)

plt.title("Nexi - Average Directional Index")
plt.legend()

save_figure("nexi_adx.png")


# ============================================================
# 22. ON-BALANCE VOLUME
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    recent.index,
    recent["OBV"] / 1e6,
    label="OBV"
)

plt.plot(
    recent.index,
    recent["OBV_SMA_20"] / 1e6,
    label="OBV SMA 20"
)

plt.title("Nexi - On-Balance Volume")
plt.ylabel("Cumulative Volume (Millions)")
plt.legend()

save_figure("nexi_obv.png")


# ============================================================
# 23. RATE OF CHANGE
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    recent.index,
    recent["ROC_10"],
    label="ROC 10"
)

plt.plot(
    recent.index,
    recent["ROC_20"],
    label="ROC 20"
)

plt.axhline(0, color="black", linestyle="--")

plt.title("Nexi - Rate of Change")
plt.ylabel("Price Change (%)")
plt.legend()

save_figure("nexi_roc.png")


# ============================================================
# 24. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("TECHNICAL ANALYSIS COMPLETED")
print("=" * 60)

print("Processed data:", DATA)
print("Figures:", FIGURES)
print("Tables:", TABLES)
print("Total charts generated: 8")

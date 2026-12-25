
# ============================================================
# NEXI EQUITY RESEARCH
# 08 - VOLUME AND LIQUIDITY ANALYSIS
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
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(
    DATA / "Nexi_clean.csv",
    parse_dates=["Date"]
)

df = df.sort_values("Date").set_index("Date")

assert df.index.is_unique
assert (df["Close"] > 0).all()
assert (df["Volume"] >= 0).all()

price = df["Adj Close"]
volume = df["Volume"]

factor = df["Adj Close"] / df["Close"]

df["Adjusted_High"] = df["High"] * factor
df["Adjusted_Low"] = df["Low"] * factor

df["Typical_Price"] = (
    df["Adjusted_High"]
    + df["Adjusted_Low"]
    + price
) / 3

df["Return"] = price.pct_change()

print("\nNEXI VOLUME AND LIQUIDITY ANALYSIS")
print("=" * 65)
print("Date:", df.index[-1].date())
print("Observations:", len(df))
print("Closing price:", round(df["Close"].iloc[-1], 4))
print("Latest volume:", int(volume.iloc[-1]))
print("Zero-volume days:", int((volume == 0).sum()))


# ============================================================
# 3. AVERAGE DAILY VOLUME
# ============================================================

for period in [20, 50, 100, 252]:

    df[f"ADV_{period}"] = (
        volume.rolling(period).mean()
    )

volume_summary = []

for period in [20, 50, 100, 252]:

    sample = volume.tail(period)

    volume_summary.append({
        "Trading_Days": period,
        "Average_Volume": sample.mean(),
        "Median_Volume": sample.median(),
        "Maximum_Volume": sample.max(),
        "Minimum_Volume": sample.min()
    })

volume_summary = pd.DataFrame(volume_summary)

print("\nAVERAGE DAILY VOLUME")
print("=" * 65)
print(volume_summary.round(0).to_string(index=False))

volume_summary.to_csv(
    DATA / "nexi_volume_summary.csv",
    index=False
)

volume_summary.to_latex(
    TABLES / "nexi_volume_summary.tex",
    index=False,
    float_format="%.0f",
    escape=True
)


# ============================================================
# 4. RELATIVE VOLUME
# ============================================================

# Today's volume divided by average volume
# over the preceding 20 or 50 sessions.

for period in [20, 50]:

    baseline = (
        volume.rolling(period).mean().shift(1)
    )

    df[f"RVOL_{period}"] = (
        volume / baseline.replace(0, np.nan)
    )

print("\nRELATIVE VOLUME")
print("=" * 65)

print(
    "Latest RVOL 20:",
    round(df["RVOL_20"].iloc[-1], 4)
)

print(
    "Latest RVOL 50:",
    round(df["RVOL_50"].iloc[-1], 4)
)

print(
    "Sessions with RVOL >= 2:",
    int((df["RVOL_20"] >= 2).sum())
)

print(
    "Sessions with RVOL >= 3:",
    int((df["RVOL_20"] >= 3).sum())
)


# ============================================================
# 5. DAILY TURNOVER
# ============================================================

# Closing price multiplied by trading volume.
# This is a proxy for actual traded monetary value.

df["Turnover_EUR"] = (
    df["Close"] * volume
)

for period in [20, 50, 252]:

    df[f"Average_Turnover_{period}"] = (
        df["Turnover_EUR"].rolling(period).mean()
    )

turnover_summary = []

for period in [20, 50, 252]:

    sample = df["Turnover_EUR"].tail(period)

    turnover_summary.append({
        "Trading_Days": period,
        "Average_Turnover_EUR_M":
            sample.mean() / 1e6,
        "Median_Turnover_EUR_M":
            sample.median() / 1e6,
        "Maximum_Turnover_EUR_M":
            sample.max() / 1e6
    })

turnover_summary = pd.DataFrame(turnover_summary)

print("\nDAILY TURNOVER - EUR MILLIONS")
print("=" * 65)
print(turnover_summary.round(4).to_string(index=False))

turnover_summary.to_csv(
    DATA / "nexi_turnover_summary.csv",
    index=False
)

turnover_summary.to_latex(
    TABLES / "nexi_turnover_summary.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 6. UNUSUAL VOLUME SESSIONS
# ============================================================

df["Volume_Spike"] = df["RVOL_20"] >= 2

spikes = df.loc[
    df["Volume_Spike"],
    [
        "Close",
        "Volume",
        "RVOL_20",
        "Return",
        "Turnover_EUR"
    ]
].copy()

spikes["Return_Pct"] = spikes["Return"] * 100

spikes = spikes.sort_values(
    "RVOL_20",
    ascending=False
)

spikes.to_csv(
    DATA / "nexi_volume_spikes.csv"
)

print("\nTEN LARGEST RELATIVE VOLUME SPIKES")
print("=" * 65)

print(
    spikes[
        [
            "Close",
            "Volume",
            "RVOL_20",
            "Return_Pct"
        ]
    ].head(10).round(4).to_string()
)


# ============================================================
# 7. MONEY FLOW INDEX - MFI(14)
# ============================================================

typical = df["Typical_Price"]

money_flow = typical * volume

direction = typical.diff()

positive_flow = money_flow.where(
    direction > 0, 0
)

negative_flow = money_flow.where(
    direction < 0, 0
)

positive_flow.iloc[0] = np.nan
negative_flow.iloc[0] = np.nan

positive_sum = positive_flow.rolling(14).sum()
negative_sum = negative_flow.rolling(14).sum()

total_flow = positive_sum + negative_sum

df["MFI_14"] = (
    100 * positive_sum
    / total_flow.replace(0, np.nan)
)

print("\nMONEY FLOW INDEX")
print("=" * 65)

print(
    "Latest MFI(14):",
    round(df["MFI_14"].iloc[-1], 4)
)

print(
    "Overbought sessions (MFI > 80):",
    int((df["MFI_14"] > 80).sum())
)

print(
    "Oversold sessions (MFI < 20):",
    int((df["MFI_14"] < 20).sum())
)


# ============================================================
# 8. ANCHORED VWAP PROXY
# ============================================================

# Daily typical prices are used because
# intraday transaction data are unavailable.

annual = df.tail(252)

anchors = {
    "Annual_Low":
        annual["Adjusted_Low"].idxmin(),

    "Annual_High":
        annual["Adjusted_High"].idxmax(),

    "Year_Start":
        df.index[
            df.index.year == df.index[-1].year
        ][0],

    "Month_Start":
        df.index[
            (df.index.year == df.index[-1].year)
            & (df.index.month == df.index[-1].month)
        ][0]
}

vwap_summary = []

for label, anchor in anchors.items():

    sample = df.loc[anchor:].copy()

    cumulative_value = (
        sample["Typical_Price"]
        * sample["Volume"]
    ).cumsum()

    cumulative_volume = (
        sample["Volume"].cumsum()
    )

    column = f"AVWAP_{label}"

    df[column] = (
        cumulative_value
        / cumulative_volume.replace(0, np.nan)
    )

    latest_vwap = df[column].iloc[-1]

    vwap_summary.append({
        "Anchor": label,
        "Anchor_Date": anchor.date(),
        "AVWAP": latest_vwap,
        "Price_Distance_Pct":
            (price.iloc[-1] / latest_vwap - 1) * 100
    })

vwap_summary = pd.DataFrame(vwap_summary)

print("\nANCHORED VWAP PROXIES")
print("=" * 65)
print(vwap_summary.round(4).to_string(index=False))

vwap_summary.to_csv(
    DATA / "nexi_anchored_vwap.csv",
    index=False
)

vwap_summary.to_latex(
    TABLES / "nexi_anchored_vwap.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 9. VOLUME CONFIRMATION OF BREAKOUTS
# ============================================================

# Compare today's close with the previous
# 20-day and 50-day trading ranges.

confirmation_summary = []

for period in [20, 50]:

    upper = (
        df["Adjusted_High"]
        .rolling(period)
        .max()
        .shift(1)
    )

    lower = (
        df["Adjusted_Low"]
        .rolling(period)
        .min()
        .shift(1)
    )

    breakout = price > upper
    breakdown = price < lower

    # A confirmed event requires volume at
    # least 1.5 times its previous 20-day average.

    high_volume = df["RVOL_20"] >= 1.5

    confirmed_up = breakout & high_volume
    confirmed_down = breakdown & high_volume

    df[f"Breakout_{period}"] = breakout
    df[f"Breakdown_{period}"] = breakdown

    df[f"Confirmed_Breakout_{period}"] = confirmed_up
    df[f"Confirmed_Breakdown_{period}"] = confirmed_down

    confirmation_summary.append({
        "Period": period,
        "Breakouts": int(breakout.sum()),
        "Volume_Confirmed_Breakouts":
            int(confirmed_up.sum()),
        "Breakout_Confirmation_Pct":
            100 * confirmed_up.sum() / breakout.sum()
            if breakout.sum() > 0 else np.nan,
        "Breakdowns": int(breakdown.sum()),
        "Volume_Confirmed_Breakdowns":
            int(confirmed_down.sum()),
        "Breakdown_Confirmation_Pct":
            100 * confirmed_down.sum() / breakdown.sum()
            if breakdown.sum() > 0 else np.nan
    })

confirmation_summary = pd.DataFrame(
    confirmation_summary
)

print("\nVOLUME CONFIRMATION")
print("=" * 65)

print(
    confirmation_summary.round(4)
    .to_string(index=False)
)

confirmation_summary.to_csv(
    DATA / "nexi_volume_confirmation.csv",
    index=False
)

confirmation_summary.to_latex(
    TABLES / "nexi_volume_confirmation.tex",
    index=False,
    float_format="%.4f",
    escape=True
)


# ============================================================
# 10. AMIHUD ILLIQUIDITY PROXY
# ============================================================

# Absolute decimal return divided by estimated
# daily turnover, scaled by one million euros.

df["Amihud"] = (
    df["Return"].abs()
    / df["Turnover_EUR"].replace(0, np.nan)
) * 1e6

for period in [20, 50, 252]:

    df[f"Amihud_{period}"] = (
        df["Amihud"].rolling(period).mean()
    )

print("\nAMIHUD ILLIQUIDITY")
print("=" * 65)

for period in [20, 50, 252]:

    print(
        f"{period}-day Amihud:",
        round(df[f"Amihud_{period}"].iloc[-1], 8)
    )


# ============================================================
# 11. UP-DAY / DOWN-DAY VOLUME
# ============================================================

# This is a directional volume proxy.
# It does not identify actual buyer-initiated
# or seller-initiated transactions.

up_volume = volume.where(
    df["Return"] > 0, 0
)

down_volume = volume.where(
    df["Return"] < 0, 0
)

for period in [20, 50]:

    up_sum = up_volume.rolling(period).sum()
    down_sum = down_volume.rolling(period).sum()

    df[f"Up_Down_Volume_{period}"] = (
        up_sum / down_sum.replace(0, np.nan)
    )

print("\nUP-DAY / DOWN-DAY VOLUME")
print("=" * 65)

print(
    "20-day ratio:",
    round(df["Up_Down_Volume_20"].iloc[-1], 4)
)

print(
    "50-day ratio:",
    round(df["Up_Down_Volume_50"].iloc[-1], 4)
)


# ============================================================
# 12. LATEST MARKET SNAPSHOT
# ============================================================

latest = pd.DataFrame({
    "Indicator": [
        "Close EUR",
        "Daily Volume",
        "ADV 20",
        "ADV 50",
        "ADV 252",
        "RVOL 20",
        "RVOL 50",
        "Daily Turnover EUR M",
        "Average Turnover 20 EUR M",
        "Average Turnover 252 EUR M",
        "MFI 14",
        "Amihud 20",
        "Amihud 252",
        "Up Down Volume 20",
        "Up Down Volume 50"
    ],

    "Value": [
        df["Close"].iloc[-1],
        volume.iloc[-1],
        df["ADV_20"].iloc[-1],
        df["ADV_50"].iloc[-1],
        df["ADV_252"].iloc[-1],
        df["RVOL_20"].iloc[-1],
        df["RVOL_50"].iloc[-1],
        df["Turnover_EUR"].iloc[-1] / 1e6,
        df["Average_Turnover_20"].iloc[-1] / 1e6,
        df["Average_Turnover_252"].iloc[-1] / 1e6,
        df["MFI_14"].iloc[-1],
        df["Amihud_20"].iloc[-1],
        df["Amihud_252"].iloc[-1],
        df["Up_Down_Volume_20"].iloc[-1],
        df["Up_Down_Volume_50"].iloc[-1]
    ]
})

print("\nLATEST VOLUME AND LIQUIDITY SNAPSHOT")
print("=" * 65)

print(
    latest.to_string(
        index=False,
        float_format=lambda x: f"{x:,.6f}"
    )
)

latest.to_csv(
    DATA / "nexi_volume_liquidity_snapshot.csv",
    index=False
)

latest.to_latex(
    TABLES / "nexi_volume_liquidity_snapshot.tex",
    index=False,
    float_format="%.6f",
    escape=True
)

df.to_csv(
    DATA / "Nexi_volume_liquidity.csv"
)


# ============================================================
# 13. CHART SETTINGS
# ============================================================

recent = df.tail(252)

colors = np.where(
    recent["Return"] >= 0,
    "#16803C",
    "#C62828"
)


def save_chart(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 14. PRICE AND VOLUME CHART
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(14, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]}
)

axes[0].plot(
    recent.index,
    recent["Adj Close"],
    color="black",
    linewidth=1.5
)

axes[0].set_title("Nexi - Price and Trading Volume")
axes[0].set_ylabel("Adjusted Price (EUR)")

axes[1].bar(
    recent.index,
    recent["Volume"] / 1e6,
    color=colors,
    alpha=0.7
)

axes[1].plot(
    recent.index,
    recent["ADV_20"] / 1e6,
    color="blue",
    label="20-day ADV"
)

axes[1].set_ylabel("Volume (Million Shares)")
axes[1].legend()

save_chart(fig, "nexi_price_volume.png")


# ============================================================
# 15. AVERAGE DAILY VOLUME CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

for period in [20, 50, 252]:

    ax.plot(
        recent.index,
        recent[f"ADV_{period}"] / 1e6,
        label=f"ADV {period}"
    )

ax.set_title("Nexi - Average Daily Trading Volume")
ax.set_ylabel("Million Shares")
ax.legend()

save_chart(fig, "nexi_average_daily_volume.png")


# ============================================================
# 16. RELATIVE VOLUME CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.bar(
    recent.index,
    recent["RVOL_20"],
    color=colors,
    alpha=0.7
)

ax.axhline(
    1, color="black",
    linestyle="--",
    label="Normal Volume"
)

ax.axhline(
    2, color="orange",
    linestyle="--",
    label="Volume Spike"
)

ax.set_title("Nexi - Relative Volume")
ax.set_ylabel("Relative Volume (x)")
ax.legend()

save_chart(fig, "nexi_relative_volume.png")


# ============================================================
# 17. DAILY TURNOVER CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

ax.bar(
    recent.index,
    recent["Turnover_EUR"] / 1e6,
    color="gray",
    alpha=0.4,
    label="Daily Turnover"
)

ax.plot(
    recent.index,
    recent["Average_Turnover_20"] / 1e6,
    label="20-day Average"
)

ax.plot(
    recent.index,
    recent["Average_Turnover_252"] / 1e6,
    label="252-day Average"
)

ax.set_title("Nexi - Estimated Daily Turnover")
ax.set_ylabel("EUR Million")
ax.legend()

save_chart(fig, "nexi_daily_turnover.png")


# ============================================================
# 18. MONEY FLOW INDEX CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    recent.index,
    recent["MFI_14"],
    color="purple",
    label="MFI (14)"
)

ax.axhline(80, color="red", linestyle="--")
ax.axhline(20, color="green", linestyle="--")
ax.axhline(50, color="gray", linestyle=":")

ax.set_ylim(0, 100)

ax.set_title("Nexi - Money Flow Index")
ax.set_ylabel("MFI")
ax.legend()

save_chart(fig, "nexi_mfi.png")


# ============================================================
# 19. ANCHORED VWAP CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7))

ax.plot(
    recent.index,
    recent["Adj Close"],
    color="black",
    linewidth=1.8,
    label="Nexi"
)

for label in anchors:

    ax.plot(
        recent.index,
        recent[f"AVWAP_{label}"],
        linestyle="--",
        label=label.replace("_", " ")
    )

ax.set_title("Nexi - Anchored VWAP Proxies")
ax.set_ylabel("Adjusted Price (EUR)")
ax.legend()

save_chart(fig, "nexi_anchored_vwap.png")


# ============================================================
# 20. VOLUME-CONFIRMED BREAKOUTS
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    recent.index,
    recent["Adj Close"],
    color="black",
    label="Nexi"
)

up = recent["Confirmed_Breakout_20"]
down = recent["Confirmed_Breakdown_20"]

ax.scatter(
    recent.index[up],
    recent.loc[up, "Adj Close"],
    marker="^",
    color="green",
    s=70,
    label="Volume-confirmed Breakout"
)

ax.scatter(
    recent.index[down],
    recent.loc[down, "Adj Close"],
    marker="v",
    color="red",
    s=70,
    label="Volume-confirmed Breakdown"
)

ax.set_title("Nexi - Volume Confirmation of Price Breakouts")
ax.set_ylabel("Adjusted Price (EUR)")
ax.legend()

save_chart(fig, "nexi_volume_breakouts.png")


# ============================================================
# 21. AMIHUD ILLIQUIDITY CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

for period in [20, 50, 252]:

    ax.plot(
        recent.index,
        recent[f"Amihud_{period}"],
        label=f"{period}-day Average"
    )

ax.set_title("Nexi - Amihud Illiquidity Proxy")
ax.set_ylabel("Absolute Return per EUR Million")
ax.legend()

save_chart(fig, "nexi_amihud_illiquidity.png")


# ============================================================
# 22. UP-DAY / DOWN-DAY VOLUME CHART
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

for period in [20, 50]:

    ax.plot(
        recent.index,
        recent[f"Up_Down_Volume_{period}"],
        label=f"{period}-day Ratio"
    )

ax.axhline(
    1,
    color="black",
    linestyle="--",
    label="Balanced Volume"
)

ax.set_title("Nexi - Up-Day / Down-Day Volume Ratio")
ax.set_ylabel("Volume Ratio")
ax.legend()

save_chart(fig, "nexi_up_down_volume.png")


# ============================================================
# 23. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("VOLUME AND LIQUIDITY ANALYSIS COMPLETED")
print("=" * 65)

print("Figures generated: 9")
print("Processed data:", DATA)
print("Figures:", FIGURES)
print("Tables:", TABLES)

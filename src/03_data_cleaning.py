
# ============================================================
# NEXI EQUITY RESEARCH
# Phase 3: Data Cleaning and Return Calculation
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

ASSETS = ["Nexi", "FTSE_MIB", "Adyen", "Worldline"]

datasets = {}
cleaning_summary = []

# ------------------------------------------------------------
# 2. Clean individual datasets
# ------------------------------------------------------------

for asset in ASSETS:

    data = pd.read_csv(RAW_DIR / f"{asset}_raw.csv")

    data["Date"] = pd.to_datetime(
        data["Date"].str[:10],
        format="%Y-%m-%d"
    )

    data = data.set_index("Date").sort_index()

    original_obs = len(data)

    # Stop if unexpected duplicate dates are found
    if data.index.duplicated().any():
        raise ValueError(f"Duplicate dates found in {asset}")

    # Remove observations without valid closing prices
    data = data.dropna(subset=["Close", "Adj Close"])

    data = data[
        (data["Close"] > 0) &
        (data["Adj Close"] > 0)
    ].copy()

    # Calculate daily returns
    data["Simple_Return"] = (
        data["Adj Close"].pct_change(fill_method=None)
    )

    data["Log_Return"] = (
        np.log(data["Adj Close"]).diff()
    )

    data["Price_Return"] = (
        data["Close"].pct_change(fill_method=None)
    )

    # Save individual cleaned dataset
    data.to_csv(
        PROCESSED_DIR / f"{asset}_clean.csv"
    )

    datasets[asset] = data

    cleaning_summary.append({
        "Asset": asset,
        "Original_Obs": original_obs,
        "Clean_Obs": len(data),
        "Removed_Obs": original_obs - len(data),
        "Start_Date": data.index.min().date(),
        "End_Date": data.index.max().date(),
        "Return_Obs": data["Log_Return"].count()
    })

# ------------------------------------------------------------
# 3. Cleaning summary
# ------------------------------------------------------------

summary = pd.DataFrame(cleaning_summary)

print("\nDATA CLEANING SUMMARY")
print(summary.to_string(index=False))

summary.to_csv(
    PROCESSED_DIR / "cleaning_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Align adjusted closing prices
# ------------------------------------------------------------

prices = pd.concat(
    [
        datasets[asset]["Adj Close"].rename(asset)
        for asset in ASSETS
    ],
    axis=1,
    join="inner"
).dropna()

prices.to_csv(
    PROCESSED_DIR / "aligned_prices.csv"
)

# ------------------------------------------------------------
# 5. Calculate aligned returns
# ------------------------------------------------------------

simple_returns = prices.pct_change(
    fill_method=None
).dropna()

log_returns = np.log(prices).diff().dropna()

simple_returns.to_csv(
    PROCESSED_DIR / "aligned_simple_returns.csv"
)

log_returns.to_csv(
    PROCESSED_DIR / "aligned_log_returns.csv"
)

# ------------------------------------------------------------
# 6. Alignment diagnostics
# ------------------------------------------------------------

print("\nCOMMON PRICE DATASET")
print("Observations:", len(prices))
print("Start:", prices.index.min().date())
print("End:", prices.index.max().date())

print("\nCOMMON RETURN DATASET")
print("Observations:", len(log_returns))
print("Start:", log_returns.index.min().date())
print("End:", log_returns.index.max().date())

print("\nMissing values:")
print(log_returns.isna().sum())

print("\nNon-finite returns:")
print((~np.isfinite(log_returns)).sum())

# ------------------------------------------------------------
# 7. Extreme returns diagnostic
# ------------------------------------------------------------

print("\nLARGEST ABSOLUTE DAILY LOG RETURNS (%)")

for asset in ASSETS:

    returns = datasets[asset]["Log_Return"].dropna()

    largest = returns.abs().nlargest(5).index

    print(f"\n{asset}:")
    print((returns.loc[largest] * 100).round(4))

# ------------------------------------------------------------
# 8. Worldline corporate action diagnostic
# ------------------------------------------------------------

print("\nWORLDLINE: STOCK SPLIT WINDOW")

columns = [
    "Close",
    "Adj Close",
    "Stock Splits",
    "Log_Return"
]

print(
    datasets["Worldline"]
    .loc["2026-06-08":"2026-06-22", columns]
    .to_string()
)

print("\nData cleaning completed.")


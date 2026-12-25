
# ============================================================
# NEXI EQUITY RESEARCH
# Phase 1: Historical Market Data Collection
# ============================================================

from pathlib import Path
import pandas as pd
import yfinance as yf

# ------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2019-04-16"
END_DATE = "2026-12-23"  # Exclusive end date

TICKERS = {
    "Nexi": "NEXI.MI",
    "FTSE_MIB": "FTSEMIB.MI",
    "Adyen": "ADYEN.AS",
    "Worldline": "WLN.PA"
}

# ------------------------------------------------------------
# 2. Download historical market data
# ------------------------------------------------------------

datasets = {}

for name, ticker in TICKERS.items():

    print(f"\nDownloading {name} ({ticker})...")

    try:
        data = yf.Ticker(ticker).history(
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=False,
            actions=True
        )

        if data.empty:
            print(f"WARNING: No data available for {name}")
            continue

        data.to_csv(RAW_DIR / f"{name}_raw.csv")
        datasets[name] = data

        print(f"Observations: {len(data)}")
        print(f"Start date: {data.index.min().date()}")
        print(f"End date: {data.index.max().date()}")
        print(f"Saved: {name}_raw.csv")

    except Exception as error:
        print(f"Download failed for {name}: {error}")

# ------------------------------------------------------------
# 3. Preliminary data overview
# ------------------------------------------------------------

overview = []

for name, data in datasets.items():

    overview.append({
        "Asset": name,
        "Observations": len(data),
        "Start_Date": data.index.min().date(),
        "End_Date": data.index.max().date(),
        "Missing_Values": data.isna().sum().sum(),
        "Duplicate_Dates": data.index.duplicated().sum(),
        "Last_Close": round(data["Close"].iloc[-1], 4)
    })

overview_df = pd.DataFrame(overview)

print("\n" + "=" * 70)
print("DATA COLLECTION SUMMARY")
print("=" * 70)

print(overview_df.to_string(index=False))

overview_df.to_csv(
    RAW_DIR / "data_collection_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Inspect Nexi dataset
# ------------------------------------------------------------

if "Nexi" in datasets:

    print("\nNEXI: FIRST FIVE OBSERVATIONS")
    print(datasets["Nexi"].head())

    print("\nNEXI: LAST FIVE OBSERVATIONS")
    print(datasets["Nexi"].tail())

    print("\nNEXI: AVAILABLE VARIABLES")
    print(datasets["Nexi"].columns.tolist())

print("\nData collection completed.")

exit()

import pandas as pd
import yfinance as yf

print("Nexi Equity Research")
print("Downloading historical data...")

nexi = yf.Ticker("NEXI.MI")

data = nexi.history(
    start="2019-04-16",
    end="2026-12-23",
    auto_adjust=False
)

print(data.head())
print(data.tail())
print("Total observations:", len(data))


print("Hello Nexi")
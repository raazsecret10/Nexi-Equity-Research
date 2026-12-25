
# ============================================================
# NEXI EQUITY RESEARCH
# Phase 2: Data Quality Assessment
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "report" / "tables"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["Nexi", "FTSE_MIB", "Adyen", "Worldline"]

datasets = {}
quality_results = []

# ------------------------------------------------------------
# 2. Import and inspect datasets
# ------------------------------------------------------------

for asset in ASSETS:

    print("\n" + "=" * 65)
    print(f"DATA QUALITY ASSESSMENT: {asset}")
    print("=" * 65)

    data = pd.read_csv(RAW_DIR / f"{asset}_raw.csv")

    # Preserve the local trading date
    data["Date"] = pd.to_datetime(
        data["Date"].str[:10],
        format="%Y-%m-%d"
    )

    data = data.set_index("Date").sort_index()

    # --------------------------------------------------------
    # 3. Missing values and duplicates
    # --------------------------------------------------------

    missing = data.isna().sum().sum()
    duplicates = data.index.duplicated().sum()

    print("\nMissing values by variable:")
    print(data.isna().sum())

    if missing > 0:
        print("\nRows containing missing values:")
        print(data[data.isna().any(axis=1)])

    # --------------------------------------------------------
    # 4. Price consistency checks
    # --------------------------------------------------------

    invalid_prices = (
        data[["Open", "High", "Low", "Close", "Adj Close"]]
        .le(0)
        .any(axis=1)
    )

    tolerance = 0.00001

    invalid_ohlc = (
        (data["High"] + tolerance < data["Low"]) |
        (data["Close"] > data["High"] + tolerance) |
        (data["Close"] < data["Low"] - tolerance) |
        (data["Open"] > data["High"] + tolerance) |
        (data["Open"] < data["Low"] - tolerance)
    )

    zero_volume = (data["Volume"] == 0).sum()

    unchanged_prices = (
        data["Adj Close"].diff() == 0
    ).sum()

    print("\nNon-positive price rows:", invalid_prices.sum())
    print("Invalid OHLC rows:", invalid_ohlc.sum())
    print("Zero-volume observations:", zero_volume)
    print("Unchanged adjusted prices:", unchanged_prices)

    if invalid_ohlc.any():
        print("\nInvalid OHLC observations:")
        print(data.loc[invalid_ohlc])

    # --------------------------------------------------------
    # 5. Corporate actions
    # --------------------------------------------------------

    dividends = data[data["Dividends"] != 0]
    splits = data[data["Stock Splits"] != 0]

    print("\nDividend events:")
    print(dividends[["Dividends"]])

    print("\nStock split events:")
    print(splits[["Stock Splits"]])

    # --------------------------------------------------------
    # 6. Preliminary quality summary
    # --------------------------------------------------------

    quality_results.append({
        "Asset": asset,
        "Observations": len(data),
        "Missing_Values": missing,
        "Duplicate_Dates": duplicates,
        "Invalid_Prices": invalid_prices.sum(),
        "Invalid_OHLC": invalid_ohlc.sum(),
        "Zero_Volume": zero_volume,
        "Unchanged_Prices": unchanged_prices,
        "Dividend_Events": len(dividends),
        "Split_Events": len(splits)
    })

    datasets[asset] = data

# ------------------------------------------------------------
# 7. Data quality summary
# ------------------------------------------------------------

quality_df = pd.DataFrame(quality_results)

print("\n" + "=" * 65)
print("FINAL DATA QUALITY SUMMARY")
print("=" * 65)

print(quality_df.to_string(index=False))

quality_df.to_csv(
    PROCESSED_DIR / "data_quality_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Export LaTeX table
# ------------------------------------------------------------

latex_table = quality_df[
    [
        "Asset",
        "Observations",
        "Missing_Values",
        "Duplicate_Dates",
        "Invalid_OHLC"
    ]
].copy()

latex_table.columns = [
    "Asset",
    "Obs.",
    "Missing",
    "Duplicates",
    "Invalid OHLC"
]

latex_table.to_latex(
    TABLES_DIR / "data_quality.tex",
    index=False,
    escape=True
)

print("\nData quality assessment completed.")

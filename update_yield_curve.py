"""
update_yield_curve.py
TX Terminal v2 — fetches US Treasury yield curve data via OpenBB Platform
(Federal Reserve provider, keyless).

Generates: data/tx-yield-curve-data.js
Schedule:  twice daily (Fed data posts with 1-business-day lag)

Output schema (window.YIELD_CURVE_DATA):
  {
    "asOf":     "2026-05-14",                 # latest available date from Fed
    "fetchedAt":"2026-05-15T08:15:00+08:00",  # script run time (GMT+8)
    "maturities": ["1M","3M","6M","1Y","2Y","3Y","5Y","7Y","10Y","20Y","30Y"],
    "today":    [3.72, 3.69, 3.76, 3.79, 4.00, 4.04, 4.13, 4.29, 4.47, 5.01, 5.02],  # %
    "week":     [...]   # 1 week ago, same shape
    "month":    [...]   # ~21 trading days ago, same shape
    "shape":    "NORMAL" | "FLAT" | "INVERTED",
    "spread_10y_2y_bps": 47,                  # signed integer basis points
    "spread_10y_3m_bps": 78
  }

Notes:
- Yields from OpenBB are decimals (0.0447 = 4.47%). We convert to percent here.
- Fed data typically posts T-1, so "asOf" is usually yesterday's date.
- If a week-ago or month-ago row is missing (holiday alignment), we walk backwards
  up to 5 business days to find the nearest available row.
- Failure mode: writes nothing, preserves prior data file. Logs to stderr.

Author: TX Tech Team
Created: 2026-05-15
"""

from __future__ import annotations
import json
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------- CONFIG ----------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent          # C:\Users\User\Documents\TX_Terminal 2\
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = DATA_DIR / "tx-yield-curve-data.js"

# Maturities we want (must match what OpenBB Fed provider returns)
WANTED_MATURITIES = [
    "month_1", "month_3", "month_6",
    "year_1", "year_2", "year_3", "year_5", "year_7",
    "year_10", "year_20", "year_30",
]
DISPLAY_MATURITIES = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

# Curve shape thresholds (in bps, using 10y-2y spread)
INVERTED_BELOW_BPS = 0       # 10y-2y < 0 → inverted
FLAT_BELOW_BPS = 25          # 0 <= 10y-2y < 25 → flat
# else → normal


# ---------- HELPERS ----------

def gmt8_now_iso() -> str:
    """Current time in GMT+8 (Malaysia/Singapore) ISO format."""
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%dT%H:%M:%S+08:00")


def classify_shape(spread_10y_2y_bps: int) -> str:
    """Classify curve shape from 10y-2y spread in basis points."""
    if spread_10y_2y_bps < INVERTED_BELOW_BPS:
        return "INVERTED"
    if spread_10y_2y_bps < FLAT_BELOW_BPS:
        return "FLAT"
    return "NORMAL"


def find_nearest_row(df, target_date, max_lookback_days: int = 5):
    """
    Find the row closest to target_date, walking backwards up to max_lookback_days
    to handle weekends/holidays. Returns (row, actual_date) or (None, None).
    """
    for delta in range(max_lookback_days + 1):
        candidate = target_date - timedelta(days=delta)
        if candidate in df.index:
            return df.loc[candidate], candidate
    return None, None


def row_to_pct_list(row) -> list[float]:
    """Extract WANTED_MATURITIES from a row, convert decimals to percent, round 4dp."""
    out = []
    for col in WANTED_MATURITIES:
        val = row.get(col)
        if val is None:
            out.append(None)
        else:
            out.append(round(float(val) * 100, 4))
    return out


# ---------- MAIN ----------

def main() -> int:
    print(f"[update_yield_curve] Starting at {gmt8_now_iso()}", flush=True)

    # Import OpenBB lazily (slow first-call ~20s)
    try:
        from openbb import obb
    except ImportError as e:
        print(f"[update_yield_curve] FATAL: openbb not installed in this venv: {e}",
              file=sys.stderr)
        return 1

    # Fetch ~45 days of data (enough to find today/week-ago/month-ago rows)
    try:
        result = obb.fixedincome.government.treasury_rates(
            provider="federal_reserve",
            start_date=(datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d"),
        )
        df = result.to_df()
    except Exception as e:
        print(f"[update_yield_curve] FATAL: OpenBB fetch failed: {e}", file=sys.stderr)
        traceback.print_exc()
        return 2

    if df is None or df.empty:
        print("[update_yield_curve] FATAL: empty dataframe returned", file=sys.stderr)
        return 3

    # Ensure index is a date (not datetime) for clean comparison
    df.index = [d.date() if hasattr(d, "date") else d for d in df.index]

    # Latest row = "today's" curve (usually T-1 due to Fed posting lag)
    latest_date = max(df.index)
    today_row = df.loc[latest_date]

    # 1 week ago and 1 month ago, with lookback for holidays
    week_row, week_date = find_nearest_row(df, latest_date - timedelta(days=7))
    month_row, month_date = find_nearest_row(df, latest_date - timedelta(days=30))

    if week_row is None or month_row is None:
        print(f"[update_yield_curve] WARN: missing historical row (week_ok={week_row is not None}, "
              f"month_ok={month_row is not None}). Will write what we have.", file=sys.stderr)

    today_pct = row_to_pct_list(today_row)
    week_pct = row_to_pct_list(week_row) if week_row is not None else [None] * len(WANTED_MATURITIES)
    month_pct = row_to_pct_list(month_row) if month_row is not None else [None] * len(WANTED_MATURITIES)

    # Compute spreads (10y - 2y) and (10y - 3m), in bps
    # Indices in DISPLAY_MATURITIES: "2Y"=4, "3M"=1, "10Y"=8
    y2 = today_pct[DISPLAY_MATURITIES.index("2Y")]
    y10 = today_pct[DISPLAY_MATURITIES.index("10Y")]
    m3 = today_pct[DISPLAY_MATURITIES.index("3M")]

    spread_10y_2y_bps = round((y10 - y2) * 100) if (y10 is not None and y2 is not None) else None
    spread_10y_3m_bps = round((y10 - m3) * 100) if (y10 is not None and m3 is not None) else None

    shape = classify_shape(spread_10y_2y_bps) if spread_10y_2y_bps is not None else "UNKNOWN"

    # Build payload
    payload = {
        "asOf": latest_date.strftime("%Y-%m-%d"),
        "asOfWeek": week_date.strftime("%Y-%m-%d") if week_date else None,
        "asOfMonth": month_date.strftime("%Y-%m-%d") if month_date else None,
        "fetchedAt": gmt8_now_iso(),
        "maturities": DISPLAY_MATURITIES,
        "today": today_pct,
        "week": week_pct,
        "month": month_pct,
        "shape": shape,
        "spread_10y_2y_bps": spread_10y_2y_bps,
        "spread_10y_3m_bps": spread_10y_3m_bps,
        "provider": "federal_reserve",
        "source": "OpenBB Platform",
    }

    # Write as JS global (matches v1 architecture pattern)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    js_content = (
        "// Generated by update_yield_curve.py — do not edit by hand\n"
        "// Source: OpenBB Platform (federal_reserve provider)\n"
        f"// Fetched: {payload['fetchedAt']}\n\n"
        f"window.YIELD_CURVE_DATA = {json.dumps(payload, indent=2)};\n"
    )

    try:
        OUTPUT_FILE.write_text(js_content, encoding="utf-8")
    except Exception as e:
        print(f"[update_yield_curve] FATAL: write failed: {e}", file=sys.stderr)
        return 4

    print(f"[update_yield_curve] OK — asOf={payload['asOf']}  shape={shape}  "
          f"10y-2y={spread_10y_2y_bps}bps  10y-3m={spread_10y_3m_bps}bps", flush=True)
    print(f"[update_yield_curve] Wrote: {OUTPUT_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

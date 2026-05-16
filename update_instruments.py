"""
TX Terminal v2 · update_instruments.py
S4.1 · Per-instrument deep-dive data for the Instruments page.

For each of 14 instruments, fetches ~1 year of daily closes via OpenBB
(Yahoo provider) and computes:

  - series:     dates[] + closes[] (~252 trading days, ISO date strings)
  - returns:    d1, w1, m1, m3, m6, ytd, y1 (percent)
  - volatility: stdev_30d (annualized %), atr_pct_14d, max_dd_1y (%)
  - range_52w:  low, high, pct (position within range, 0–100)
  - stats:      asset-class-specific block — see STATS_BY_KIND below

For crypto (BTC, ETH), the stats block additionally pulls live circulating
supply / market cap / 24h volume / dominance from CoinGecko's free /coins
and /global endpoints (same pattern used by update_vitals.py).

For indices, futures, FX — `stats` carries static educational metadata
(description, currency, region) since real-time fundamentals like
constituent count and aggregate PE aren't free-tier reliable. The
analytical content lives in `returns` + `volatility`.

Schema is fresh (no v1 equivalent — S4.1 is net-new).

Run:
    .venv\\Scripts\\python.exe scripts\\update_instruments.py

Output:
    data/tx-instruments-data.js  (overwrites)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ─── OpenBB import is slow (~5–10s); only import once ──────────────────────
try:
    from openbb import obb
except ImportError:
    print("[ERR] OpenBB not installed. Activate .venv and run: pip install openbb")
    sys.exit(2)

try:
    import requests
except ImportError:
    print("[ERR] requests not installed. Activate .venv and run: pip install requests")
    sys.exit(2)


# ─── Configuration ─────────────────────────────────────────────────────────

@dataclass
class Inst:
    sym: str          # display symbol (used in UI; must match overview-data sym)
    label: str        # friendly name
    yahoo: str        # Yahoo ticker (passed to OpenBB)
    kind: str         # 'index' | 'equity' | 'currency' | 'crypto'


# Same 14 instruments, same order as update_overview_data.py
INSTRUMENTS: list[Inst] = [
    Inst("SPX",     "S&P 500",      "^GSPC",     "index"),
    Inst("NQ",      "Nasdaq 100",   "NQ=F",      "equity"),
    Inst("DJI",     "Dow Jones",    "^DJI",      "index"),
    Inst("HSI",     "Hang Seng",    "^HSI",      "index"),
    Inst("GER40",   "DAX 40",       "^GDAXI",    "index"),
    Inst("KLSE",    "FBMKLCI",      "^KLSE",     "index"),
    Inst("TAIEX",   "Taiwan",       "^TWII",     "index"),
    # CN50 dropped 2026-05-16 — Yahoo's FTSE A50 feeds (XIN9.FGI / XINA50.SS)
    # do not return reliable historical OHLC. Re-add only if a stable free data
    # source is identified. v2 ships with 13 instruments.
    Inst("XAUUSD",  "Gold",         "GC=F",      "equity"),
    Inst("CL/WTI",  "WTI Crude",    "CL=F",      "equity"),
    Inst("DXY",     "Dollar Index", "DX-Y.NYB",  "equity"),
    Inst("EUR/USD", "Euro",         "EURUSD=X",  "currency"),
    Inst("BTC",     "Bitcoin",      "BTC-USD",   "crypto"),
    Inst("ETH",     "Ethereum",     "ETH-USD",   "crypto"),
]

# ~1 year of trading days = 252. 400 calendar days gives buffer for holidays
# and allows max_dd_1y to use a clean trailing-252 window.
LOOKBACK_DAYS = 400

# Trading days in a year (used for annualizing volatility)
TRADING_DAYS_YEAR = 252

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "tx-instruments-data.js"

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
COINGECKO_TIMEOUT = 8  # seconds

# ─── Asset-class-specific static metadata ──────────────────────────────────
# This is the educational content — descriptions, currency, region. Live
# fundamentals (PE, mkt cap for indices) aren't free-tier reliable so we
# keep them out of scope and let returns/volatility carry the analytical load.
#
# Bilingual: `description.en` + `description.cn`. UI selects by lang.

STATIC_META: dict[str, dict] = {
    "SPX": {
        "currency": "USD", "region": "US",
        "description": {
            "en": "S&P 500 — 500 large-cap US stocks weighted by free-float market cap. Most-tracked US equity benchmark; proxy for US risk-on/off sentiment.",
            "cn": "标普 500 — 按自由流通市值加权的 500 只美国大盘股。最受关注的美股基准；美国风险偏好的代理指标。",
        },
    },
    "NQ": {
        "currency": "USD", "region": "US", "contract_type": "futures",
        "description": {
            "en": "Nasdaq 100 E-mini futures (NQ). Tracks the 100 largest non-financial Nasdaq listings. Tech-heavy; sensitive to rates and earnings.",
            "cn": "纳斯达克 100 E-mini 期货（NQ）。追踪纳斯达克 100 只非金融大型股。科技股权重高；对利率与盈利敏感。",
        },
    },
    "DJI": {
        "currency": "USD", "region": "US",
        "description": {
            "en": "Dow Jones Industrial Average — 30 large US blue-chips, price-weighted (not market-cap). Older methodology, but headline-friendly.",
            "cn": "道琼斯工业平均指数 — 30 只美国蓝筹股，按价格加权（非市值）。方法较旧，但在新闻中广泛引用。",
        },
    },
    "HSI": {
        "currency": "HKD", "region": "Hong Kong",
        "description": {
            "en": "Hang Seng Index — Hong Kong's flagship benchmark. Heavy exposure to China property, tech, and financials. Key Asia risk gauge.",
            "cn": "恒生指数 — 香港旗舰基准。在中国地产、科技与金融业占比较重。亚洲风险的关键风向标。",
        },
    },
    "GER40": {
        "currency": "EUR", "region": "Germany",
        "description": {
            "en": "DAX 40 — Germany's 40 largest listed companies. Industrial and export-heavy; proxy for European economic momentum.",
            "cn": "德国 DAX 40 — 德国上市最大的 40 家公司。工业与出口权重高；欧洲经济动能的代理指标。",
        },
    },
    "KLSE": {
        "currency": "MYR", "region": "Malaysia",
        "description": {
            "en": "FTSE Bursa Malaysia KLCI — 30 largest companies on Bursa Malaysia. Banking, plantations, utilities heavy. Home market for TX students.",
            "cn": "富时大马吉隆坡综合指数 — 大马交易所最大的 30 家公司。银行、种植业、公用事业权重高。TX 学员的本土市场。",
        },
    },
    "TAIEX": {
        "currency": "TWD", "region": "Taiwan",
        "description": {
            "en": "Taiwan Capitalization Weighted Stock Index — all listed Taiwan stocks. TSMC dominates the weighting; semiconductor cycle barometer.",
            "cn": "台湾加权股价指数 — 涵盖所有台湾上市股票。台积电权重主导；半导体周期的晴雨表。",
        },
    },
    "CN50": {
        # Retained as comment for documentation only — CN50 is dropped from
        # INSTRUMENTS above. Re-enable both this block and the Inst() line
        # together if a working A50 data source is identified.
        "currency": "USD", "region": "China", "contract_type": "futures",
        "description": {
            "en": "FTSE China A50 Index futures (Singapore-listed). Tracks 50 largest A-share companies. Offshore-accessible China large-cap exposure.",
            "cn": "富时中国 A50 指数期货（新加坡上市）。追踪 50 只最大 A 股公司。离岸可参与的中国大盘股敞口。",
        },
    },
    "XAUUSD": {
        "currency": "USD", "region": "Global", "contract_type": "futures",
        "description": {
            "en": "Gold futures (COMEX GC). Safe haven, inflation hedge, inverse to real yields and DXY over long horizons. Quoted USD per troy ounce.",
            "cn": "黄金期货（COMEX GC）。避险资产、通胀对冲；长期与实际利率和美元指数反向。报价为美元/盎司。",
        },
    },
    "CL/WTI": {
        "currency": "USD", "region": "US", "contract_type": "futures",
        "description": {
            "en": "WTI Crude Oil futures (NYMEX CL). US benchmark crude. Driven by OPEC supply, US inventories, dollar strength, and demand cycles.",
            "cn": "WTI 原油期货（NYMEX CL）。美国基准原油。受 OPEC 供应、美国库存、美元强弱与需求周期驱动。",
        },
    },
    "DXY": {
        "currency": "USD", "region": "US",
        "description": {
            "en": "US Dollar Index — USD vs. a basket of 6 currencies (EUR 57.6%, JPY 13.6%, GBP 11.9%, CAD 9.1%, SEK 4.2%, CHF 3.6%). Rising = tighter global conditions.",
            "cn": "美元指数 — 美元对一篮子 6 种货币（欧元 57.6%、日元 13.6%、英镑 11.9%、加元 9.1%、瑞典克朗 4.2%、瑞郎 3.6%）。上行 = 全球流动性收紧。",
        },
    },
    "EUR/USD": {
        "base_ccy": "EUR", "quote_ccy": "USD", "region": "Eurozone/US",
        "description": {
            "en": "Euro vs. US Dollar — most-traded FX pair globally (~28% of FX volume). Driven by ECB-Fed policy divergence and Eurozone vs US growth.",
            "cn": "欧元/美元 — 全球交易量最大的外汇对（约占外汇交易量 28%）。受欧央行与美联储政策分化及欧元区与美国增长差异驱动。",
        },
    },
    "BTC": {
        "currency": "USD", "region": "Global", "coingecko_id": "bitcoin",
        "description": {
            "en": "Bitcoin — largest cryptocurrency by market cap. Fixed 21M supply, 4-year halving cycle. Risk asset that often leads broader sentiment by 1–2 weeks.",
            "cn": "比特币 — 市值最大的加密货币。总量固定 2100 万枚，4 年减半周期。风险资产，往往领先大盘情绪 1–2 周。",
        },
    },
    "ETH": {
        "currency": "USD", "region": "Global", "coingecko_id": "ethereum",
        "description": {
            "en": "Ethereum — smart contract platform powering DeFi and L2 ecosystems. ETH is used for gas and staking. More sensitive to risk cycles than BTC.",
            "cn": "以太坊 — 智能合约平台，承载 DeFi 与 L2 生态。ETH 用于支付 gas 和质押。相对比特币对风险周期更敏感。",
        },
    },
}


# ─── Data fetch ────────────────────────────────────────────────────────────

def fetch_history(inst: Inst, start: str, end: str) -> pd.DataFrame:
    """Same routing as update_overview_data.py — keep behavior identical so a
    failure here mirrors a failure there."""
    if inst.kind == "index":
        result = obb.index.price.historical(
            symbol=inst.yahoo, start_date=start, end_date=end, provider="yfinance"
        )
    elif inst.kind == "currency":
        pair = inst.yahoo.replace("=X", "")
        result = obb.currency.price.historical(
            symbol=pair, start_date=start, end_date=end, provider="yfinance"
        )
    elif inst.kind == "crypto":
        result = obb.crypto.price.historical(
            symbol=inst.yahoo, start_date=start, end_date=end, provider="yfinance"
        )
    else:
        result = obb.equity.price.historical(
            symbol=inst.yahoo, start_date=start, end_date=end, provider="yfinance"
        )

    df = result.to_df()
    if df is None or df.empty:
        raise ValueError(f"empty dataframe from OpenBB for {inst.sym} ({inst.yahoo})")
    if "close" not in df.columns:
        raise ValueError(f"no 'close' column in {inst.sym} response (got {list(df.columns)})")
    return df


def fetch_coingecko_crypto_stats(coin_id: str) -> dict:
    """Fetch supply, mkt cap, 24h volume for a single crypto via CoinGecko free tier.
    Returns {} on any failure — caller treats as absent stats, not error."""
    try:
        r = requests.get(
            f"{COINGECKO_BASE}/coins/{coin_id}",
            params={
                "localization": "false",
                "tickers": "false",
                "market_data": "true",
                "community_data": "false",
                "developer_data": "false",
                "sparkline": "false",
            },
            timeout=COINGECKO_TIMEOUT,
            headers={"User-Agent": "tx-terminal-v2"},
        )
        r.raise_for_status()
        d = r.json().get("market_data", {})
        return {
            "circulating_supply": d.get("circulating_supply"),
            "mkt_cap_usd": d.get("market_cap", {}).get("usd"),
            "vol_24h_usd": d.get("total_volume", {}).get("usd"),
            "ath_usd": d.get("ath", {}).get("usd"),
            "ath_change_pct": d.get("ath_change_percentage", {}).get("usd"),
        }
    except Exception as e:
        print(f"    [warn] CoinGecko /coins/{coin_id} failed: {e}")
        return {}


def fetch_coingecko_dominance() -> dict[str, float]:
    """Fetch BTC + ETH dominance via /global. Cached across BTC and ETH calls."""
    try:
        r = requests.get(
            f"{COINGECKO_BASE}/global",
            timeout=COINGECKO_TIMEOUT,
            headers={"User-Agent": "tx-terminal-v2"},
        )
        r.raise_for_status()
        pct = r.json().get("data", {}).get("market_cap_percentage", {})
        return {"btc": pct.get("btc"), "eth": pct.get("eth")}
    except Exception as e:
        print(f"    [warn] CoinGecko /global failed: {e}")
        return {}


# ─── Metric computation ───────────────────────────────────────────────────

def pct_return(closes: pd.Series, lookback_bars: int) -> float | None:
    """% return over N trading days. None if insufficient data."""
    if len(closes) <= lookback_bars:
        return None
    end = float(closes.iloc[-1])
    start = float(closes.iloc[-1 - lookback_bars])
    if start == 0:
        return None
    return round((end - start) / start * 100, 2)


def ytd_return(closes: pd.Series) -> float | None:
    """% return from first close of current calendar year (GMT+8) to last close.

    Defensive: OpenBB's returned index can be a DatetimeIndex, a plain Index of
    date/datetime objects, or strings — so we coerce via pd.to_datetime() before
    extracting .year. Without this, .year raises AttributeError and YTD returns
    None for every instrument (observed 2026-05-16).
    """
    if closes.empty:
        return None
    current_year = datetime.now(timezone(timedelta(hours=8))).year
    try:
        idx_dt = pd.to_datetime(closes.index, errors="coerce")
        idx_year = idx_dt.year
    except Exception:
        return None
    mask = idx_year == current_year
    if not mask.any():
        return None
    year_closes = closes[mask]
    if len(year_closes) < 2:
        return None  # need at least Jan 1 close + one more for a meaningful YTD
    first = float(year_closes.iloc[0])
    last = float(closes.iloc[-1])
    if first == 0:
        return None
    return round((last - first) / first * 100, 2)


def stdev_annualized_30d(closes: pd.Series) -> float | None:
    """Annualized stdev of daily log returns over last 30 trading days, in %."""
    if len(closes) < 31:
        return None
    last_31 = closes.iloc[-31:]
    log_rets = np.log(last_31 / last_31.shift(1)).dropna()
    if len(log_rets) < 20:
        return None
    daily_std = float(log_rets.std())
    annual_std_pct = daily_std * np.sqrt(TRADING_DAYS_YEAR) * 100
    return round(annual_std_pct, 2)


def atr_pct_14d(df: pd.DataFrame) -> float | None:
    """ATR(14) as % of last close. Needs high/low/close. Returns None if HL missing."""
    if "high" not in df.columns or "low" not in df.columns:
        return None
    if len(df) < 15:
        return None
    last_15 = df.iloc[-15:].copy()
    prev_close = last_15["close"].shift(1)
    tr = pd.concat([
        last_15["high"] - last_15["low"],
        (last_15["high"] - prev_close).abs(),
        (last_15["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = float(tr.iloc[1:].mean())  # drop first row (no prev close)
    last_close = float(last_15["close"].iloc[-1])
    if last_close == 0:
        return None
    return round(atr / last_close * 100, 2)


def max_drawdown_1y(closes: pd.Series) -> float | None:
    """Max peak-to-trough drawdown over trailing ~252 bars, as a negative %."""
    if len(closes) < 50:
        return None
    series = closes.iloc[-TRADING_DAYS_YEAR:] if len(closes) > TRADING_DAYS_YEAR else closes
    running_max = series.cummax()
    drawdown = (series - running_max) / running_max * 100
    return round(float(drawdown.min()), 2)


def range_52w(closes: pd.Series) -> dict:
    """52-week low/high + position-within-range percent (0=at low, 100=at high)."""
    series = closes.iloc[-TRADING_DAYS_YEAR:] if len(closes) > TRADING_DAYS_YEAR else closes
    lo = float(series.min())
    hi = float(series.max())
    last = float(closes.iloc[-1])
    pct = round((last - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0
    return {"low": round(lo, 4), "high": round(hi, 4), "pct": pct}


def compute_series(closes: pd.Series) -> dict:
    """Trim to ~252 trading days, output ISO date strings + closes."""
    series = closes.iloc[-TRADING_DAYS_YEAR:] if len(closes) > TRADING_DAYS_YEAR else closes
    # Index can be DatetimeIndex or string-like; normalize to ISO date strings
    try:
        dates = [d.strftime("%Y-%m-%d") for d in series.index]
    except AttributeError:
        dates = [str(d)[:10] for d in series.index]
    return {
        "dates": dates,
        "closes": [round(float(c), 4) for c in series.values],
    }


def build_stats_block(inst: Inst, dominance_cache: dict[str, float | None]) -> dict:
    """Assemble the asset-class-specific stats block.
    For crypto, makes live CoinGecko calls (cached at module level for dominance)."""
    meta = STATIC_META.get(inst.sym, {})
    block: dict = {
        "currency": meta.get("currency"),
        "region": meta.get("region"),
        "description": meta.get("description", {"en": "", "cn": ""}),
    }
    if inst.kind == "equity":
        block["contract_type"] = meta.get("contract_type", "futures")
    elif inst.kind == "currency":
        block["base_ccy"] = meta.get("base_ccy")
        block["quote_ccy"] = meta.get("quote_ccy")
    elif inst.kind == "crypto":
        coin_id = meta.get("coingecko_id")
        if coin_id:
            cg = fetch_coingecko_crypto_stats(coin_id)
            block.update(cg)
            dom_key = "btc" if inst.sym == "BTC" else "eth" if inst.sym == "ETH" else None
            if dom_key and dominance_cache.get(dom_key) is not None:
                block["dominance_pct"] = round(float(dominance_cache[dom_key]), 2)
    return block


def compute_instrument_record(inst: Inst, df: pd.DataFrame, dominance_cache: dict) -> dict:
    closes = df["close"].astype(float).dropna()
    if len(closes) < 50:
        raise ValueError(f"{inst.sym}: only {len(closes)} bars (need ≥50 for metrics)")

    last_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    d1 = round((last_close - prev_close) / prev_close * 100, 2) if prev_close else None

    returns = {
        "d1":  d1,
        "w1":  pct_return(closes, 5),
        "m1":  pct_return(closes, 21),
        "m3":  pct_return(closes, 63),
        "m6":  pct_return(closes, 126),
        "ytd": ytd_return(closes),
        "y1":  pct_return(closes, TRADING_DAYS_YEAR),
    }
    volatility = {
        "stdev_30d_pct": stdev_annualized_30d(closes),
        "atr_pct_14d":   atr_pct_14d(df),
        "max_dd_1y_pct": max_drawdown_1y(closes),
    }

    return {
        "sym":        inst.sym,
        "label":      inst.label,
        "kind":       inst.kind,
        "yahoo":      inst.yahoo,
        "last":       round(last_close, 4),
        "series":     compute_series(closes),
        "returns":    returns,
        "volatility": volatility,
        "range_52w":  range_52w(closes),
        "stats":      build_stats_block(inst, dominance_cache),
    }


# ─── Output ────────────────────────────────────────────────────────────────

def gmt8_now_str() -> str:
    """'May 16, 2026 · 11:30 GMT+8' — matches v1 freshness parser format."""
    now = datetime.now(timezone(timedelta(hours=8)))
    day = now.day
    return f"{now.strftime('%b')} {day}, {now.year} · {now.strftime('%H:%M')} GMT+8"


def write_output(records: list[dict]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": gmt8_now_str(),
        "fetched_at_iso": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "provider": "openbb / yfinance + coingecko",
        "instruments": records,
    }
    js = (
        "// Generated by update_instruments.py — do not edit by hand\n"
        "// Source: OpenBB Platform (yfinance) + CoinGecko (crypto stats)\n"
        f"// Fetched: {payload['fetched_at_iso']}\n"
        "\n"
        "window.INSTRUMENTS_DATA = "
    )
    js += json.dumps(payload, indent=2, ensure_ascii=False) + ";\n"
    OUTPUT_PATH.write_text(js, encoding="utf-8")


# ─── Main ──────────────────────────────────────────────────────────────────

def main() -> int:
    t0 = time.time()
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=LOOKBACK_DAYS)
    start_str, end_str = start.isoformat(), end.isoformat()

    print(f"[update_instruments] Starting at {gmt8_now_str()}")
    print(f"[update_instruments] Window: {start_str} → {end_str}")
    print(f"[update_instruments] Fetching {len(INSTRUMENTS)} instruments via OpenBB...")

    # Fetch BTC/ETH dominance once, before the per-instrument loop
    dominance_cache = fetch_coingecko_dominance()
    if dominance_cache:
        print(f"[update_instruments] Dominance: BTC {dominance_cache.get('btc')}%, ETH {dominance_cache.get('eth')}%")
    print()

    records: list[dict] = []
    failed: list[tuple[str, str]] = []

    for inst in INSTRUMENTS:
        try:
            df = fetch_history(inst, start_str, end_str)
            rec = compute_instrument_record(inst, df, dominance_cache)
            records.append(rec)

            r = rec["returns"]
            v = rec["volatility"]
            r52 = rec["range_52w"]

            # Compact one-line summary per instrument
            # `n/a` reserved for None (insufficient data); +0.0% is a real value
            def fmt_pct(v: float | None, width: int = 6, decimals: int = 1) -> str:
                if v is None:
                    return f"{'n/a':>{width}}"
                return f"{v:>+{width}.{decimals}f}%"

            print(
                f"  {rec['sym']:<8} {rec['last']:>12,.4f}  "
                f"1D {fmt_pct(r['d1'], 6, 2)}  "
                f"YTD {fmt_pct(r['ytd'])}  "
                f"1Y {fmt_pct(r['y1'])}  "
                f"vol {(v['stdev_30d_pct'] if v['stdev_30d_pct'] is not None else 0):>5.1f}%  "
                f"R52 {r52['pct']:>5.1f}  "
                f"({len(rec['series']['closes'])} bars)"
            )
        except Exception as e:
            failed.append((inst.sym, str(e)))
            print(f"  {inst.sym:<8} FAILED: {e}")

    if not records:
        print(f"\n[ERR] All {len(INSTRUMENTS)} instruments failed. No output written.")
        return 1

    write_output(records)
    elapsed = time.time() - t0

    print()
    print(f"[update_instruments] Wrote {len(records)}/{len(INSTRUMENTS)} instruments → {OUTPUT_PATH}")
    if failed:
        print(f"[update_instruments] {len(failed)} failed:")
        for sym, err in failed:
            print(f"  - {sym}: {err}")
    print(f"[update_instruments] Done in {elapsed:.1f}s")

    # Same exit-code convention as update_overview_data.py
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

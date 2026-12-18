"""
Daily build: download prices, run the Murphy engine, write site/data/signals.json.

Usage:
    python scripts/build_signals.py            # live data via yfinance
    python scripts/build_signals.py --demo     # synthetic data (offline testing only)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from engine import analyse, market_regime  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "data" / "signals.json"

# Murphy stresses intermarket analysis, so the universe spans stocks, sectors, bonds, dollar, commodities.
UNIVERSE = {
    "Indexes": {"SPY": "S&P 500", "QQQ": "Nasdaq 100", "IWM": "Russell 2000", "DIA": "Dow Jones"},
    "Sectors": {
        "XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care",
        "XLY": "Cons. Discretionary", "XLP": "Cons. Staples", "XLI": "Industrials",
        "XLU": "Utilities", "XLB": "Materials", "XLRE": "Real Estate", "XLC": "Communication",
    },
    "Intermarket": {
        "TLT": "20+ Yr Treasuries", "UUP": "US Dollar", "GLD": "Gold", "USO": "Crude Oil",
        "SLV": "Silver", "DBC": "Commodities", "EEM": "Emerging Mkts", "EFA": "Developed Intl",
    },
    "Large caps": {
        "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMZN": "Amazon",
        "GOOGL": "Alphabet", "META": "Meta", "JPM": "JPMorgan", "XOM": "Exxon Mobil",
        "UNH": "UnitedHealth", "COST": "Costco", "LLY": "Eli Lilly", "AVGO": "Broadcom",
        "TSLA": "Tesla", "HD": "Home Depot", "CAT": "Caterpillar",
    },
}


def load_live(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        tickers, period="2y", interval="1d", auto_adjust=True,
        group_by="ticker", threads=True, progress=False,
    )
    out = {}
    for t in tickers:
        try:
            d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(d):
                out[t] = d
        except Exception as e:  # noqa: BLE001
            print(f"skip {t}: {e}", file=sys.stderr)
    return out


def load_demo(tickers: list[str]) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=520)
    out = {}
    for n, t in enumerate(tickers):
        drift = rng.normal(0.0004, 0.0004)
        vol = rng.uniform(0.008, 0.022)
        rets = rng.normal(drift, vol, len(idx))
        # add a regime wobble so some names pull back / break out
        rets += 0.004 * np.sin(np.linspace(0, 12 + n % 5, len(idx)))
        close = 100 * np.exp(np.cumsum(rets))
        open_ = close * (1 + rng.normal(0, vol / 3, len(idx)))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, vol, len(idx)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, vol, len(idx)))
        volume = rng.integers(2_000_000, 9_000_000, len(idx)) * (1 + 0.5 * np.abs(rets) / vol)
        out[t] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    flat = {t: (n, g) for g, m in UNIVERSE.items() for t, n in m.items()}
    tickers = list(flat)
    data = load_demo(tickers) if args.demo else load_live(tickers)

    results = []
    for t, df in data.items():
        try:
            r = analyse(df, t, *flat[t])
        except Exception as e:  # noqa: BLE001
            print(f"analyse failed {t}: {e}", file=sys.stderr)
            continue
        if r:
            results.append(r)

    order = {"A": 0, "B": 1, "C": 2, "Watch": 3, "Avoid": 4}
    results.sort(key=lambda r: (order[r["grade"]], -r["score"]))

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "data_asof": max((r["asof"] for r in results), default=None),
        "demo": bool(args.demo),
        "regime": market_regime(results),
        "signals": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {OUT} with {len(results)} instruments "
          f"({sum(1 for r in results if r['grade'] in 'AB')} A/B setups)")


if __name__ == "__main__":
    main()

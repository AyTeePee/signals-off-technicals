"""
Murphy-style signal engine.

Rules are drawn from John J. Murphy, "Technical Analysis of the Financial Markets":
  - Trend (Dow Theory, higher highs / higher lows, 50/200-day MAs, 4-9-18 MA rule)
  - Breakouts (4-week rule, 3% / 2-day confirmation filters, volume confirmation)
  - Retracements (38% / 50% / 62% pullbacks inside a trend)
  - Oscillators (RSI 14 with 30/70, Stochastic 14,3,3 with 20/80, MACD 12,26,9)
  - Volume (On-Balance Volume confirming price)
  - ADX/DMI trend-strength (ADX > 25 trending, falling from >40 = fading)
  - Money management (protective stop, reward/risk minimum, small risk per trade)

Input: a DataFrame with columns Open, High, Low, Close, Volume indexed by date.
Output: a dict (JSON-serialisable) describing the setup, score, entry, stop, targets and risk level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- indicators
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0)


def macd(close: pd.Series, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    signal = ema(line, sig)
    return line, signal, line - signal


def stochastic(df: pd.DataFrame, k=14, smooth=3, d=3):
    lo = df["Low"].rolling(k).min()
    hi = df["High"].rolling(k).max()
    raw = 100 * (df["Close"] - lo) / (hi - lo).replace(0, np.nan)
    fast_k = raw.rolling(smooth).mean()  # slow stochastic %K
    return fast_k, fast_k.rolling(d).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), plus_di, minus_di


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def swing_points(df: pd.DataFrame, k: int = 5):
    """Pivot highs/lows: a bar higher/lower than k bars on each side (confirmed k bars later)."""
    hi, lo = df["High"].values, df["Low"].values
    highs, lows = [], []
    for i in range(k, len(df) - k):
        if hi[i] == hi[i - k : i + k + 1].max():
            highs.append((i, hi[i]))
        if lo[i] == lo[i - k : i + k + 1].min():
            lows.append((i, lo[i]))
    return highs, lows


# ------------------------------------------------------------------- analysis
def _f(x, nd=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def analyse(df: pd.DataFrame, ticker: str, name: str = "", group: str = "") -> dict | None:
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 220:
        return None

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    sma10, sma20, sma50, sma200 = sma(c, 10), sma(c, 20), sma(c, 50), sma(c, 200)
    ma4, ma9, ma18 = sma(c, 4), sma(c, 9), sma(c, 18)
    rsi14 = rsi(c)
    macd_line, macd_sig, macd_hist = macd(c)
    stoch_k, stoch_d = stochastic(df)
    atr14 = atr(df)
    adx14, pdi, mdi = adx(df)
    obv_s = obv(df)
    obv_ma = sma(obv_s, 20)
    vol_ma = sma(v, 20)

    i = len(df) - 1
    close = c.iloc[i]
    a = atr14.iloc[i]
    if not np.isfinite(a) or a <= 0:
        return None

    # ---- Trend (Dow Theory + moving averages)
    highs, lows = swing_points(df, 5)
    higher_highs = len(highs) >= 2 and highs[-1][1] > highs[-2][1]
    higher_lows = len(lows) >= 2 and lows[-1][1] > lows[-2][1]
    lower_highs = len(highs) >= 2 and highs[-1][1] < highs[-2][1]
    lower_lows = len(lows) >= 2 and lows[-1][1] < lows[-2][1]
    above200 = close > sma200.iloc[i]
    above50 = close > sma50.iloc[i]
    ma50_rising = sma50.iloc[i] > sma50.iloc[i - 10]
    ma200_rising = sma200.iloc[i] > sma200.iloc[i - 20]
    ma_stack = (ma4.iloc[i] > ma9.iloc[i] > ma18.iloc[i])  # 4-9-18 Rule
    trend_pts = 0
    trend_pts += 10 if above200 else 0
    trend_pts += 5 if ma200_rising else 0
    trend_pts += 5 if above50 and ma50_rising else 0
    trend_pts += 5 if (higher_highs and higher_lows) else 0
    trend_pts += 5 if ma_stack else 0
    if higher_highs and higher_lows and above200:
        trend = "Uptrend"
    elif lower_highs and lower_lows and not above200:
        trend = "Downtrend"
    else:
        trend = "Sideways / mixed"

    # ---- Last swing low / high and retracement
    last_low = lows[-1][1] if lows else float(l.iloc[-20:].min())
    last_high = max((p for _, p in highs[-3:]), default=float(h.iloc[-60:].max()))
    rng = max(last_high - last_low, 1e-9)
    retrace = (last_high - close) / rng  # 0 = at the high, 1 = back at the low
    in_fib_zone = 0.33 <= retrace <= 0.66 and trend == "Uptrend"

    # ---- Breakout (4-week rule + volume + close-based filter)
    prior_high_20 = h.iloc[i - 20 : i].max()
    broke_out = close > prior_high_20 and c.iloc[i - 1] <= prior_high_20 * 1.03
    broke_out_3pct = close > prior_high_20 * 1.03  # Murphy's 3% penetration filter
    two_day = c.iloc[i] > prior_high_20 and c.iloc[i - 1] > prior_high_20
    vol_ratio = v.iloc[i] / vol_ma.iloc[i] if vol_ma.iloc[i] else 1.0
    vol_confirm = vol_ratio >= 1.3

    # ---- Pullback bounce inside uptrend (buy dips toward 20/50-day MA)
    near_ma = min(abs(close - sma20.iloc[i]), abs(close - sma50.iloc[i])) <= 0.75 * a
    bounce = close > c.iloc[i - 1] and close > df["Open"].iloc[i]  # up close, higher than open
    pulled_back = h.iloc[i - 10 : i].max() > close * 1.02

    # ---- Oscillators
    r = rsi14.iloc[i]
    r_prev = rsi14.iloc[i - 1]
    macd_cross_up = macd_hist.iloc[i] > 0 >= macd_hist.iloc[i - 1] or (
        macd_line.iloc[i] > macd_sig.iloc[i] and macd_line.iloc[i - 2 : i].min() <= macd_sig.iloc[i - 2 : i].max()
        and macd_hist.iloc[i] > macd_hist.iloc[i - 1] > macd_hist.iloc[i - 2]
        and macd_hist.iloc[i - 3 : i].min() < 0
    )
    macd_bull = macd_line.iloc[i] > macd_sig.iloc[i]
    stoch_cross_up = stoch_k.iloc[i] > stoch_d.iloc[i] and stoch_k.iloc[i - 1] <= stoch_d.iloc[i - 1] and stoch_k.iloc[i - 1] < 30
    rsi_recover = r_prev < 40 <= r or (30 <= r <= 55 and r > r_prev)

    # ---- Volume / OBV confirmation
    obv_up = obv_s.iloc[i] > obv_ma.iloc[i] and obv_s.iloc[i] > obv_s.iloc[i - 10]

    # ---- Trend strength (ADX / DMI)
    adx_now, adx_prev = adx14.iloc[i], adx14.iloc[i - 5]
    trending = adx_now >= 25 and pdi.iloc[i] > mdi.iloc[i]
    adx_fading = adx_now > 40 and adx_now < adx_prev

    # ---- Setup classification (long side; Murphy-style)
    setups = []
    if broke_out and trend != "Downtrend":
        setups.append("Breakout (4-week high)")
    if trend == "Uptrend" and near_ma and pulled_back and (bounce or stoch_cross_up or rsi_recover):
        setups.append("Pullback to MA in uptrend")
    if trend == "Uptrend" and in_fib_zone and (bounce or stoch_cross_up):
        setups.append(f"{int(round(retrace*100))}% retracement bounce")
    if macd_cross_up and above200 and trend != "Downtrend":
        setups.append("MACD bullish cross")
    if (ma4.iloc[i] > ma9.iloc[i] > ma18.iloc[i]) and not (ma4.iloc[i - 1] > ma9.iloc[i - 1] > ma18.iloc[i - 1]):
        setups.append("4-9-18 MA alignment")

    # ---- Score (0-100): trend 25, setup 25, momentum 20, volume 15, strength 15
    score = trend_pts  # up to 30 -> scale to 25
    score = score * 25 / 30
    sp = 0
    if setups:
        sp += 15 + min(10, 4 * (len(setups) - 1))
    sp += 3 if (broke_out and two_day) else 0
    sp += 3 if broke_out_3pct else 0
    score += min(25, sp)
    mom = 0
    mom += 8 if macd_bull else 0
    mom += 6 if (30 <= r <= 65) else (2 if r < 30 else 0)
    mom += 6 if (stoch_cross_up or stoch_k.iloc[i] > stoch_d.iloc[i]) else 0
    score += min(20, mom)
    vol_pts = (8 if obv_up else 0) + (7 if vol_confirm else 0)
    score += vol_pts
    st = (10 if trending else 0) + (5 if adx_now >= 20 and not adx_fading else 0)
    score += st
    # penalties: overbought / downtrend / extended
    ext = (close - sma50.iloc[i]) / a  # ATRs above 50-day MA
    if r > 75:
        score -= 10
    if trend == "Downtrend":
        score -= 20
    if ext > 4:
        score -= 8
    if adx_fading:
        score -= 5
    score = int(max(0, min(100, round(score))))

    # ---- Entry, stop, targets (protective stop below support; Murphy stresses stops + reward/risk)
    swing_stop = last_low - 0.25 * a
    atr_stop = close - 2.0 * a
    stop = max(swing_stop, atr_stop)  # tighter of the two, but never inside 1 ATR
    stop = min(stop, close - 1.0 * a)
    risk = close - stop
    t1 = close + 2.0 * risk  # 2:1
    measured = close + (last_high - last_low)  # measuring-move style target
    t2 = max(last_high if last_high > close else close + 3 * risk, close + 3.0 * risk)
    rr1 = (t1 - close) / risk
    rr_swing = ((last_high if last_high > close * 1.005 else measured) - close) / risk
    entry_trigger = close if (broke_out or bounce) else max(close, h.iloc[i]) * 1.001

    # ---- Risk level
    risk_pct = risk / close * 100
    atr_pct = a / close * 100
    risk_pts = 0
    reasons = []
    if risk_pct > 8:
        risk_pts += 2; reasons.append(f"wide stop ({risk_pct:.1f}%)")
    elif risk_pct > 5:
        risk_pts += 1; reasons.append(f"moderately wide stop ({risk_pct:.1f}%)")
    if atr_pct > 3.5:
        risk_pts += 2; reasons.append(f"high volatility (ATR {atr_pct:.1f}%)")
    elif atr_pct > 2.2:
        risk_pts += 1; reasons.append(f"elevated volatility (ATR {atr_pct:.1f}%)")
    if r > 70:
        risk_pts += 2; reasons.append(f"overbought (RSI {r:.0f})")
    elif r > 65:
        risk_pts += 1; reasons.append(f"RSI stretched ({r:.0f})")
    if ext > 4:
        risk_pts += 2; reasons.append("extended far above 50-day MA")
    elif ext > 2.5:
        risk_pts += 1; reasons.append("extended above 50-day MA")
    if adx_fading:
        risk_pts += 1; reasons.append("ADX fading from high level")
    if trend != "Uptrend":
        risk_pts += 1; reasons.append(f"trend is {trend.lower()}")
    if not above200:
        risk_pts += 1; reasons.append("below 200-day MA")
    if rr1 < 2:
        risk_pts += 1
    if not reasons:
        reasons.append("orderly volatility, trend intact, stop is close")
    risk_level = "Low" if risk_pts <= 1 else "Moderate" if risk_pts <= 3 else "High"

    # position size for a 1% account risk (Murphy: keep per-trade risk small)
    shares_per_10k = int((10000 * 0.01) / risk) if risk > 0 else 0

    # ---- Grade
    actionable = bool(setups) and trend != "Downtrend"
    if actionable and score >= 70 and risk_level != "High":
        grade = "A"
    elif actionable and score >= 55:
        grade = "B"
    elif actionable and score >= 40:
        grade = "C"
    else:
        grade = "Watch" if trend == "Uptrend" and score >= 45 else "Avoid"

    # ---- Plain-English rationale
    why = []
    why.append(f"Trend: {trend.lower()}" + (", above 200-day MA" if above200 else ", below 200-day MA"))
    if setups:
        why.append("Setup: " + "; ".join(setups))
    why.append(f"RSI {r:.0f}, MACD {'bullish' if macd_bull else 'bearish'}, ADX {adx_now:.0f}")
    if obv_up:
        why.append("OBV confirms price")
    if vol_confirm:
        why.append(f"Volume {vol_ratio:.1f}x average")

    tail = df.iloc[-90:]
    spark = [round(float(x), 2) for x in c.iloc[-60:].tolist()]

    return {
        "ticker": ticker,
        "name": name,
        "group": group,
        "asof": df.index[-1].strftime("%Y-%m-%d"),
        "close": _f(close),
        "change_pct": _f((close / c.iloc[i - 1] - 1) * 100),
        "trend": trend,
        "grade": grade,
        "score": score,
        "setups": setups,
        "entry": _f(entry_trigger),
        "stop": _f(stop),
        "target1": _f(t1),
        "target2": _f(t2),
        "reward_risk_t1": _f(rr1, 1),
        "risk_pct": _f(risk_pct, 1),
        "risk_level": risk_level,
        "risk_reasons": reasons,
        "shares_per_10k_at_1pct": shares_per_10k,
        "why": why,
        "ind": {
            "rsi": _f(r, 0),
            "macd_hist": _f(macd_hist.iloc[i], 3),
            "stoch_k": _f(stoch_k.iloc[i], 0),
            "adx": _f(adx_now, 0),
            "atr": _f(a),
            "atr_pct": _f(atr_pct, 1),
            "sma50": _f(sma50.iloc[i]),
            "sma200": _f(sma200.iloc[i]),
            "vol_ratio": _f(vol_ratio, 1),
            "retrace_pct": _f(retrace * 100, 0),
            "support": _f(last_low),
            "resistance": _f(last_high),
        },
        "spark": spark,
    }


def market_regime(results: list[dict]) -> dict:
    """Breadth + intermarket read (Murphy's Intermarket Technical Analysis chapters)."""
    by = {r["ticker"]: r for r in results}
    up = sum(1 for r in results if r["trend"] == "Uptrend")
    breadth = up / max(1, len(results))

    def tr(t):
        return by[t]["trend"] if t in by else None

    notes = []
    if tr("SPY"):
        notes.append(f"S&P 500 (SPY): {tr('SPY').lower()}")
    if tr("TLT") and tr("SPY"):
        if tr("TLT") == "Uptrend" and tr("SPY") == "Uptrend":
            notes.append("Bonds and stocks both rising: supportive for equities")
        elif tr("TLT") == "Downtrend" and tr("SPY") == "Uptrend":
            notes.append("Bond prices falling (yields rising) while stocks rise: watch for pressure on equities")
    if tr("UUP") == "Uptrend":
        notes.append("Dollar strengthening: headwind for commodities")
    if tr("GLD") == "Uptrend" and tr("UUP") != "Uptrend":
        notes.append("Gold rising against a soft dollar: inflation/hedge bid")
    label = "Risk-on" if breadth >= 0.6 else "Risk-off" if breadth <= 0.35 else "Mixed"
    return {"label": label, "breadth_pct": round(breadth * 100), "notes": notes}

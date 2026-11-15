"""Ichimoku Kinko Hyo (classic 9 / 26 / 52, displacement 26) for the sector drill-down.

Pure pandas / numpy. `compute` returns lines on an index that extends `disp` business days past the
last bar (the cloud is projected forward); `read` summarises the latest bar; `describe` turns that
into plain-English lines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import indicators as ind

TENKAN, KIJUN, SENKOU_B, DISP = 9, 26, 52, 26


def _mid(high: pd.Series, low: pd.Series, n: int) -> pd.Series:
    return (high.rolling(n).max() + low.rolling(n).min()) / 2


def compute(
    df: pd.DataFrame,
    tenkan: int = TENKAN,
    kijun: int = KIJUN,
    senkou_b: int = SENKOU_B,
    disp: int = DISP,
) -> pd.DataFrame:
    """tenkan, kijun, span_a, span_b, chikou on [df.index + `disp` future business days].

    span_a / span_b are plotted `disp` bars ahead of the bar that produced them;
    chikou is the close plotted `disp` bars back.
    """
    h, l, c = df["High"], df["Low"], df["Close"]
    idx = df.index
    n = len(idx)
    t = _mid(h, l, tenkan)
    k = _mid(h, l, kijun)
    raw_a = (t + k) / 2
    raw_b = _mid(h, l, senkou_b)

    future = pd.bdate_range(idx[-1] + pd.Timedelta(days=1), periods=disp)
    ext = idx.append(future)
    out = pd.DataFrame(index=ext)
    out["tenkan"] = t.reindex(ext)
    out["kijun"] = k.reindex(ext)

    span_a = np.full(len(ext), np.nan)
    span_b = np.full(len(ext), np.nan)
    span_a[disp: disp + n] = raw_a.values
    span_b[disp: disp + n] = raw_b.values
    out["span_a"], out["span_b"] = span_a, span_b

    chik = np.full(len(ext), np.nan)
    if n > disp:
        chik[: n - disp] = c.values[disp:]
    out["chikou"] = chik
    return out


def _sgn(x: float) -> int:
    return int(np.sign(x)) if pd.notna(x) else 0


def _where(price: float, top: float, bot: float) -> str:
    if pd.isna(top) or pd.isna(bot):
        return "n/a"
    return "above" if price > top else "below" if price < bot else "inside"


def read(
    df: pd.DataFrame,
    tenkan: int = TENKAN,
    kijun: int = KIJUN,
    senkou_b: int = SENKOU_B,
    disp: int = DISP,
) -> dict | None:
    """Latest-bar Ichimoku state, or None when there is not enough history (needs senkou_b + disp bars)."""
    n = len(df)
    if n < senkou_b + disp:
        return None
    ich = compute(df, tenkan, kijun, senkou_b, disp)
    close = float(df["Close"].iloc[-1])
    a_now, b_now = ich["span_a"].iloc[n - 1], ich["span_b"].iloc[n - 1]
    if pd.isna(a_now) or pd.isna(b_now):
        return None
    top, bot = max(a_now, b_now), min(a_now, b_now)
    pos = _where(close, top, bot)

    # cloud projected 26 bars ahead, and whether its colour flips before then
    a_f, b_f = ich["span_a"].iloc[-1], ich["span_b"].iloc[-1]
    future_green = bool(a_f >= b_f)
    s_now = _sgn(a_now - b_now)
    twist_in = None
    if s_now != 0:
        diff = (ich["span_a"].iloc[n:] - ich["span_b"].iloc[n:]).values
        for i, v in enumerate(diff, start=1):
            if pd.notna(v) and _sgn(v) not in (0, s_now):
                twist_in = i
                break

    t_now, k_now = ich["tenkan"].iloc[n - 1], ich["kijun"].iloc[n - 1]

    # last Tenkan / Kijun cross
    sign = np.sign((ich["tenkan"].iloc[:n] - ich["kijun"].iloc[:n]).dropna())
    tk = {"since": None, "dir": None, "loc": "n/a", "strength": "n/a"}
    if len(sign) > 1 and sign.iloc[-1] != 0:
        cur = sign.iloc[-1]
        diff_pos = np.where(sign.values != cur)[0]
        if diff_pos.size:
            cross_i = diff_pos[-1] + 1
            cross_bar = sign.index[cross_i]
            tk["since"] = int(len(sign) - 1 - cross_i)
            tk["dir"] = "bullish" if cur > 0 else "bearish"
            ci = ich.index.get_loc(cross_bar)
            loc = _where(ich["tenkan"].iloc[ci], max(ich["span_a"].iloc[ci], ich["span_b"].iloc[ci]),
                         min(ich["span_a"].iloc[ci], ich["span_b"].iloc[ci]))
            tk["loc"] = loc
            if loc == "inside":
                tk["strength"] = "neutral"
            elif loc != "n/a":
                with_trend = (cur > 0 and loc == "above") or (cur < 0 and loc == "below")
                tk["strength"] = "strong" if with_trend else "weak"

    # Chikou: today's close vs price (and cloud) 26 bars ago
    c26 = float(df["Close"].iloc[n - 1 - disp])
    a26, b26 = ich["span_a"].iloc[n - 1 - disp], ich["span_b"].iloc[n - 1 - disp]
    chik_cloud = _where(close, max(a26, b26), min(a26, b26)) if pd.notna(a26) and pd.notna(b26) else "n/a"

    comp = [
        1 if pos == "above" else -1 if pos == "below" else 0,
        _sgn(t_now - k_now),
        _sgn(close - c26),
        1 if future_green else -1,
    ]
    score = int(sum(comp))
    if pos == "inside":
        label = "Neutral (inside cloud)"
    elif score >= 3:
        label = "Strong bullish"
    elif score >= 1:
        label = "Bullish"
    elif score == 0:
        label = "Mixed"
    elif score >= -2:
        label = "Bearish"
    else:
        label = "Strong bearish"

    return {
        "close": close,
        "pos": pos,
        "top": float(top),
        "bot": float(bot),
        "thick_pct": float((top - bot) / close * 100),
        "now_green": bool(a_now >= b_now),
        "future_green": future_green,
        "twist_in": twist_in,
        "tenkan": float(t_now),
        "kijun": float(k_now),
        "tk_bull": bool(t_now > k_now),
        "tk": tk,
        "close_vs_kijun": float((close / k_now - 1) * 100),
        "c26": c26,
        "chikou_above_price": bool(close > c26),
        "chikou_cloud": chik_cloud,
        "score": score,
        "label": label,
    }


def describe(r: dict | None) -> list:
    """Plain-English Ichimoku read (descriptive, not a trade signal)."""
    if r is None:
        return ["**Ichimoku:** not enough history (needs about 78 daily bars)."]
    lines = []
    thick = "thin" if r["thick_pct"] < 2.5 else "thick" if r["thick_pct"] >= 6 else "average-thickness"
    support = {"thin": "weak", "average-thickness": "moderate", "thick": "strong"}[thick]

    if r["pos"] == "above":
        gap = (r["close"] / r["top"] - 1) * 100
        lines.append(
            f"**Price vs cloud:** close {r['close']:,.2f} is above the cloud (top {r['top']:,.2f}, bottom {r['bot']:,.2f}), "
            f"{gap:+.1f}% over the cloud top. The cloud is {thick} ({r['thick_pct']:.1f}% of price), so the support under price is {support}."
        )
    elif r["pos"] == "below":
        gap = (r["close"] / r["bot"] - 1) * 100
        lines.append(
            f"**Price vs cloud:** close {r['close']:,.2f} is below the cloud (bottom {r['bot']:,.2f}, top {r['top']:,.2f}), "
            f"{gap:+.1f}% from the cloud bottom. The cloud is {thick} ({r['thick_pct']:.1f}% of price), so the resistance overhead is {support}."
        )
    else:
        lines.append(
            f"**Price vs cloud:** close {r['close']:,.2f} is inside the cloud ({r['bot']:,.2f} – {r['top']:,.2f}). "
            "Ichimoku treats this as a neutral, no-trend zone until price closes above the top or below the bottom."
        )

    ahead = "green (Span A above Span B, bullish)" if r["future_green"] else "red (Span A below Span B, bearish)"
    twist = f" The cloud changes colour in about {r['twist_in']} bars." if r["twist_in"] else ""
    lines.append(f"**Cloud ahead (26 bars):** projected {ahead}; the current cloud is {'green' if r['now_green'] else 'red'}.{twist}")

    tk = r["tk"]
    rel = "above" if r["tk_bull"] else "below"
    cross = (
        f" The last cross was {tk['since']} bars ago ({tk['dir']}, made {tk['loc']} the cloud, a {tk['strength']} signal)."
        if tk["since"] is not None
        else " No Tenkan/Kijun cross in the available history."
    )
    lines.append(
        f"**Tenkan / Kijun:** Tenkan (9) {r['tenkan']:,.2f} is {rel} Kijun (26) {r['kijun']:,.2f}, "
        f"{'bullish' if r['tk_bull'] else 'bearish'} momentum.{cross} "
        f"Close is {r['close_vs_kijun']:+.1f}% {'above' if r['close_vs_kijun'] >= 0 else 'below'} Kijun."
    )

    cp = "above" if r["chikou_above_price"] else "below"
    cc = r["chikou_cloud"]
    if r["chikou_above_price"] and cc == "above":
        verdict = "confirming the uptrend (clear space behind it)"
    elif (not r["chikou_above_price"]) and cc == "below":
        verdict = "confirming the downtrend"
    else:
        verdict = "a mixed confirmation (the lagging span is obstructed)"
    lines.append(
        f"**Chikou span:** today's close is {cp} the price 26 bars ago ({r['c26']:,.2f})"
        + (f" and {cc} the cloud from that time" if cc != "n/a" else "")
        + f", {verdict}."
    )

    if r["pos"] == "above":
        levels = (
            f"Watch Kijun {r['kijun']:,.2f} and the cloud top {r['top']:,.2f}: a close below Kijun is the first sign of "
            "weakness, and a close back inside the cloud would neutralise the read."
        )
    elif r["pos"] == "below":
        levels = (
            f"Watch Kijun {r['kijun']:,.2f} and the cloud bottom {r['bot']:,.2f} as resistance: a close above Kijun is the first "
            "sign of recovery, and a close back inside the cloud would neutralise the read."
        )
    else:
        levels = f"Bullish above {r['top']:,.2f} (cloud top), bearish below {r['bot']:,.2f} (cloud bottom)."
    lines.append(
        f"**Ichimoku read:** {r['label']} (score {r['score']:+d} of ±4, from price vs cloud, Tenkan vs Kijun, "
        f"Chikou vs price and cloud colour ahead). {levels}"
    )
    return lines


# ---------------------------------------------------------------------------
# Swing setup: FXStreet / Ian Coleman "basic Ichimoku strategy" (Part 1)
#   1. Red cloud AND red cloud projected 26 candles ahead -> sell trades only (green/green -> buys only)
#      with thick cloud cover; a thin cloud is not a clean signal
#   2. Lagging line below (sell) / above (buy) price 26 candles back confirms the structure
#   3. Execute at Span A: the trigger candle touches the cloud and is rejected
#   4. Stop loss on the other side of the trigger candle
#   5. Target 2:1 reward to risk
# Details the video leaves open are set by the parameters below and listed in the app.
# ---------------------------------------------------------------------------
RR_DEFAULT = 2.0
THICK_ATR_DEFAULT = 1.0  # minimum cloud thickness in ATRs ("thick cloud cover"; the video gives no number)


def setup_frame(
    df: pd.DataFrame,
    rr: float = RR_DEFAULT,
    min_thick_atr: float = THICK_ATR_DEFAULT,
    atr_n: int = 14,
    disp: int = DISP,
) -> pd.DataFrame:
    """Per-bar filters and trigger candles. Entry = trigger close, stop = trigger candle extreme, target = rr x risk."""
    n = len(df)
    ich = compute(df, disp=disp)
    ix = df.index
    a = pd.Series(ich["span_a"].values[:n], index=ix)
    b = pd.Series(ich["span_b"].values[:n], index=ix)
    fa = pd.Series(ich["span_a"].values[disp: disp + n], index=ix)   # cloud projected `disp` bars ahead of each bar
    fb = pd.Series(ich["span_b"].values[disp: disp + n], index=ix)
    o, h, l, c = (df[k] for k in ("Open", "High", "Low", "Close"))
    atr = ind.atr(h, l, c, atr_n)

    top = a.where(a >= b, b)
    bot = a.where(a <= b, b)
    red, green = a < b, a > b
    fred, fgreen = fa < fb, fa > fb
    thick_atr = (top - bot) / atr
    thick = thick_atr >= min_thick_atr
    c26 = c.shift(disp)
    lag_dn, lag_up = c < c26, c > c26
    prev_c = c.shift(1)

    # Span A is the cloud edge nearest to price in a trending setup: the bottom of a red cloud, the top of a green one
    sell_trig = red & fred & thick & lag_dn & (h >= a) & (c < a) & (c < o) & (prev_c < a)
    buy_trig = green & fgreen & thick & lag_up & (l <= a) & (c > a) & (c > o) & (prev_c > a)
    side = pd.Series(np.where(sell_trig, "Sell", np.where(buy_trig, "Buy", "")), index=ix)
    stop = pd.Series(np.where(sell_trig, h, np.where(buy_trig, l, np.nan)), index=ix)
    risk = (c - stop).abs()
    target = pd.Series(
        np.where(sell_trig, c - rr * risk, np.where(buy_trig, c + rr * risk, np.nan)), index=ix
    )
    return pd.DataFrame(
        {
            "span_a": a, "span_b": b, "top": top, "bot": bot, "fa": fa, "fb": fb,
            "red": red, "green": green, "fred": fred, "fgreen": fgreen,
            "thick": thick, "thick_atr": thick_atr, "lag_dn": lag_dn, "lag_up": lag_up, "c26": c26, "atr": atr,
            "trig_side": side, "entry": c.where(side != ""), "stop": stop, "target": target,
        }
    )


def simulate(df: pd.DataFrame, sf: pd.DataFrame, rr: float = RR_DEFAULT) -> pd.DataFrame:
    """Walk each trigger forward to the stop or the target. One trade at a time; the stop wins a same-bar tie."""
    n = len(df)
    idx = df.index
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    cols = ["entry_date", "side", "entry", "stop", "target", "risk_pct", "exit_date", "result", "R", "bars", "entry_i", "exit_i"]
    rows = []
    busy_until = -1
    for t in np.flatnonzero(sf["trig_side"].values != ""):
        if t <= busy_until:
            continue
        side = sf["trig_side"].iloc[t]
        entry, stop, target = float(sf["entry"].iloc[t]), float(sf["stop"].iloc[t]), float(sf["target"].iloc[t])
        risk = abs(entry - stop)
        if not risk > 0:
            continue
        result, exit_i, r = "Open", None, np.nan
        for j in range(t + 1, n):
            hit_stop = hi[j] >= stop if side == "Sell" else lo[j] <= stop
            hit_tgt = lo[j] <= target if side == "Sell" else hi[j] >= target
            if hit_stop:
                result, exit_i, r = "Stopped", j, -1.0
                break
            if hit_tgt:
                result, exit_i, r = "Target", j, float(rr)
                break
        if exit_i is None:  # still open: mark to the last close
            r = (entry - cl[-1]) / risk if side == "Sell" else (cl[-1] - entry) / risk
        busy_until = exit_i if exit_i is not None else n
        rows.append(
            {
                "entry_date": idx[t], "side": side, "entry": entry, "stop": stop, "target": target,
                "risk_pct": risk / entry * 100, "exit_date": idx[exit_i] if exit_i is not None else pd.NaT,
                "result": result, "R": float(r), "bars": int((exit_i if exit_i is not None else n - 1) - t),
                "entry_i": int(t), "exit_i": exit_i,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _stats(trades: pd.DataFrame) -> dict:
    closed = trades[trades["result"].isin(["Target", "Stopped"])] if len(trades) else trades
    wins = int((closed["result"] == "Target").sum()) if len(closed) else 0
    return {
        "total": int(len(trades)),
        "closed": int(len(closed)),
        "wins": wins,
        "losses": int(len(closed)) - wins,
        "open": int((trades["result"] == "Open").sum()) if len(trades) else 0,
        "win_rate": wins / len(closed) * 100 if len(closed) else np.nan,
        "avg_r": float(closed["R"].mean()) if len(closed) else np.nan,
        "total_r": float(closed["R"].sum()) if len(closed) else 0.0,
    }


def analyze(
    df: pd.DataFrame,
    rr: float = RR_DEFAULT,
    min_thick_atr: float = THICK_ATR_DEFAULT,
    atr_n: int = 14,
) -> dict | None:
    """Latest-bar status of the five-rule setup, the planned trade, and the history of past triggers."""
    n = len(df)
    if n < SENKOU_B + DISP:
        return None
    sf = setup_frame(df, rr, min_thick_atr, atr_n)
    L = sf.iloc[-1]
    if pd.isna(L["span_a"]) or pd.isna(L["span_b"]):
        return None
    trades = simulate(df, sf, rr)
    stats = _stats(trades)

    o, h, l, c = (float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close"))
    a, b = float(L["span_a"]), float(L["span_b"])
    atr = float(L["atr"]) if pd.notna(L["atr"]) else np.nan
    side = "Sell" if a < b else "Buy" if a > b else None
    base = {"trades": trades, "stats": stats, "rr": rr, "min_thick_atr": min_thick_atr, "side": side,
            "checks": [], "entry": None, "stop": None, "target": None, "risk_pct": None, "watch": None}
    if side is None:
        return {**base, "label": "None", "state": "No trade: the cloud is flat (Span A equals Span B)."}

    sell = side == "Sell"
    colour = "red" if sell else "green"
    edge = float(L["bot"] if sell else L["top"])
    fut_ok = bool(L["fred"] if sell else L["fgreen"])
    price_ok = c < edge if sell else c > edge
    thick_ok = bool(L["thick"])
    lag_ok = bool(L["lag_dn"] if sell else L["lag_up"])
    trig = L["trig_side"] == side
    checks = [
        (f"Cloud is {colour}", True, f"Span A {a:,.2f} {'<' if sell else '>'} Span B {b:,.2f}"),
        (f"Cloud 26 bars ahead is {colour}", fut_ok, f"projected Span A {L['fa']:,.2f} vs Span B {L['fb']:,.2f}"),
        (f"Price {'below' if sell else 'above'} the cloud", price_ok, f"close {c:,.2f} vs cloud {'bottom' if sell else 'top'} {edge:,.2f}"),
        ("Cloud cover thick enough", thick_ok, f"{L['thick_atr']:.1f} ATR thick vs minimum {min_thick_atr:.1f}"),
        (f"Lagging line {'below' if sell else 'above'} price 26 bars back", lag_ok, f"close {c:,.2f} vs {L['c26']:,.2f} 26 bars ago"),
        ("Trigger candle at Span A", trig, f"high {h:,.2f} / low {l:,.2f} / close {c:,.2f} vs Span A {a:,.2f}"),
    ]
    filters_ok = all(ok for _, ok, _ in checks[:5])
    direction_ok = all(ok for _, ok, _ in checks[:3])
    failing = [f"{lab} ({det})" for lab, ok, det in checks[:5] if not ok]

    out = {**base, "checks": checks}
    if filters_ok and trig:
        risk = abs(c - (h if sell else l))
        stop = h if sell else l
        target = c - rr * risk if sell else c + rr * risk
        out.update(
            label=f"{side} trigger", entry=c, stop=stop, target=target, risk_pct=risk / c * 100,
            state=f"{side} trigger on the latest candle: every filter passes and the candle was rejected at Span A.",
        )
    elif filters_ok:
        out.update(
            label=f"{side} setup", watch=a,
            state=f"{side} setup is ready: all filters pass and the trade is waiting for a trigger candle at Span A.",
        )
    elif direction_ok:
        out.update(
            label=f"{side} bias",
            state=f"{side} bias only: the cloud points {side.lower()}, but these filters are not met: " + "; ".join(failing) + ".",
        )
    else:
        out.update(label="None", state="No trade. Unmet filters: " + "; ".join(failing) + ".")
    if out["label"] in (f"{side} setup", f"{side} bias") and price_ok:
        out["watch"] = a
    out["atr"] = atr
    out["close"] = c
    return out


def describe_setup(an: dict | None) -> list:
    """Plain-English status, checklist, trade plan and back-test summary."""
    if an is None:
        return ["**Ichimoku swing setup:** not enough history (about 78 daily bars)."]
    lines = [f"**Setup status:** {an['state']}"]
    if an["checks"]:
        lines.append(
            f"**Checklist ({an['side']} side):** "
            + " · ".join(f"{'✔' if ok else '✘'} {lab}" for lab, ok, _ in an["checks"])
        )

    rr = an["rr"]
    side = an["side"]
    if an["label"].endswith("trigger"):
        lines.append(
            f"**Trade plan ({side}):** enter at the trigger candle's close {an['entry']:,.2f}; stop "
            f"{'above' if side == 'Sell' else 'below'} the trigger candle at {an['stop']:,.2f} "
            f"(risk {an['risk_pct']:.1f}% of price); profit target {rr:g}:1 at {an['target']:,.2f}."
        )
    elif an["watch"] is not None and side:
        a = an["watch"]
        c = an["close"]
        dist = f"{(a / c - 1) * 100:+.1f}%"
        far = False
        if an["atr"] and an["atr"] > 0:
            atr_dist = abs(a - c) / an["atr"]
            dist += f", {atr_dist:.1f} ATR"
            far = atr_dist >= 3
        direction = "rallies up into" if side == "Sell" else "pulls back down into"
        lines.append(
            f"**Trade plan ({side}):** wait for a {'red' if side == 'Sell' else 'green'} candle that {direction} Span A at {a:,.2f} "
            f"({dist} from the close) and closes back {'below' if side == 'Sell' else 'above'} it. Enter at that close, put the stop "
            f"{'above' if side == 'Sell' else 'below'} the candle's {'high' if side == 'Sell' else 'low'}, and target {rr:g}:1."
            + (" Price is well away from the cloud, which the video calls overextended, so this may be a long wait." if far else "")
        )
    else:
        lines.append("**Trade plan:** none until the cloud, price position, thickness and lagging-line filters all agree.")

    s = an["stats"]
    if s["total"] == 0:
        lines.append("**Back-test on this chart:** no trigger candles in the available history.")
    else:
        wr = f"{s['win_rate']:.0f}% win rate, " if s["closed"] else ""
        avg = f"average {s['avg_r']:+.2f}R, total {s['total_r']:+.1f}R. " if s["closed"] else ""
        lines.append(
            f"**Back-test on this chart:** {s['total']} trade(s): {s['wins']} reached the {rr:g}:1 target, {s['losses']} stopped out, "
            f"{s['open']} still open. {wr}{avg}"
            "Tiny sample on one chart, no costs or slippage, and the stop is assumed to hit first if both levels trade in one bar."
        )
    return lines

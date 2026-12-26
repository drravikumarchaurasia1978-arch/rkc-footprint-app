import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="RKC Footprint Radar", layout="wide")
st.title("RKC Footprint Imbalance & VWAP Radar")

uploaded = st.file_uploader("OHLCV CSV अपलोड करें (datetime,open,high,low,close,volume)", type=["csv"])

col1, col2, col3, col4 = st.columns(4)
imb_ratio = col1.slider("Imbalance Ratio (x)", 1.5, 6.0, 3.0, 0.5)
vol_mult = col2.slider("Volume Spike (x)", 1.0, 4.0, 1.5, 0.1)
wick_ratio = col3.slider("Absorption Wick", 0.30, 0.85, 0.55, 0.05)
rr_target = col4.slider("Target RR", 1.0, 4.0, 2.0, 0.5)

def compute_session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    dates = df.index.date
    return pv.groupby(dates).cumsum() / df["volume"].groupby(dates).cumsum().replace(0, np.nan)

def run_scan(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [c.lower() for c in d.columns]
    d["vwap"] = compute_session_vwap(d)
    d["ema"] = d["close"].ewm(span=20, adjust=False).mean()
    d["vol_spike"] = d["volume"] >= d["volume"].rolling(20, min_periods=1).mean() * vol_mult

    rng = np.maximum(d["high"] - d["low"], 1e-6)
    body = (d["close"] - d["open"]).abs()
    uw = d["high"] - np.maximum(d["open"], d["close"])
    lw = np.minimum(d["open"], d["close"]) - d["low"]

    bull = d["close"] >= d["open"]
    buy_p = np.where(bull, d["volume"] * (body / rng + (lw / rng) * 0.5), d["volume"] * ((lw / rng) * 0.5))
    sell_p = np.where(~bull, d["volume"] * (body / rng + (uw / rng) * 0.5), d["volume"] * ((uw / rng) * 0.5))
    delta = buy_p - sell_p

    bull_abs = (lw / rng >= wick_ratio) & d["vol_spike"] & (d["close"] >= d["vwap"] * 0.998)
    bear_abs = (uw / rng >= wick_ratio) & d["vol_spike"] & (d["close"] <= d["vwap"] * 1.002)

    bull_imb = ((buy_p / np.maximum(sell_p, 1.0)) >= imb_ratio) & (d["close"] > d["open"]) & d["vol_spike"]
    bear_imb = ((sell_p / np.maximum(buy_p, 1.0)) >= imb_ratio) & (d["close"] < d["open"]) & d["vol_spike"]

    bull_stk = bull_imb & bull_imb.shift(1, fill_value=False) & bull_imb.shift(2, fill_value=False)
    bear_stk = bear_imb & bear_imb.shift(1, fill_value=False) & bear_imb.shift(2, fill_value=False)

    d["signal"] = np.where(
        (bull_abs | bull_stk) & (d["close"] >= d["vwap"]) & (delta > 0), "BUY",
        np.where((bear_abs | bear_stk) & (d["close"] <= d["vwap"]) & (delta < 0), "SELL", "NONE")
    )
    return d

if uploaded is not None:
    raw = pd.read_csv(uploaded, parse_dates=["datetime"]).set_index("datetime").sort_index()
    res = run_scan(raw)
    sigs = res[res["signal"] != "NONE"]
    st.metric("कुल सिग्नल", len(sigs))
    st.dataframe(sigs[["open", "close", "volume", "vwap", "ema", "signal"]].tail(50), use_container_width=True)
    st.line_chart(res[["close", "vwap", "ema"]].tail(200))

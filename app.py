import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="RKC Footprint & VWAP Signal Radar",
    layout="wide",
)

st.title("RKC Footprint & VWAP Signal Radar")
st.caption(
    "OHLCV या Footprint CSV के आधार पर BUY CALL / SELL PUT / NO TRADE सिग्नल"
)

# --- Sidebar Parameters ---
st.sidebar.header("सिग्नल पैरामीटर")
vol_spike_mult = st.sidebar.slider("Volume Spike (x)", 1.0, 5.0, 1.5, 0.1)
wick_ratio_min = st.sidebar.slider("Absorption Wick Ratio", 0.2, 0.9, 0.55, 0.05)
imbalance_mult = st.sidebar.slider("Candle / Flow Imbalance (x)", 1.2, 5.0, 2.0, 0.1)
ema_len = st.sidebar.selectbox("Trend EMA Period", [9, 20, 50], index=1)
min_score = st.sidebar.selectbox("Minimum Signal Score (out of 5)", [3, 4, 5], index=1)

st.sidebar.header("सैंपल डेटा या CSV अपलोड")
uploaded_file = st.sidebar.file_uploader("CSV फ़ाइल चुनें", type=["csv"])


def make_sample_data(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-12-24 09:15:00", periods=n, freq="5min")
    steps = rng.normal(0, 12, size=n)
    close = 24200 + np.cumsum(steps)
    open_p = np.roll(close, 1)
    open_p[0] = 24200
    high = np.maximum(open_p, close) + rng.uniform(3, 22, size=n)
    low = np.minimum(open_p, close) - rng.uniform(3, 22, size=n)
    volume = rng.integers(8000, 45000, size=n).astype(float)

    # कुछ स्पष्ट सिग्नल ज़ोन जोड़ें ताकि पहली बार में आउटपुट दिखे
    for pos, direction in [(25, "up"), (55, "down"), (85, "up"), (105, "down")]:
        volume[pos] *= 2.8
        if direction == "up":
            low[pos] = min(open_p[pos], close[pos]) - 45
            high[pos] = max(open_p[pos], close[pos]) + 18
            close[pos] = max(close[pos], high[pos - 1] + 8)
        else:
            high[pos] = max(open_p[pos], close[pos]) + 45
            low[pos] = min(open_p[pos], close[pos]) - 18
            close[pos] = min(close[pos], low[pos - 1] - 8)

    return pd.DataFrame(
        {
            "datetime": idx,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # अलग date और time कॉलम हों तो जोड़ें
    if "datetime" not in df.columns:
        if "date" in df.columns and "time" in df.columns:
            df["datetime"] = pd.to_datetime(
                df["date"].astype(str) + " " + df["time"].astype(str),
                errors="coerce",
            )
        else:
            for cand in ["timestamp", "time", "date"]:
                if cand in df.columns:
                    df["datetime"] = pd.to_datetime(df[cand], errors="coerce")
                    break
    else:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    alias_map = {
        "open": ["open", "o"],
        "high": ["high", "h"],
        "low": ["low", "l"],
        "close": ["close", "c", "ltp"],
        "volume": ["volume", "vol", "v", "qty"],
    }
    for target, aliases in alias_map.items():
        if target not in df.columns:
            for a in aliases:
                if a in df.columns:
                    df[target] = pd.to_numeric(df[a], errors="coerce")
                    break
        else:
            df[target] = pd.to_numeric(df[target], errors="coerce")

    required = ["datetime", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"ज़रूरी कॉलम नहीं मिले: {', '.join(missing)}")

    df = df.dropna(subset=required).sort_values("datetime").reset_index(drop=True)
    if df.empty:
        raise ValueError("वैध डेटा पंक्तियाँ (rows) नहीं मिलीं।")
    return df


def compute_signals(
    df: pd.DataFrame,
    vol_mult: float,
    wick_min: float,
    imb_mult: float,
    ema_period: int,
    req_score: int,
) -> pd.DataFrame:
    out = df.copy()
    out["date_only"] = out["datetime"].dt.date

    # Session VWAP
    tp = (out["high"] + out["low"] + out["close"]) / 3.0
    tp_vol = tp * out["volume"]
    out["vwap"] = tp_vol.groupby(out["date_only"]).cumsum() / out["volume"].groupby(
        out["date_only"]
    ).cumsum().replace(0, np.nan)

    # Rolling support/resistance & EMA
    out["ema"] = out["close"].ewm(span=ema_period, adjust=False).mean()
    out["roll_low"] = out["low"].rolling(20, min_periods=1).min()
    out["roll_high"] = out["high"].rolling(20, min_periods=1).max()
    out["vol_ma"] = out["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
    out["vol_ratio"] = out["volume"] / out["vol_ma"]

    candle_range = (out["high"] - out["low"]).replace(0, np.nan)
    body = (out["close"] - out["open"]).abs()
    lower_wick = np.minimum(out["open"], out["close"]) - out["low"]
    upper_wick = out["high"] - np.maximum(out["open"], out["close"])

    out["lower_wick_ratio"] = (lower_wick / candle_range).fillna(0.0)
    out["upper_wick_ratio"] = (upper_wick / candle_range).fillna(0.0)

    # वैकल्पिक Footprint / Delta कॉलम यदि CSV में मौजूद हों
    has_delta = "delta" in out.columns
    if has_delta:
        out["delta"] = pd.to_numeric(out["delta"], errors="coerce").fillna(0.0)
        delta_pos = (out["delta"] > 0) & (out["delta"] >= out["delta"].shift(1).fillna(0))
        delta_neg = (out["delta"] < 0) & (out["delta"] <= out["delta"].shift(1).fillna(0))
    else:
        approx_delta = np.where(
            candle_range.notna(),
            ((out["close"] - out["open"]) / candle_range) * out["volume"],
            0.0,
        )
        out["delta"] = approx_delta
        delta_pos = (out["close"] > out["open"]) & (out["vol_ratio"] >= 1.1)
        delta_neg = (out["close"] < out["open"]) & (out["vol_ratio"] >= 1.1)

    # 5 पैरामीटर स्कोरिंग
    near_support = (out["close"] <= out["vwap"] * 1.0015) | (
        (out["low"] - out["roll_low"]).abs() / out["close"] <= 0.002
    )
    near_resistance = (out["close"] >= out["vwap"] * 0.9985) | (
        (out["roll_high"] - out["high"]).abs() / out["close"] <= 0.002
    )

    bull_flow = (out["vol_ratio"] >= vol_mult) & (
        (out["lower_wick_ratio"] >= wick_min)
        | ((out["close"] > out["open"]) & (body / candle_range >= 0.45) & (out["vol_ratio"] >= imb_mult))
    )
    bear_flow = (out["vol_ratio"] >= vol_mult) & (
        (out["upper_wick_ratio"] >= wick_min)
        | ((out["close"] < out["open"]) & (body / candle_range >= 0.45) & (out["vol_ratio"] >= imb_mult))
    )

    poc_up = out["close"] >= ((out["high"] + out["low"]) / 2.0)
    poc_down = out["close"] <= ((out["high"] + out["low"]) / 2.0)

    trap_buy = (out["low"] < out["low"].shift(1)) & (out["close"] > out["high"].shift(1))
    trap_sell = (out["high"] > out["high"].shift(1)) & (out["close"] < out["low"].shift(1))

    buy_score = (
        near_support.astype(int)
        + bull_flow.astype(int)
        + pd.Series(delta_pos, index=out.index).astype(int)
        + poc_up.astype(int)
        + trap_buy.fillna(False).astype(int)
    )
    sell_score = (
        near_resistance.astype(int)
        + bear_flow.astype(int)
        + pd.Series(delta_neg, index=out.index).astype(int)
        + poc_down.astype(int)
        + trap_sell.fillna(False).astype(int)
    )

    # Mid-air / low-volume NO TRADE फ़िल्टर
    mid_air = (
        (out["close"] > out["vwap"] * 0.9985)
        & (out["close"] < out["vwap"] * 1.0015)
        & (out["vol_ratio"] < vol_mult)
    )

    signals = []
    scores = []
    for b, s, mid in zip(buy_score, sell_score, mid_air):
        if mid:
            signals.append("NO TRADE")
            scores.append(max(b, s))
        elif b >= req_score and b > s:
            signals.append("BUY CALL")
            scores.append(b)
        elif s >= req_score and s > b:
            signals.append("SELL PUT")
            scores.append(s)
        else:
            signals.append("NO TRADE")
            scores.append(max(b, s))

    out["buy_score"] = buy_score
    out["sell_score"] = sell_score
    out["signal"] = signals
    out["score"] = scores
    return out


try:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        data_source_label = f"अपलोड की गई फ़ाइल: {uploaded_file.name}"
    else:
        raw_df = make_sample_data()
        data_source_label = "सैंपल डेटा चल रहा है (अपनी CSV साइडबार से अपलोड करें)"

    clean_df = normalize_columns(raw_df)
    res_df = compute_signals(
        clean_df,
        vol_mult=vol_spike_mult,
        wick_min=wick_ratio_min,
        imb_mult=imbalance_mult,
        ema_period=ema_len,
        req_score=min_score,
    )

    st.info(data_source_label)

    buy_cnt = int((res_df["signal"] == "BUY CALL").sum())
    sell_cnt = int((res_df["signal"] == "SELL PUT").sum())
    notrade_cnt = int((res_df["signal"] == "NO TRADE").sum())
    latest_sig = res_df["signal"].iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ताज़ा कैंडल सिग्नल", latest_sig)
    c2.metric("BUY CALL सिग्नल", buy_cnt)
    c3.metric("SELL PUT सिग्नल", sell_cnt)
    c4.metric("NO TRADE कैंडल्स", notrade_cnt)

    # --- Chart ---
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=res_df["datetime"],
            open=res_df["open"],
            high=res_df["high"],
            low=res_df["low"],
            close=res_df["close"],
            name="Price",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res_df["datetime"],
            y=res_df["vwap"],
            mode="lines",
            name="VWAP",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res_df["datetime"],
            y=res_df["ema"],
            mode="lines",
            name=f"EMA ({ema_len})",
        )
    )

    buys = res_df[res_df["signal"] == "BUY CALL"]
    sells = res_df[res_df["signal"] == "SELL PUT"]

    if not buys.empty:
        fig.add_trace(
            go.Scatter(
                x=buys["datetime"],
                y=buys["low"] * 0.999,
                mode="markers",
                marker=dict(symbol="triangle-up", size=12, color="green"),
                name="BUY CALL",
            )
        )
    if not sells.empty:
        fig.add_trace(
            go.Scatter(
                x=sells["datetime"],
                y=sells["high"] * 1.001,
                mode="markers",
                marker=dict(symbol="triangle-down", size=12, color="red"),
                name="SELL PUT",
            )
        )

    fig.update_layout(
        height=520,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Signal Table ---
    st.subheader("सिग्नल लॉग (BUY CALL / SELL PUT)")
    sig_table = res_df[res_df["signal"] != "NO TRADE"][
        ["datetime", "signal", "score", "close", "vwap", "vol_ratio", "delta"]
    ].tail(25)

    if sig_table.empty:
        st.warning(
            "मौजूदा सेटिंग्स पर कोई BUY/SELL सिग्नल नहीं मिला। साइडबार में Minimum Signal Score को 3 या Volume Spike को कम करके देखें।"
        )
    else:
        st.dataframe(sig_table.iloc[::-1], use_container_width=True)

except Exception as exc:
    st.error(f"डेटा प्रोसेस करने में समस्या आई: {exc}")

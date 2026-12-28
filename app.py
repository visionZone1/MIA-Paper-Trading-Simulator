import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="MIA | Market Intelligence Academy", page_icon="📊", layout="wide")

st.title("📊 MIA — Market Intelligence Academy")
st.caption("A historical-market learning dashboard for technical analysis, candlestick recognition and model evaluation.")
st.info(
    "Educational research only. This app uses historical public data and does not generate trade instructions, "
    "broker orders, entry/exit alerts or promises of profitability. Market data may be delayed, incomplete or adjusted."
)

MARKETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "Gold futures proxy": "GC=F",
    "S&P 500": "^GSPC",
    "Nasdaq 100": "^NDX",
    "Dow Jones": "^DJI",
    "DAX": "^GDAXI",
}

@st.cache_data(ttl=900, show_spinner=False)
def load_data(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    required = ["open", "high", "low", "close"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    df = df.dropna(subset=required).copy()
    df.index = pd.to_datetime(df.index)
    return df

def add_indicators(df):
    d = df.copy()
    d["ema_9"] = d["close"].ewm(span=9, adjust=False).mean()
    d["ema_21"] = d["close"].ewm(span=21, adjust=False).mean()
    d["ema_50"] = d["close"].ewm(span=50, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["rsi_14"] = 100 - (100 / (1 + rs))
    prev_close = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev_close).abs(),
        (d["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    d["atr_14"] = tr.rolling(14).mean()
    d["return_1"] = d["close"].pct_change()
    return d

def detect_patterns(df):
    d = df.copy()
    body = (d["close"] - d["open"]).abs()
    candle_range = (d["high"] - d["low"]).replace(0, np.nan)
    upper = d["high"] - d[["open", "close"]].max(axis=1)
    lower = d[["open", "close"]].min(axis=1) - d["low"]
    d["doji"] = (body / candle_range) <= 0.10
    d["hammer_like"] = (lower >= 2 * body) & (upper <= body) & (body > 0)
    d["shooting_star_like"] = (upper >= 2 * body) & (lower <= body) & (body > 0)
    prev_open = d["open"].shift(1)
    prev_close = d["close"].shift(1)
    bullish_engulf = (
        (prev_close < prev_open) &
        (d["close"] > d["open"]) &
        (d["open"] <= prev_close) &
        (d["close"] >= prev_open)
    )
    bearish_engulf = (
        (prev_close > prev_open) &
        (d["close"] < d["open"]) &
        (d["open"] >= prev_close) &
        (d["close"] <= prev_open)
    )
    d["pattern"] = np.select(
        [d["doji"], d["hammer_like"], d["shooting_star_like"], bullish_engulf, bearish_engulf],
        ["Doji-like", "Hammer-like", "Shooting-star-like", "Bullish engulfing", "Bearish engulfing"],
        default="No listed pattern"
    )
    return d

def build_features(df):
    d = df.copy()
    d["ema_gap"] = (d["ema_9"] - d["ema_21"]) / d["close"]
    d["ema_trend"] = (d["ema_21"] - d["ema_50"]) / d["close"]
    d["range_pct"] = (d["high"] - d["low"]) / d["close"]
    d["body_pct"] = (d["close"] - d["open"]) / d["close"]
    d["volatility_10"] = d["return_1"].rolling(10).std()
    d["rsi_14"] = d["rsi_14"]
    d["atr_pct"] = d["atr_14"] / d["close"]
    # The label is used only for a chronological classroom exercise:
    # whether the following bar closed above its own open.
    d["next_bar_up"] = (d["close"].shift(-1) > d["open"].shift(-1)).astype(int)
    return d

with st.sidebar:
    st.header("Dataset controls")
    market_name = st.selectbox("Market", list(MARKETS.keys()))
    period = st.selectbox("Historical period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
    interval = st.selectbox("Candle interval", ["1d", "1h", "30m", "15m", "5m"], index=0)
    st.caption("Provider interval/period limits apply. Intraday history is usually more restricted.")
    refresh = st.button("Refresh data")

if refresh:
    load_data.clear()

with st.spinner("Loading public historical market data…"):
    raw = load_data(MARKETS[market_name], period, interval)

if raw.empty or len(raw) < 60:
    st.error("Not enough data was returned for this selection. Try a longer period or a daily interval.")
    st.stop()

data = detect_patterns(add_indicators(raw)).dropna(subset=["ema_50"]).copy()
latest = data.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest close", f"{latest['close']:,.5f}")
c2.metric("RSI (14)", f"{latest['rsi_14']:.1f}" if pd.notna(latest["rsi_14"]) else "N/A")
c3.metric("ATR (14)", f"{latest['atr_14']:.5f}" if pd.notna(latest["atr_14"]) else "N/A")
c4.metric("Latest candle label", str(latest["pattern"]))

tab1, tab2, tab3 = st.tabs(["Market chart", "Pattern study", "ML classroom experiment"])

with tab1:
    st.subheader(f"{market_name} — historical price and indicators")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=data.index, open=data["open"], high=data["high"], low=data["low"], close=data["close"],
        name="Price"
    ))
    for col, label in [("ema_9", "EMA 9"), ("ema_21", "EMA 21"), ("ema_50", "EMA 50")]:
        fig.add_trace(go.Scatter(x=data.index, y=data[col], mode="lines", name=label))
    fig.update_layout(height=620, xaxis_rangeslider_visible=False, legend_orientation="h",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    rsi_fig = go.Figure()
    rsi_fig.add_trace(go.Scatter(x=data.index, y=data["rsi_14"], name="RSI 14"))
    rsi_fig.add_hline(y=70, line_dash="dash")
    rsi_fig.add_hline(y=30, line_dash="dash")
    rsi_fig.update_layout(height=240, yaxis_range=[0, 100], margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(rsi_fig, use_container_width=True)
    st.caption("Indicators describe historical price calculations; they do not establish future direction.")

with tab2:
    st.subheader("Candlestick pattern study")
    counts = data["pattern"].value_counts().rename_axis("Pattern").reset_index(name="Occurrences")
    st.dataframe(counts, use_container_width=True, hide_index=True)
    st.write("Most recent detected labels")
    recent = data[["open", "high", "low", "close", "pattern"]].tail(20).sort_index(ascending=False)
    st.dataframe(recent, use_container_width=True)
    st.caption("These are simplified geometric pattern labels, not validated standalone trading signals.")

with tab3:
    st.subheader("Machine-learning experiment: next-bar candle classification")
    st.write(
        "This exercise asks whether a model can classify the next candle as up/down using selected features. "
        "It is not a trading strategy and does not produce entry recommendations."
    )
    features = ["ema_gap", "ema_trend", "range_pct", "body_pct", "volatility_10", "rsi_14", "atr_pct"]
    ml = build_features(data).replace([np.inf, -np.inf], np.nan).dropna(subset=features + ["next_bar_up"])
    if len(ml) < 100:
        st.warning("There are too few usable observations for this experiment. Choose a longer historical period.")
    else:
        split = int(len(ml) * 0.70)
        train, test = ml.iloc[:split], ml.iloc[split:]
        model = Pipeline([
            ("scale", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=250, max_depth=5, min_samples_leaf=8,
                class_weight="balanced", random_state=42
            ))
        ])
        model.fit(train[features], train["next_bar_up"])
        pred = model.predict(test[features])
        accuracy = accuracy_score(test["next_bar_up"], pred)
        a, b, c = st.columns(3)
        a.metric("Chronological test accuracy", f"{accuracy:.1%}")
        b.metric("Training observations", f"{len(train):,}")
        c.metric("Test observations", f"{len(test):,}")
        st.write("Classification report")
        report = classification_report(test["next_bar_up"], pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
        st.write("Confusion matrix (actual rows × predicted columns)")
        cm = confusion_matrix(test["next_bar_up"], pred, labels=[0, 1])
        st.dataframe(pd.DataFrame(cm, index=["Actual down", "Actual up"],
                                  columns=["Predicted down", "Predicted up"]),
                     use_container_width=True)
        st.warning(
            "Accuracy is not win rate or profitability. This simple experiment does not include spread, "
            "slippage, fees, execution, position sizing or a trading-rule backtest. Results can change substantially "
            "with market regime and data provider."
        )

st.divider()
st.caption("MIA Learning Dashboard • Historical research only • Not connected to MT5 or any brokerage account.")

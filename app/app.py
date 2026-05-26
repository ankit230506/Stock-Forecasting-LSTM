import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import plotly.graph_objects as go
import sys
sys.path.append(".")
from model.preprocess import load_and_scale, create_sequences

st.set_page_config(
    page_title="Stock Price Forecaster",
    page_icon="📈",
    layout="wide"
)

STOCKS   = ["RELIANCE", "TCS", "APPLE", "GOOGLE"]
LOOKBACK = 60

@st.cache_resource
def load_model_and_scaler(stock):
    model  = tf.keras.models.load_model(f"saved_models/{stock}_model.keras")
    scaler = joblib.load(f"saved_models/{stock}_scaler.pkl")
    return model, scaler

st.title("📈 Stock Price Forecaster")
st.markdown("LSTM-based time-series forecasting for Indian & US stocks")

# ── Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    stock    = st.selectbox("Select Stock", STOCKS)
    forecast = st.slider("Forecast Days Ahead", 1, 30, 7)
    st.markdown("---")
    st.markdown("**Stocks covered:**")
    st.markdown("🇮🇳 RELIANCE, TCS\n\n🇺🇸 APPLE, GOOGLE")

# ── Load
model, scaler = load_model_and_scaler(stock)
df = pd.read_csv(f"data/{stock}.csv", index_col=0, parse_dates=True)
prices = df["Close"].values

# ── Historical chart
st.subheader(f"{stock} — Historical Price")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df.index, y=df["Close"],
    mode="lines", name="Close Price",
    line=dict(color="#1A56DB", width=1.5)
))
fig.update_layout(
    xaxis_title="Date", yaxis_title="Price",
    hovermode="x unified", height=350,
    margin=dict(l=0, r=0, t=20, b=0)
)
st.plotly_chart(fig, use_container_width=True)

# ── Predict button
if st.button("🔮 Forecast Next Days", use_container_width=True):
    with st.spinner("Running LSTM forecast..."):

        # Scale full price history
        scaled = scaler.transform(prices.reshape(-1, 1))

        # Use last 60 days as seed
        last_seq = scaled[-LOOKBACK:].reshape(1, LOOKBACK, 1)

        # Forecast n days ahead iteratively
        predictions_scaled = []
        current_seq = last_seq.copy()

        for _ in range(forecast):
            next_pred = model.predict(current_seq, verbose=0)[0][0]
            predictions_scaled.append(next_pred)
            # Slide window: drop oldest, add new prediction
            current_seq = np.roll(current_seq, -1, axis=1)
            current_seq[0, -1, 0] = next_pred

        # Inverse scale
        predictions = scaler.inverse_transform(
            np.array(predictions_scaled).reshape(-1, 1)
        ).flatten()

        # Future dates
        last_date    = df.index[-1]
        future_dates = pd.bdate_range(
            start=last_date + pd.Timedelta(days=1),
            periods=forecast
        )

    # ── Results
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Price",  f"{prices[-1]:.2f}")
    col2.metric(f"Day {forecast} Forecast", f"{predictions[-1]:.2f}",
                delta=f"{predictions[-1]-prices[-1]:+.2f}")
    col3.metric("Direction",
                "📈 UP" if predictions[-1] > prices[-1] else "📉 DOWN")

    # Forecast chart
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df.index[-90:], y=df["Close"].values[-90:],
        mode="lines", name="Historical (last 90d)",
        line=dict(color="#1A56DB", width=1.5)
    ))
    fig2.add_trace(go.Scatter(
        x=future_dates, y=predictions,
        mode="lines+markers", name="Forecast",
        line=dict(color="#F59E0B", width=2, dash="dash"),
        marker=dict(size=6)
    ))
    fig2.update_layout(
        title=f"{stock} — {forecast}-Day Forecast",
        xaxis_title="Date", yaxis_title="Price",
        hovermode="x unified", height=400
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Table
    st.subheader("📋 Day-by-Day Forecast")
    forecast_df = pd.DataFrame({
        "Date":            future_dates.strftime("%Y-%m-%d"),
        "Predicted Price": [f"{p:.2f}" for p in predictions],
        "Change":          [f"{p-prices[-1]:+.2f}" for p in predictions]
    })
    st.dataframe(forecast_df, use_container_width=True)

    st.caption("⚠️ This is a research/educational project. Not financial advice.")
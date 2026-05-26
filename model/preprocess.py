import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

def load_and_scale(stock_name):
    df = pd.read_csv(f"data/{stock_name}.csv",
                     index_col=0, parse_dates=True)
    prices = df[["Close"]].values  # shape: (n, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(prices)

    # Save scaler (needed to inverse transform predictions later)
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(scaler, f"saved_models/{stock_name}_scaler.pkl")

    return scaled, scaler, df.index

def create_sequences(data, lookback=60):
    """
    lookback = how many past days the LSTM looks at
    For each day i, X = days[i-60 to i], y = days[i]
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def prepare(stock_name, lookback=60, test_split=0.2):
    scaled, scaler, dates = load_and_scale(stock_name)

    X, y = create_sequences(scaled, lookback)

    # Reshape X for LSTM: (samples, timesteps, features)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Train/test split (no shuffle — time series order matters!)
    split = int(len(X) * (1 - test_split))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"{stock_name} — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, dates[lookback:]
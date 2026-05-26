import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import joblib
import os
import sys
sys.path.append(".")
from model.preprocess import prepare

STOCKS   = ["RELIANCE", "TCS", "APPLE", "GOOGLE"]
LOOKBACK = 60   # days of history LSTM sees
EPOCHS   = 50   # max training rounds
BATCH    = 32

def build_lstm(lookback):
    """
    Stack: 2 LSTM layers + Dropout to prevent overfitting + Dense output
    """
    model = Sequential([
        LSTM(64, return_sequences=True,
             input_shape=(lookback, 1)),   # first LSTM layer
        Dropout(0.2),                       # randomly drop 20% neurons
        LSTM(32, return_sequences=False),   # second LSTM layer
        Dropout(0.2),
        Dense(16, activation="relu"),       # fully connected layer
        Dense(1)                            # output: next day price (scaled)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.summary()
    return model

def train_stock(stock_name):
    print(f"\n{'='*40}")
    print(f"Training model for {stock_name}")
    print(f"{'='*40}")

    X_train, X_test, y_train, y_test, scaler, dates = prepare(stock_name, LOOKBACK)

    model = build_lstm(LOOKBACK)

    # Stop training early if no improvement
    early_stop = EarlyStopping(monitor="val_loss", patience=5,
                                restore_best_weights=True)
    checkpoint = ModelCheckpoint(
        f"saved_models/{stock_name}_model.keras",
        save_best_only=True, monitor="val_loss"
    )

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH,
        validation_split=0.1,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # Evaluate
    y_pred_scaled = model.predict(X_test)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

    mse  = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    print(f"\n{stock_name} Results:")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")

    # Plot
    plt.figure(figsize=(12, 4))
    plt.plot(y_true, label="Actual",    color="steelblue", linewidth=1.5)
    plt.plot(y_pred, label="Predicted", color="tomato",    linewidth=1.5, linestyle="--")
    plt.title(f"{stock_name} — Actual vs Predicted")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"saved_models/{stock_name}_plot.png")
    plt.show()
    print(f"Plot saved to saved_models/{stock_name}_plot.png")

    return rmse, mape

if __name__ == "__main__":
    results = {}
    for stock in STOCKS:
        rmse, mape = train_stock(stock)
        results[stock] = {"RMSE": round(rmse, 2), "MAPE": round(mape, 2)}

    print("\n\n=== FINAL RESULTS ===")
    for stock, metrics in results.items():
        print(f"{stock}: RMSE={metrics['RMSE']}  MAPE={metrics['MAPE']}%")
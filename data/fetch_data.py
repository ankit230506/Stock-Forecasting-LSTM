import yfinance as yf
import pandas as pd
import os

# Stocks: 2 Indian (via NSE), 2 US
STOCKS = {
    "RELIANCE": "RELIANCE.NS",   # Reliance Industries
    "TCS":      "TCS.NS",        # Tata Consultancy Services
    "APPLE":    "AAPL",          # Apple Inc
    "GOOGLE":   "GOOGL"          # Alphabet (Google)
}

def fetch_all(start="2018-01-01", end="2024-12-31"):
    os.makedirs("data", exist_ok=True)

    for name, ticker in STOCKS.items():
        print(f"Downloading {name} ({ticker})...")
        df = yf.download(ticker, start=start, end=end)
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty:
            print(f"  ⚠️ No data for {ticker}")
            continue

        # Keep only Close price + volume
        df = df[["Close", "Volume"]].copy()
        df.dropna(inplace=True)
        df.to_csv(f"data/{name}.csv")
        print(f"  ✅ {len(df)} rows saved to data/{name}.csv")

if __name__ == "__main__":
    fetch_all()
# Stock Price Forecasting with LSTMs

Multi-stock time-series forecasting using LSTM neural networks.
Covers both Indian (RELIANCE, TCS) and US (APPLE, GOOGLE) markets.

## How It Works
1. 7 years of historical OHLCV data fetched via yfinance
2. Prices normalized using MinMaxScaler
3. 60-day sliding window sequences fed into stacked LSTM
4. Model predicts next N days iteratively

## Results
| Stock    | RMSE  | MAPE  |
|----------|-------|-------|
| RELIANCE | ~X    | ~X%   |
| TCS      | ~X    | ~X%   |
| APPLE    | ~X    | ~X%   |
| GOOGLE   | ~X    | ~X%   |

## Tech Stack
Python · TensorFlow/Keras · yfinance · FAISS · Streamlit · Plotly

## Run Locally
pip install -r requirements.txt
python data/fetch_data.py
python model/train_model.py
streamlit run app/app.py
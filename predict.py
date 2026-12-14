import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import yfinance as yf
from tensorflow.keras.models import load_model

SEQUENCE_LENGTH = 90
model = load_model("models/lstm_stock_model.keras")


def get_latest_prices(symbol):
    """Download the last 1 year of daily closing prices."""
    df = yf.Ticker(symbol).history(period="1y")
    if df.empty:
        raise ValueError(f"No data found for symbol '{symbol}'")
    return df["Close"].dropna()


def predict_next_close(symbol="AAPL"):
    close = get_latest_prices(symbol)
    if len(close) < SEQUENCE_LENGTH:
        raise ValueError("Not enough data to make a prediction")

    window = close.values[-SEQUENCE_LENGTH:]
    last_price = window[-1]

    # Same percentage method as training
    x_input = (window / last_price - 1).reshape(1, SEQUENCE_LENGTH, 1)
    pred_change = float(model.predict(x_input, verbose=0)[0][0])

    return {
        "symbol": symbol,
        "last_date": str(close.index[-1].date()),
        "last_close": round(float(last_price), 2),
        "predicted_change_percent": round(pred_change * 100, 2),
        "predicted_close": round(float(last_price * (1 + pred_change)), 2),
    }


if __name__ == "__main__":
    print(predict_next_close("AAPL"))

from fastapi import FastAPI, HTTPException
from src.predict import predict_next_close, get_latest_prices
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(title="LSTM Stock Price Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "Stock Prediction API is running"}


@app.get("/predict/{symbol}")
def predict(symbol: str):
    try:
        return predict_next_close(symbol.upper())
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/history/{symbol}")
def history(symbol: str):
    try:
        close = get_latest_prices(symbol.upper())
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "symbol": symbol.upper(),
        "dates": [str(d.date()) for d in close.index],
        "prices": [round(float(p), 2) for p in close.values],
    }
    
@app.get("/metrics")
def metrics():
    return{
        "lstm":{"mae": 2.48, "rmse": 3.62, "mape": 1.16},
        "baseline":{"mae": 2.40, "rmse": 3.56, "mape": 1.13}
    }
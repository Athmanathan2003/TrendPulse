import yfinance as yf

stock =yf.download(
    "AAPL",
    start="2015-01-01",
    end="2026-01-01"
)

stock.to_csv("data/stock_data.csv")

print(stock.head())
print("Data downloaded successfully!")
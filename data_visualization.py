import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/stock_data.csv",
    header=[0,1],
    index_col=0,
    parse_dates=True
)

closing_price =df[("Close","AAPL")]

plt.figure(figsize=(12,6))
plt.plot(
    closing_price.index,
    closing_price.values,
    label="Apple Closing Price",
)

plt.title("Apple Stock Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Closing Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("data/stock_closing_price.png")
plt.show()

print("stock_closing_price.png saved successfully!")
import numpy as np
import pandas as pd

sequence_length = 90

df = pd.read_csv("data/stock_data.csv", header=[0, 1], index_col=0)
df = df.sort_index()
prices = df[("Close", "AAPL")].dropna().values

x, y, base = [], [], []

for i in range(sequence_length, len(prices)):
    window = prices[i - sequence_length:i]
    last_price = window[-1] # today's price
    x.append(window / last_price - 1) # past 90 days as % from today
    y.append(prices[i] / last_price - 1) # tomorrow as % from today
    base.append(last_price) # saved to convert back to $

x = np.array(x).reshape(-1, sequence_length, 1)
y = np.array(y).reshape(-1, 1)
base = np.array(base).reshape(-1, 1)

# Chronological 80/20 split
split = int(len(x) * 0.8)
x_train, y_train = x[:split], y[:split]
x_test, y_test = x[split:], y[split:]
base_test = base[split:]

# Check 1: train and test ranges should be similar
print(f"Train target range: {y_train.min():.3f} to {y_train.max():.3f}")
print(f"Test target range: {y_test.min():.3f} to {y_test.max():.3f}")

# Check 2: converting back must give the real prices
actual_test = base_test * (1 + y_test)
print("Rebuild error:", np.abs(actual_test.flatten() - prices[split + sequence_length:]).max())

np.save("data/x_train.npy", x_train)
np.save("data/y_train.npy", y_train)
np.save("data/x_test.npy", x_test)
np.save("data/y_test.npy", y_test)
np.save("data/base_test.npy", base_test)

print("train_input:", x_train.shape, " train_target:", y_train.shape)
print("test_input:", x_test.shape, " test_target:", y_test.shape)
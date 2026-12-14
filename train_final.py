import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

sequence_length = 90

df = pd.read_csv("data/stock_data.csv", header=[0, 1], index_col=0)
df = df.sort_index()
prices = df[("Close", "AAPL")].dropna().values.reshape(-1, 1)

# Fit scaler on ALL prices, so recent highs are inside the range
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(prices)

x, y = [], []
for i in range(sequence_length, len(scaled)):
    x.append(scaled[i - sequence_length:i])
    y.append(scaled[i])
x, y = np.array(x), np.array(y)

# Same architecture as lstm_model.py
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss="mean_squared_error")

# No validation split: we want the model to learn the latest prices too
model.fit(x, y, epochs=10, batch_size=32, shuffle=False)

model.save("models/lstm_final_model.keras")
joblib.dump(scaler, "data/scaler_final.pkl")
print("Final model trained on", x.shape[0], "sequences and saved!")
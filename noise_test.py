import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_percentage_error

np.random.seed(42)

model = load_model("models/lstm_stock_model.keras")
x_test = np.load("data/x_test.npy")
y_test = np.load("data/y_test.npy")
base_test = np.load("data/base_test.npy")

actual_prices = base_test * (1 + y_test)

# Noise levels: 0%, 0.2%, 0.5%, 1% random change added to each input day
for level in [0.0, 0.002, 0.005, 0.01]:
    x_noisy = x_test + np.random.normal(0, level, x_test.shape)
    pred = model.predict(x_noisy, verbose=0)
    pred_prices = base_test * (1 + pred)
    mape = mean_absolute_percentage_error(actual_prices, pred_prices) * 100
    print(f"Noise {level*100:.1f}% -> MAPE {mape:.2f}%")
    print("Prediction range:", pred.min(), "to", pred.max())
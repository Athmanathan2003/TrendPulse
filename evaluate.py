import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

model = load_model("models/lstm_stock_model.keras") # evaluation model, not the final one
scaler = joblib.load("data/scaler.pkl")

x_test = np.load("data/x_test.npy")
y_test = np.load("data/y_test.npy")

actual = scaler.inverse_transform(y_test)
predicted = scaler.inverse_transform(model.predict(x_test, verbose=0))
baseline = scaler.inverse_transform(x_test[:, -1, 0].reshape(-1, 1))

for name, pred in [("LSTM", predicted), ("Baseline", baseline)]:
    print(f"\n--- {name} ---")
    print(f"MAE: {mean_absolute_error(actual, pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(actual, pred)):.2f}")
    print(f"MAPE: {mean_absolute_percentage_error(actual, pred) * 100:.2f} %")
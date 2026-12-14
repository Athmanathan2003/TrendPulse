import numpy as np
import tensorflow as tf
import pickle
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error

tf.keras.utils.set_random_seed(42)

x_train = np.load("data/x_train.npy")
y_train = np.load("data/y_train.npy")

x_test = np.load("data/x_test.npy")
y_test = np.load("data/y_test.npy")

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(1)
])

optimizer =tf.keras.optimizers.Adam(
    learning_rate=0.001
)
model.compile(
    optimizer=optimizer,
    loss="mean_squared_error",
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    x_train, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    shuffle=False,
    callbacks=[early_stopping]
)

plt.figure(figsize=(12,6))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

model.save("models/lstm_stock_model.keras")
print("LSTM model trained successfully!")
print("Model saved successfully!")


base_test = np.load("data/base_test.npy")
y_pred = model.predict(x_test)

actual_prices = base_test * (1 + y_test)
predicted_prices = base_test * (1 + y_pred)
baseline_prices = base_test


mae=mean_absolute_error(actual_prices, predicted_prices)
rmse=np.sqrt(
    mean_squared_error(actual_prices, predicted_prices)
)

mape=mean_absolute_percentage_error(actual_prices, predicted_prices)*100

print("\n--- LSTMMODEL EVALUATION ---")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape,"%")


print("\n--- persistence baseline evaluation ---")
print("MAE", mean_absolute_error(actual_prices, baseline_prices))
print("RMSE", np.sqrt(mean_squared_error(actual_prices, baseline_prices)))
print("MAPE", mean_absolute_percentage_error(actual_prices, baseline_prices)*100,"%")

plt.figure(figsize=(12,6))
plt.plot(
    actual_prices,
    label="Actual Prices",
    color="blue"
)
plt.plot(
    predicted_prices,
    label="Predicted Prices",
    color="red"
)
plt.title("Actual vs Predicted Stock Prices")
plt.xlabel("trading Days")
plt.ylabel("Stock Price (USD)")
plt.legend()
plt.grid()

plt.savefig("models/actual_vs_predicted_prices.png")
plt.show()


print("Train loss:", model.evaluate(x_train, y_train, verbose=0))
print("Test loss:", model.evaluate(x_test, y_test, verbose=0))

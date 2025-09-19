# Project 84. LSTM for time series forecasting
# Description:
# An LSTM (Long Short-Term Memory) network is excellent for learning long-term dependencies in time series data. This project demonstrates how to use an LSTM model to forecast future values based on past sequences — perfect for use cases like stock prices, weather, or energy consumption.

# Python Implementation:

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- Constants ---
TIME_STEPS = 300
WINDOW_SIZE = 20
TRAIN_SPLIT = 0.8
EPOCHS = 20

def generate_data(time_steps):
    """Generate synthetic time series data."""
    np.random.seed(42)
    data = np.sin(np.linspace(0, 30, time_steps)) + np.random.normal(0, 0.2, time_steps)
    return data

def preprocess_data(data, window_size):
    """Scale data and create sequences."""
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.reshape(-1, 1))

    X, y = [], []
    for i in range(len(scaled_data) - window_size):
        X.append(scaled_data[i:i + window_size])
        y.append(scaled_data[i + window_size])
    
    return np.array(X), np.array(y), scaler

def split_data(X, y, split_ratio):
    """Split data into training and testing sets."""
    split_index = int(len(X) * split_ratio)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    return X_train, X_test, y_train, y_test

def build_model(window_size):
    """Build the LSTM model."""
    model = Sequential([
        LSTM(64, activation='tanh', input_shape=(window_size, 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def train_model(model, X_train, y_train, epochs):
    """Train the LSTM model."""
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    model.fit(X_train, y_train, epochs=epochs, verbose=0)

def plot_results(y_test, y_pred, scaler):
    """Plot the actual vs. predicted values."""
    y_pred_inv = scaler.inverse_transform(y_pred)
    y_test_inv = scaler.inverse_transform(y_test)

    plt.figure(figsize=(10, 5))
    plt.plot(y_test_inv, label='Actual')
    plt.plot(y_pred_inv, label='Predicted', linestyle='--')
    plt.title("LSTM Forecasting - Time Series")
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run the time series forecasting."""
    data = generate_data(TIME_STEPS)
    X, y, scaler = preprocess_data(data, WINDOW_SIZE)
    X_train, X_test, y_train, y_test = split_data(X, y, TRAIN_SPLIT)
    
    model = build_model(WINDOW_SIZE)
    train_model(model, X_train, y_train, EPOCHS)
    
    X_test_reshaped = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    y_pred = model.predict(X_test_reshaped)
    
    plot_results(y_test, y_pred, scaler)

if __name__ == "__main__":
    main()
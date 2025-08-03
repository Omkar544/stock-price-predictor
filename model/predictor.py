# model/predictor.py

import yfinance as yf
from xgboost import XGBRegressor
import numpy as np
import pandas as pd
import joblib
import os

MODEL_DIR = "model/saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_model.pkl")


def fetch_stock_data(ticker='AAPL'):
    """
    Fetch historical stock data and prepare features.
    """
    print(f"[⬇️] Fetching stock data for: {ticker}")
    df = yf.download(ticker, start='2018-01-01', end='2024-01-01')
    df = df[['Close']]
    df['Prediction'] = df[['Close']].shift(-30)
    df.dropna(inplace=True)
    print(f"[✅] Data fetched with {len(df)} rows.")
    return df


def train_model(df):
    """
    Train an XGBoost Regressor and save the model.
    """
    print("[🧠] Training XGBoost regression model...")
    X = np.array(df[['Close']])
    y = np.array(df['Prediction'])

    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X, y)

    predicted_price = model.predict(X)[-1]
    accuracy = model.score(X, y)

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"[💾] XGBoost model saved at: {MODEL_PATH}")

    return predicted_price, accuracy


def load_model():
    """
    Load XGBoost model from disk.
    """
    if os.path.exists(MODEL_PATH):
        print(f"[📦] Loaded model from: {MODEL_PATH}")
        return joblib.load(MODEL_PATH)
    else:
        print("[❌] No saved XGBoost model found.")
        return None


if __name__ == "__main__":
    df = fetch_stock_data("AAPL")
    predicted_price, accuracy = train_model(df)

    print(f"📈 Predicted Price (30 days ahead): ${predicted_price:.2f}")
    print(f"📊 Model Accuracy (R² Score): {accuracy:.4f}")

    model = load_model()
    if model:
        print("[✅] XGBoost Model is ready to make predictions.")

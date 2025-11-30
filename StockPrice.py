"""
Stock Price Predictor using Linear Regression

- Downloads historical stock data (using yfinance)
- Creates technical features
- Trains a Linear Regression model
- Evaluates on test set
- Plots Actual vs Predicted close prices

Run:
    python stock_price_predictor.py

Change TICKER, START_DATE, END_DATE as needed.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt


# -----------------------------
# 1. CONFIG
# -----------------------------
TICKER = "RELIANCE.NS"  # Example: NSE Reliance. For US: "AAPL", "MSFT", etc.
START_DATE = "2015-01-01"
END_DATE = None          # None = up to today


# -----------------------------
# 2. DATA LOADING
# -----------------------------
def load_stock_data(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    print(f"Downloading data for {ticker} from {start} to {end or 'today'}...")
    df = yf.download(ticker, start=start, end=end, progress=False)

    if df.empty:
        raise ValueError("No data downloaded. Check ticker or date range.")

    df.dropna(inplace=True)
    print(f"Downloaded {len(df)} rows.")
    return df


# -----------------------------
# 3. FEATURE ENGINEERING
# -----------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add some simple technical indicators / features.
    """
    df = df.copy()

    # Daily return
    df["Return_1d"] = df["Close"].pct_change()

    # Moving averages
    df["MA_5"] = df["Close"].rolling(window=5).mean()
    df["MA_10"] = df["Close"].rolling(window=10).mean()
    df["MA_20"] = df["Close"].rolling(window=20).mean()

    # Volatility (std of returns)
    df["Volatility_5"] = df["Return_1d"].rolling(window=5).std()

    # Target: next day close price
    df["Target"] = df["Close"].shift(-1)

    # Drop rows with NaN (from rolling & shift)
    df.dropna(inplace=True)

    return df


def build_feature_target_arrays(df: pd.DataFrame):
    """
    Create X (features) and y (target) arrays.
    """
    feature_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "MA_5",
        "MA_10",
        "MA_20",
        "Volatility_5",
        "Return_1d",
    ]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in DataFrame: {missing}")

    X = df[feature_cols].values
    y = df["Target"].values

    return X, y, feature_cols


# -----------------------------
# 4. MODEL TRAINING
# -----------------------------
def train_model(X: np.ndarray, y: np.ndarray):
    """
    Train test split, scale features, train Linear Regression.
    Returns trained model, scaler, and split data.
    """
    # Time-series style split (no shuffle)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    return model, scaler, X_train_scaled, X_test_scaled, y_train, y_test


# -----------------------------
# 5. EVALUATION
# -----------------------------
def evaluate_model(model, X_test_scaled, y_test):
    y_pred = model.predict(X_test_scaled)

    rmse = mean_squared_error(y_test, y_pred, squared=False)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n=== Evaluation on Test Set ===")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"R^2 : {r2:.4f}")

    return y_pred


# -----------------------------
# 6. PLOTTING
# -----------------------------
def plot_predictions(dates, y_test, y_pred, ticker: str):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, y_test, label="Actual Close")
    plt.plot(dates, y_pred, label="Predicted Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title(f"{ticker} - Actual vs Predicted Close Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# -----------------------------
# 7. MAIN PIPELINE
# -----------------------------
def main():
    # Step 1: Load data
    df_raw = load_stock_data(TICKER, START_DATE, END_DATE)

    # Step 2: Add features and target
    df = add_features(df_raw)

    # Step 3: Build feature arrays
    X, y, feature_cols = build_feature_target_arrays(df)

    # Step 4: Train the model
    (
        model,
        scaler,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    ) = train_model(X, y)

    # Step 5: Evaluate
    y_pred = evaluate_model(model, X_test_scaled, y_test)

    # Step 6: Plot (test period only)
    # Last len(y_test) dates correspond to test set (no shuffle)
    test_dates = df.index[-len(y_test):]
    plot_predictions(test_dates, y_test, y_pred, TICKER)

    # Step 7: Example - Predict next day close using last available row
    # (This will be a hypothetical next-day prediction)
    last_row_features = X[-1].reshape(1, -1)
    last_row_scaled = scaler.transform(last_row_features)
    next_day_pred = model.predict(last_row_scaled)[0]
    last_date = df.index[-1]

    print("\n=== Next-Day Prediction (Hypothetical) ===")
    print(f"Last available trading day in dataset: {last_date.date()}")
    print(f"Predicted next day close price: {next_day_pred:.2f}")


if __name__ == "__main__":
    main()

"""
Core time-series modelling utilities for SILVERBEES closing-price forecasting.
Pipeline is leakage-safe: only past data feeds the next-day close prediction.
"""

from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_PATH = Path("Cleaned_SILVERBEES_Data-1.csv")
TARGET = "target"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load CSV and sort chronologically."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Create lag, rolling, and return features using ONLY past information.
    Target is next-day close (shift -1).
    """
    df = df.copy()

    # Lag features
    df["close_lag1"] = df["close"].shift(1)
    df["close_lag2"] = df["close"].shift(2)
    df["close_lag3"] = df["close"].shift(3)
    df["open_lag1"] = df["open"].shift(1)
    df["volume_lag1"] = df["volume"].shift(1)
    df["volume_lag2"] = df["volume"].shift(2)
    df["no_of_trades_lag1"] = df["no_of_trades"].shift(1)

    # Rolling stats on past closes
    df["rolling_mean_5_close"] = df["close"].shift(1).rolling(5).mean()
    df["rolling_std_5_close"] = df["close"].shift(1).rolling(5).std()

    # Past return
    df["close_pct_change"] = df["close"].pct_change().shift(1)

    # Target: next-day close
    df[TARGET] = df["close"].shift(-1)

    # Drop rows with NaNs introduced
    df = df.dropna().reset_index(drop=True)

    feature_cols = [
        "close_lag1",
        "close_lag2",
        "close_lag3",
        "open_lag1",
        "volume_lag1",
        "volume_lag2",
        "no_of_trades_lag1",
        "rolling_mean_5_close",
        "rolling_std_5_close",
        "close_pct_change",
    ]

    X = df[feature_cols]
    y = df[TARGET]
    return X, y


def chrono_split(X: pd.DataFrame, y: pd.Series, train_ratio: float = 0.8):
    """Chronological split: first part train, last part test."""
    split_idx = int(len(X) * train_ratio)
    return (
        X.iloc[:split_idx],
        X.iloc[split_idx:],
        y.iloc[:split_idx],
        y.iloc[split_idx:],
    )


def train_models(X_train, X_test, y_train, y_test):
    """
    Train mandated models with proper scaling rules.
    Returns metrics dataframe, predictions dict, fitted models, and scalers used.
    """
    results = []
    predictions = {}
    models = {}

    # Linear Regression (scaled)
    scaler_lr = StandardScaler()
    Xtr_lr = scaler_lr.fit_transform(X_train)
    Xte_lr = scaler_lr.transform(X_test)
    lr = LinearRegression()
    lr.fit(Xtr_lr, y_train)
    preds_lr = lr.predict(Xte_lr)
    predictions["Linear Regression"] = preds_lr
    models["Linear Regression"] = (lr, scaler_lr)
    results.append(
        ("Linear Regression",
         r2_score(y_test, preds_lr),
         mean_absolute_error(y_test, preds_lr),
         mean_squared_error(y_test, preds_lr) ** 0.5)
    )

    # Ridge (scaled)
    scaler_rg = StandardScaler()
    Xtr_rg = scaler_rg.fit_transform(X_train)
    Xte_rg = scaler_rg.transform(X_test)
    ridge = Ridge(alpha=1.0)
    ridge.fit(Xtr_rg, y_train)
    preds_rg = ridge.predict(Xte_rg)
    predictions["Ridge"] = preds_rg
    models["Ridge"] = (ridge, scaler_rg)
    results.append(
        ("Ridge",
         r2_score(y_test, preds_rg),
         mean_absolute_error(y_test, preds_rg),
         mean_squared_error(y_test, preds_rg) ** 0.5)
    )

    # Decision Tree (no scaling)
    dt = DecisionTreeRegressor(random_state=0, min_samples_leaf=3)
    dt.fit(X_train, y_train)
    preds_dt = dt.predict(X_test)
    predictions["Decision Tree"] = preds_dt
    models["Decision Tree"] = (dt, None)
    results.append(
        ("Decision Tree",
         r2_score(y_test, preds_dt),
         mean_absolute_error(y_test, preds_dt),
         mean_squared_error(y_test, preds_dt) ** 0.5)
    )

    # Random Forest (no scaling)
    rf = RandomForestRegressor(
        n_estimators=300, random_state=0, min_samples_leaf=2, n_jobs=1
    )
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_test)
    predictions["Random Forest"] = preds_rf
    models["Random Forest"] = (rf, None)
    results.append(
        ("Random Forest",
         r2_score(y_test, preds_rf),
         mean_absolute_error(y_test, preds_rf),
         mean_squared_error(y_test, preds_rf) ** 0.5)
    )

    metrics_df = pd.DataFrame(results, columns=["model", "r2", "mae", "rmse"]).sort_values("rmse")
    return metrics_df, predictions, models


def feature_importance_rf(rf_model: RandomForestRegressor, feature_names):
    """Return RF feature importances as a Series."""
    return pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)


def prepare_prediction_input(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Build the feature frame aligned with training scheme (uses past info only).
    Returns the final row (most recent date) features to predict next day close.
    """
    X, _ = build_features(df_raw)
    return X.iloc[[-1]]


def single_day_predict(df_raw: pd.DataFrame, models: Dict, X_last: pd.DataFrame) -> Dict[str, float]:
    """Predict next-day close for the latest available date with each model."""
    preds = {}
    for name, (model, scaler) in models.items():
        X_input = scaler.transform(X_last) if scaler else X_last
        preds[name] = float(model.predict(X_input)[0])
    return preds


__all__ = [
    "load_data",
    "build_features",
    "chrono_split",
    "train_models",
    "feature_importance_rf",
    "prepare_prediction_input",
    "single_day_predict",
    "DATA_PATH",
]

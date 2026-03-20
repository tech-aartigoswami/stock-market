"""
Streamlit UI for leakage-safe SILVERBEES next-day close prediction.
Run with: streamlit run streamlit_app.py
"""

import pathlib
import streamlit as st
import pandas as pd

from app import (
    load_data,
    build_features,
    chrono_split,
    train_models,
    prepare_prediction_input,
    single_day_predict,
    feature_importance_rf,
    DATA_PATH,
)


@st.cache_data(show_spinner=False)
def cached_data():
    return load_data(DATA_PATH)


@st.cache_resource(show_spinner=False)
def cached_training():
    df = cached_data()
    X, y = build_features(df)
    X_train, X_test, y_train, y_test = chrono_split(X, y, train_ratio=0.8)
    metrics_df, predictions, models = train_models(X_train, X_test, y_train, y_test)
    return {
        "metrics": metrics_df,
        "predictions": predictions,
        "models": models,
        "X_test": X_test.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "feature_names": X.columns,
    }


def main():
    st.title("SILVERBEES Next-Day Close Predictor")
    st.write(
        "Past-only lag/rolling features, chronological split, and four baseline models: "
        "Linear Regression, Ridge, Decision Tree, Random Forest."
    )

    # README access
    if st.button("Show README", type="secondary"):
        try:
            readme_text = pathlib.Path("README.md").read_text(encoding="utf-8")
            st.markdown(readme_text)
        except FileNotFoundError:
            st.warning("README.md not found.")

    df = cached_data()
    bundle = cached_training()
    metrics_df = bundle["metrics"]
    preds_dict = bundle["predictions"]
    models = bundle["models"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    feature_names = bundle["feature_names"]

    with st.expander("Quick EDA / Data Preview", expanded=False):
        st.write("Shape:", df.shape)
        st.dataframe(df.head())
        st.write("Summary stats (numerical):")
        st.dataframe(df.describe().T)
        st.write("Correlation (numerical columns):")
        st.dataframe(df.corr(numeric_only=True))

    st.subheader("Model Accuracy (Chronological 80/20 Split)")
    st.dataframe(
        metrics_df.style.format({"r2": "{:.3f}", "mae": "{:.3f}", "rmse": "{:.3f}"})
    )

    st.subheader("Predict Next-Day Close (using latest available row)")
    latest_date = df["date"].max().date()
    st.caption(f"Latest date in dataset: {latest_date}")
    X_last = prepare_prediction_input(df)
    next_day_preds = single_day_predict(df, models, X_last)

    cols = st.columns(len(next_day_preds))
    for col, (name, val) in zip(cols, next_day_preds.items()):
        col.metric(name, f"{val:.2f}")

    st.subheader("Actual vs Predicted (Test Set)")
    for name, preds in preds_dict.items():
        chart_df = pd.DataFrame({"Actual": y_test.values, "Predicted": preds})
        st.line_chart(chart_df, height=260, x=None, y=["Actual", "Predicted"])
        st.caption(name)

    if "Random Forest" in models:
        st.subheader("Random Forest Feature Importance")
        rf_model, _ = models["Random Forest"]
        fi = feature_importance_rf(rf_model, feature_names)
        st.bar_chart(fi.sort_values(ascending=True))

    st.write("---")
    st.write(
        "Tip: run locally with `streamlit run streamlit_app.py`. Models retrain on startup using the latest CSV."
    )


if __name__ == "__main__":
    main()

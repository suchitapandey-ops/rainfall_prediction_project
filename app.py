import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="India Rainfall Prediction", page_icon="🌧️", layout="wide")

st.title("🌧️ India Rainfall Prediction System")
st.subheader("Machine Learning Based Rainfall Forecasting")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Home", "Historical Analysis", "Weather Analysis",
     "Rainfall Prediction", "Model Performance"]
)

# Upload datasets
st.sidebar.header("Upload Datasets")
rain_file = st.sidebar.file_uploader("Rainfall CSV", type=["csv"])
weather_file = st.sidebar.file_uploader("Weather CSV", type=["csv"])

if rain_file is None or weather_file is None:
    st.warning("Please upload both Rainfall and Weather CSV files.")
    st.stop()

# Load datasets
rainfall = pd.read_csv(rain_file)
weather = pd.read_csv(weather_file)

if "Unnamed: 0" in weather.columns:
    weather.drop(columns=["Unnamed: 0"], inplace=True)

rainfall["YEAR"] = pd.to_numeric(rainfall["YEAR"], errors="coerce")
weather["YEAR"] = pd.to_numeric(weather["YEAR"], errors="coerce")

months = {
    "June": "Actual Rainfall: JUN",
    "July": "Actual Rainfall: JUL",
    "August": "Actual Rainfall: AUG",
    "September": "Actual Rainfall: SEPT"
}

temp_months = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"
]

required = list(months.values()) + ["Actual Rainfall: JUN-SEPT"]

missing = [c for c in required if c not in rainfall.columns]
missing_temp = [c for c in temp_months if c not in weather.columns]

if missing or missing_temp:
    st.error(f"Missing rainfall columns: {missing}")
    st.error(f"Missing weather columns: {missing_temp}")
    st.stop()

for col in required:
    rainfall[col] = pd.to_numeric(rainfall[col], errors="coerce")

for col in temp_months:
    weather[col] = pd.to_numeric(weather[col], errors="coerce")

rainfall = rainfall.dropna(subset=["YEAR"] + required)
weather = weather.dropna(subset=["YEAR"] + temp_months)

rainfall["YEAR"] = rainfall["YEAR"].astype(int)
weather["YEAR"] = weather["YEAR"].astype(int)

rainfall = rainfall.sort_values("YEAR").reset_index(drop=True)
weather = weather.sort_values("YEAR").reset_index(drop=True)

# Merge datasets
data = pd.merge(
    weather,
    rainfall[["YEAR", "Actual Rainfall: JUN-SEPT"]],
    on="YEAR",
    how="inner"
)

data["Average_Temperature"] = data[temp_months].mean(axis=1)

# Train Random Forest models
@st.cache_resource
def train_models(df):

    models = {}
    scores = {}

    for month, column in months.items():

        short = month.upper()[:3]
        temp = df.copy()

        for lag in range(1, 4):
            temp[f"Lag{lag}"] = temp[column].shift(lag)

        features = ["Lag1", "Lag2", "Lag3"]
        temp = temp.dropna(subset=features + [column])

        X = temp[features]
        y = temp[column]

        split = int(len(temp) * 0.8)
        split = max(1, min(split, len(temp) - 1))

        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )

        model.fit(X_train, y_train)
        prediction = model.predict(X_test)

        scores[month] = {
            "MAE": mean_absolute_error(y_test, prediction),
            "RMSE": np.sqrt(mean_squared_error(y_test, prediction)),
            "R2": r2_score(y_test, prediction)
        }

        model.fit(X, y)
        models[month] = model

    return models, pd.DataFrame(scores).T


models, scores = train_models(rainfall)

# Home Page
if page == "Home":

    st.header("Welcome to India Rainfall Prediction")

    st.write("""
    This project predicts Indian monsoon rainfall using
    Machine Learning and the Random Forest Regression algorithm.

    Main Features:
    - Historical Rainfall Analysis
    - Weather and Temperature Analysis
    - Future Rainfall Prediction
    - Random Forest Model
    - Agricultural Recommendations
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Rainfall Records", len(rainfall))
    c2.metric("Weather Records", len(weather))
    c3.metric(
        "Average Temperature",
        f"{data['Average_Temperature'].mean():.2f} °C"
    )

# Historical Analysis
elif page == "Historical Analysis":

    st.header("Historical Rainfall Analysis")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        rainfall["YEAR"],
        rainfall["Actual Rainfall: JUN-SEPT"]
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Rainfall (mm)")
    ax.set_title("Historical Monsoon Rainfall")
    ax.grid()
    st.pyplot(fig)
    plt.close(fig)

    monthly_avg = {
        month: rainfall[col].mean()
        for month, col in months.items()
    }

    st.subheader("Average Monthly Rainfall")

    fig, ax = plt.subplots()
    ax.bar(monthly_avg.keys(), monthly_avg.values())
    ax.set_ylabel("Rainfall (mm)")
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(rainfall.tail(10), use_container_width=True)

# Weather Analysis
elif page == "Weather Analysis":

    st.header("Weather and Temperature Analysis")

    monthly_temp = weather[temp_months].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly_temp.index, monthly_temp.values, marker="o")
    ax.set_title("Average Monthly Temperature")
    ax.set_ylabel("Temperature (°C)")
    ax.grid()
    st.pyplot(fig)
    plt.close(fig)

    st.metric(
        "Average Temperature",
        f"{monthly_temp.mean():.2f} °C"
    )

    st.dataframe(weather.tail(10), use_container_width=True)

# Rainfall Prediction
elif page == "Rainfall Prediction":

    st.header("Future Rainfall Prediction")

    last_year = int(rainfall["YEAR"].max())

    future_year = st.number_input(
        "Enter Prediction Year",
        min_value=last_year + 1,
        max_value=2100,
        value=last_year + 1
    )

    if st.button("Predict Rainfall"):

        history = {
            month: rainfall[col].tolist()
            for month, col in months.items()
        }

        predictions = {}

        for year in range(last_year + 1, int(future_year) + 1):

            yearly = {}

            for month in months:

                latest = history[month][-3:]

                X_future = pd.DataFrame({
                    "Lag1": [latest[-1]],
                    "Lag2": [latest[-2]],
                    "Lag3": [latest[-3]]
                })

                value = max(
                    0,
                    models[month].predict(X_future)[0]
                )

                yearly[month] = value
                history[month].append(value)

            predictions = yearly

        total = sum(predictions.values())
        highest = max(predictions, key=predictions.get)

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Rainfall", f"{total:.2f} mm")
        c2.metric("Highest Rainfall Month", highest)
        c3.metric("Highest Rainfall", f"{predictions[highest]:.2f} mm")

        result = pd.DataFrame({
            "Month": list(predictions.keys()),
            "Predicted Rainfall (mm)": list(predictions.values())
        })

        st.subheader("Prediction Results")
        st.dataframe(result.round(2), use_container_width=True)

        fig, ax = plt.subplots()
        ax.bar(result["Month"], result["Predicted Rainfall (mm)"])
        ax.set_ylabel("Rainfall (mm)")
        st.pyplot(fig)
        plt.close(fig)

        st.download_button(
            "Download Prediction",
            result.to_csv(index=False),
            file_name="rainfall_prediction.csv",
            mime="text/csv"
        )

        st.subheader("🌾 Agricultural Recommendation")

        if total < 500:
            st.warning("Low rainfall: Irrigation may be required.")
            st.write("Suggested crops: Millets and Bajra.")

        elif total < 1000:
            st.info("Moderate rainfall: Plan irrigation carefully.")
            st.write("Suggested crops: Maize, Pulses and Cotton.")

        else:
            st.success("High rainfall: Maintain proper drainage.")
            st.write("Suggested crops: Rice and water-tolerant crops.")

# Model Performance
elif page == "Model Performance":

    st.header("Random Forest Model Performance")

    st.dataframe(scores.round(3), use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    scores[["MAE", "RMSE"]].plot(kind="bar", ax=ax)
    ax.set_ylabel("Error (mm)")
    ax.set_title("Model Performance Comparison")
    st.pyplot(fig)
    plt.close(fig)

    st.write("""
    MAE: Mean Absolute Error

    RMSE: Root Mean Squared Error

    R2: Coefficient of Determination
    """)

st.sidebar.markdown("---")
st.sidebar.caption("India Rainfall Prediction | Random Forest ML")
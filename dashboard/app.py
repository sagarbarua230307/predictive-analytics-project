import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
st.title("Predictive Analytics Dashboard")
df = pd.read_csv("data/sales_forecast.csv")
x = df[["Month"]]
y = df["Sales"]
model = LinearRegression()
model.fit(x, y)
predictions = model.predict(x)
df["PredictedSales"] = predictions
mae = mean_absolute_error(y, predictions)
mse = mean_squared_error(y, predictions)
rmse = mse ** 0.5
r2 = r2_score(y, predictions)
st.subheader("Model Performance")
col1, col2 = st.columns(2)
col1.metric("R² Score", round(r2, 4))
col2.metric("RMSE", round(rmse, 2))
st.subheader("Historical Sales Data")
st.dataframe(df)
st.subheader("Actual vs Predicted Sales")
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(
    df["Month"],
    df["Sales"],
    marker="o",
    label="Actual Sales"
)
ax.plot(
    df["Month"],
    df["PredictedSales"],
    marker="o",
    label="Predicted Sales"
)
ax.set_xlabel("Month")
ax.set_ylabel("Sales")
ax.legend()
st.pyplot(fig)
future_months = pd.DataFrame({
    "Month":[13,14,15,16]
})
future_predictions = model.predict(
    future_months
)
forecast = future_months.copy()
forecast["ForecastedSales"] = future_predictions
st.subheader("Future Sales Forecast")
st.dataframe(forecast)
st.subheader("Forecast Trend")
fig2, ax2 = plt.subplots(figsize=(8,5))
ax2.plot(
    forecast["Month"],
    forecast["ForecastedSales"],
    marker="o"
)
ax2.set_xlabel("Future Month")
ax2.set_ylabel("Forecasted Sales")
st.pyplot(fig2)
st.subheader("Business Insights")

st.write("""
1. Historical sales show a positive growth trend.

2. The regression model predicts continued growth.

3. Future sales are expected to increase steadily.

4. Forecasting supports budgeting and inventory planning.

5. Data-driven forecasting helps improve business decisions.
""")

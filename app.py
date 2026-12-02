
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "retail_sales_model.pkl"
)

FEATURES_PATH = os.path.join(
    BASE_DIR, "models", "model_features.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "Superstore_Data.csv"
)

# Page configuration
st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Retail Sales Forecasting Dashboard")

st.write(
    "Analyze historical retail sales and predict future sales "
    "using Machine Learning."
)

# Load trained model and features
model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

# Load dataset
df = pd.read_csv(DATA_PATH, encoding='latin1')

df['Order Date'] = pd.to_datetime(
    df['Order Date'], errors='coerce'
)

df = df.dropna(subset=['Order Date', 'Sales'])

# Monthly sales aggregation
sales_data = df.groupby(
    df['Order Date'].dt.to_period('M')
)['Sales'].sum().reset_index()

sales_data.columns = ['Date', 'Sales']

sales_data['Date'] = sales_data['Date'].dt.to_timestamp()

sales_data = sales_data.sort_values('Date').reset_index(drop=True)

# Generate future predictions
history = sales_data['Sales'].tolist()
last_date = sales_data['Date'].iloc[-1]

forecast = []

for i in range(6):

    next_date = last_date + pd.DateOffset(months=1)

    new_data = {
        'Year': next_date.year,
        'Month': next_date.month,
        'Quarter': next_date.quarter,
        'Previous_Month_Sales': history[-1],
        'Previous_2_Month_Sales': history[-2],
        'Previous_3_Month_Sales': history[-3],
        'Moving_Average_3': sum(history[-3:]) / 3
    }

    input_data = pd.DataFrame(
        [[new_data[col] for col in features]],
        columns=features
    )

    predicted_sales = model.predict(input_data)[0]

    forecast.append({
        'Date': next_date,
        'Predicted_Sales': predicted_sales
    })

    history.append(predicted_sales)
    last_date = next_date

forecast_df = pd.DataFrame(forecast)

# Historical sales
st.subheader("Historical Monthly Sales")

st.line_chart(
    sales_data.set_index('Date')['Sales']
)

# Future predictions
st.subheader("Future Sales Predictions")

st.dataframe(
    forecast_df,
    use_container_width=True
)

# Forecast chart
st.subheader("Sales Forecast Visualization")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    forecast_df['Date'],
    forecast_df['Predicted_Sales'],
    marker='o',
    label='Predicted Sales'
)

ax.set_xlabel("Month")
ax.set_ylabel("Sales")
ax.set_title("Next 6 Months Sales Forecast")
ax.legend()
ax.grid(True)

st.pyplot(fig)

# Summary
st.subheader("Forecast Summary")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Total Predicted Sales",
        f"${forecast_df['Predicted_Sales'].sum():,.2f}"
    )

with col2:
    st.metric(
        "Average Monthly Sales",
        f"${forecast_df['Predicted_Sales'].mean():,.2f}"
    )

st.success("Forecast generated using the trained Linear Regression model!")

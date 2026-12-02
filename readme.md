# Retail Sales Forecasting Using Machine Learning

## Project Overview
This project focuses on analyzing historical retail sales data and predicting future sales using Machine Learning.

The main objective is to understand sales patterns, identify trends, and forecast future sales to support better business decision-making.

## Dataset
- **Dataset Name:** Sample Superstore Dataset
- **File Name:** Superstore_Data.csv
- **Data Type:** Retail sales data
- **Key Features:** Order Date, Sales, Profit, Quantity, Discount, Category, Sub-Category, and Region.

## Technologies Used
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Workflow
1. Data Loading
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Sales Trend Visualization
5. Feature Engineering
6. Linear Regression Model Training
7. Future Sales Prediction
8. Model Saving
9. Interactive Dashboard Development

## Machine Learning Model
A Linear Regression model is used to analyze historical sales patterns and predict future sales using engineered features.

The trained model and its feature information are saved as `.pkl` files using Joblib.

## Project Features
- Historical sales analysis
- Monthly sales trend visualization
- Category-wise and region-wise sales analysis
- Future sales predictions
- Interactive Streamlit dashboard
- Forecast summary with total and average predicted sales

## Project Structure

```text
retail series forecasting/
│
├── dataset/
│   └── Superstore_Data.csv
│
├── models/
│   ├── retail_sales_model.pkl
│   └── model_features.pkl
│
├── reports/
│   └── Retail_Sales_Forecasting.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project

### 1. Clone the Repository
```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Install Required Libraries
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

## Project Objective
The objective of this project is to apply data analysis and machine learning techniques to forecast retail sales, understand business trends, and support data-driven decisions.

## Conclusion
This project demonstrates how Python, Data Analysis, and Machine Learning can be used to analyze historical retail data and forecast future sales. The interactive dashboard makes it easier to explore sales trends and view predicted sales.

---

**Project:** Retail Sales Forecasting Using Machine Learning  
**Environment:** Google Colab and Streamlit

# 🚢 Toronto Island Ferry Demand Forecasting & Predictive Decision Support System

## Project Overview

This project develops a short-term ferry ticket demand forecasting system for Toronto Island Ferry operations. The objective is to predict future ticket sales and support proactive operational decision-making using Machine Learning and Time-Series Forecasting techniques.

The system helps ferry operators anticipate passenger demand, improve scheduling, optimize staffing, and manage congestion before it occurs.

---

## Problem Statement

Traditional ferry operations rely on historical reports and reactive decision-making. However, operators need predictive visibility into upcoming demand to:

* Forecast passenger traffic
* Improve ferry scheduling
* Enhance crowd management
* Support staffing decisions
* Reduce operational delays

This project addresses these challenges by forecasting demand from 15 minutes up to 2 hours ahead.

---

## Dataset Information

Dataset: Toronto Island Ferry Tickets

Total Records: 261,538

Features:

| Column           | Description              |
| ---------------- | ------------------------ |
| _id              | Unique Record Identifier |
| Timestamp        | 15-Minute Time Interval  |
| Sales Count      | Tickets Sold             |
| Redemption Count | Tickets Redeemed         |

---

## Data Preprocessing

The following preprocessing steps were performed:

* Timestamp conversion to datetime
* Chronological sorting
* Missing value handling
* Time-based indexing
* Feature engineering

---

## Feature Engineering

### Lag Features

* lag_1
* lag_2
* lag_4
* lag_8

### Rolling Statistics

* rolling_mean_4
* rolling_std_4
* rolling_max_4

### Temporal Features

* Hour of Day
* Day of Week
* Month
* Weekend Indicator

---

## Models Implemented

### Machine Learning Models

* Linear Regression
* Random Forest Regressor
* Gradient Boosting Regressor

### Time-Series Model

* Prophet Forecasting

---

## Model Performance

| Model             | MAE   | RMSE  | MAPE  |
| ----------------- | ----- | ----- | ----- |
| Linear Regression | 11.86 | 43.93 | 80.00 |
| Random Forest     | 10.49 | 51.24 | 60.33 |
| Gradient Boosting | 13.73 | 54.10 | 95.28 |

### Best Performing Model

Random Forest achieved the lowest MAE and MAPE, providing the most reliable forecasting performance.

---

## Key Findings

* Strong hourly demand patterns exist.
* Weekend demand is higher than weekdays.
* Summer months experience peak demand.
* Ferry demand exhibits clear daily, weekly, and yearly seasonality.
* Predictive models can support proactive operational planning.

---

## Streamlit Dashboard Features

* Interactive analytics dashboard
* Forecast visualization
* Actual vs Predicted comparison
* Confidence interval visualization
* Model performance insights
* Demand trend analysis

---

## Technology Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Prophet
* Streamlit

---

## Project Structure

```text
Ferry_Demand_Forecasting/
│
├── Toronto Island Ferry Tickets.csv
├── Ferry_Demand_Forecasting.ipynb
├── streamlit_app.py
├── requirements.txt
├── README.md

```

## Installation

```bash
pip install -r requirements.txt
```

## Run Dashboard

```bash
streamlit run streamlit_app.py
```

---

## Conclusion

This project transitions ferry operations from reactive analytics to predictive intelligence. By combining machine learning and time-series forecasting, the system provides actionable demand forecasts that can improve transportation planning, operational efficiency, and public service delivery.

---

## Author

Pritam
Data Science / Machine Learning Project

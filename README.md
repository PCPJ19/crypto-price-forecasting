📈 Cryptocurrency Price Forecasting App

Time-Series Forecasting using SARIMAX + Streamlit Web Application

This project builds an end-to-end cryptocurrency price forecasting system using
SARIMAX time-series models, Yahoo Finance data ingestion, and an interactive
Streamlit web application.

Users can select a cryptocurrency (BTC, ETH, SOL, BNB), adjust model parameters,
visualize historical data, generate forecasts, and download the results.

🚀 Live Demo (Streamlit Cloud)

👉 https://crypto-price-forecasting-j8pkvu7zppazexhkqheepy.streamlit.app

Try it online — no installation required.

✨ Project Overview

This project demonstrates how to:

Collect historical cryptocurrency data using Yahoo Finance

Prepare and clean time-series datasets

Train SARIMAX models to capture trends and seasonality

Evaluate performance using MAE and RMSE

Forecast future prices using multi-step prediction

Build a modern interactive UI in Streamlit

Deploy a full machine-learning app to the cloud

🧠 Key Features
🔹 1. Interactive Streamlit UI

Dropdown selection of cryptocurrency

Adjustable ARIMA/SARIMAX parameters:

p (autoregressive order)

d (differencing)

q (moving average order)

Start date selection

Forecast horizon slider

Option to download results as CSV

🔹 2. Time-Series Forecasting Using SARIMAX

Robust statistical modeling using statsmodels

Train/test evaluation with:

MAE — Mean Absolute Error

RMSE — Root Mean Squared Error

Multi-step forecasts for future price movements

🔹 3. Beautiful Visualizations

Historical closing prices

Forecast plots with future dates

Clear separation between past and predicted data

🔹 4. Cloud Deployment

Hosted on Streamlit Community Cloud

Accessible publicly for portfolio and demonstrations

🧰 Tech Stack
Layer	Technology
Language	Python 3
Data	Pandas, NumPy, yfinance
Modeling	Statsmodels SARIMAX
Evaluation	scikit-learn
Visualization	Matplotlib / Streamlit charts
Frontend/UI	Streamlit
Deployment	Streamlit Cloud
📊 Screenshots
App Interface

(You can replace with your own image link once uploaded to GitHub)

📁 Project Structure
crypto-price-forecasting/
│
├── app/
│   └── app.py                   # Streamlit application
│
├── data/                        
│
├── cryptocurrency_price_forecasting.ipynb    # Notebook for development & modeling
│
├── requirements.txt             # Python dependencies
│
└── README.md                    # Project documentation

⚙️ Installation (Run Locally)

Clone the repository:

git clone https://github.com/PCPJ19/crypto-price-forecasting.git
cd crypto-price-forecasting


Install dependencies:

pip install -r requirements.txt


Run the app:

streamlit run app/app.py

🔮 Future Improvements

Add LSTM-based deep learning forecasting

Add Prophet or ARIMA model comparison

Add real-time data updates

Add volatility and risk metrics

Add portfolio simulation features

👤 Author

Pedro Palate Jr.
Data Science & Machine Learning
GitHub: https://github.com/PCPJ19

⭐ Acknowledgements

Yahoo Finance for historical data

Statsmodels for SARIMAX implementation

Streamlit for UI + free cloud hosting

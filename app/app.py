import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt


# ===================================
# DATA DOWNLOADING & PREPROCESSING
# ===================================

@st.cache_data(show_spinner=True)
def download_crypto_data(ticker: str, start: str = "2018-01-01") -> pd.DataFrame:
    """
    Download historical cryptocurrency price data from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Cryptocurrency ticker symbol (e.g., 'BTC-USD').
    start : str
        Start date in 'YYYY-MM-DD'.

    Returns
    -------
    pd.DataFrame
        Dataframe with OHLCV data.
    """
    df = yf.download(ticker, start=start)
    df.reset_index(inplace=True)
    return df


def get_close_price_series(df: pd.DataFrame) -> pd.Series:
    """
    Extract and clean the 'Close' price series from a Yahoo Finance dataframe.
    Handles both normal columns and MultiIndex columns returned by yfinance.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe returned by yfinance.

    Returns
    -------
    pd.Series
        Clean numeric closing price series with a DatetimeIndex.
    """
    if df is None or df.empty:
        raise ValueError("Downloaded dataframe is empty – no price data available.")

    data = df.copy()

    # Ensure datetime index
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"])
        data.sort_values("Date", inplace=True)
        data.set_index("Date", inplace=True)
    else:
        # If yahoo returns multiindex or unusual format
        data.index = pd.to_datetime(data.index)

    # Handle MultiIndex dataframe (common in yfinance)
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" not in data.columns.get_level_values(0):
            raise ValueError("Dataframe does not contain 'Close' prices (MultiIndex case).")
        close_part = data["Close"]
        # If DataFrame has multiple columns under Close, take the first
        if isinstance(close_part, pd.DataFrame):
            close_series = close_part.iloc[:, 0]
        else:
            close_series = close_part
    else:
        # Simple case: one-level columns
        if "Close" not in data.columns:
            raise ValueError("Dataframe does not contain a 'Close' column.")
        close_series = data["Close"]

    # Enforce numeric dtype
    close_series = pd.to_numeric(close_series, errors="coerce").dropna()

    if close_series.empty:
        raise ValueError("Closing price series is empty after cleaning — invalid date range?")

    return close_series


# ===================================
# MODELING & FORECASTING
# ===================================

def fit_sarimax(series: pd.Series, order=(1, 1, 1)):
    """
    Fit a SARIMAX model to a univariate numeric time series.

    Parameters
    ----------
    series : pd.Series
        Time series with datetime index.
    order : tuple
        ARIMA order (p, d, q).

    Returns
    -------
    model_fit :
        Fitted SARIMAX model.
    """
    series = pd.to_numeric(series, errors="coerce").dropna()

    model = SARIMAX(
        series,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    model_fit = model.fit(disp=False)
    return model_fit


def evaluate_model(series: pd.Series, model_fit, test_size: float = 0.2) -> dict:
    """
    Evaluate the model using a train/test split on the time series.

    Parameters
    ----------
    series : pd.Series
        Full time series.
    model_fit :
        Fitted SARIMAX model.
    test_size : float
        Fraction of the series to reserve for testing.

    Returns
    -------
    dict
        Evaluation metrics (MAE, RMSE).
    """
    series = pd.to_numeric(series, errors="coerce").dropna()

    n = len(series)
    split_idx = int(n * (1 - test_size))

    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    # Forecast over test period
    start = split_idx
    end = n - 1

    prediction = model_fit.get_prediction(start=start, end=end)
    pred_mean = pd.Series(prediction.predicted_mean.values, index=test.index)

    mae = mean_absolute_error(test, pred_mean)
    mse = mean_squared_error(test, pred_mean)
    rmse = np.sqrt(mse)

    return {"MAE": mae, "RMSE": rmse}


def forecast_future(series: pd.Series, model_fit, steps: int = 30) -> pd.Series:
    """
    Forecast future values for a given number of steps.

    Parameters
    ----------
    series : pd.Series
        Historical time series.
    model_fit :
        Fitted SARIMAX model.
    steps : int
        Number of days to forecast.

    Returns
    -------
    pd.Series
        Future forecasted prices with datetime index.
    """
    forecast_res = model_fit.get_forecast(steps=steps)
    forecast_vals = forecast_res.predicted_mean.values

    last_date = series.index[-1]
    future_index = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                 periods=steps,
                                 freq="D")

    return pd.Series(forecast_vals, index=future_index)


# ===================================
# PLOTTING HELPERS
# ===================================

def plot_history(series: pd.Series, title: str):
    """Plot full historical price series."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, label="Historical price")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_history_with_forecast(series: pd.Series,
                               forecast_series: pd.Series,
                               history_window: int = 365,
                               title: str = ""):
    """Plot last N days of history + forecast."""
    historical = series.iloc[-history_window:]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(historical.index, historical.values, label="Historical")
    ax.plot(forecast_series.index, forecast_series.values, label="Forecast", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    fig.tight_layout()
    return fig


# ===================================
# STREAMLIT APP UI
# ===================================

def main():
    st.set_page_config(
        page_title="Cryptocurrency Price Forecasting",
        page_icon="📈",
        layout="wide"
    )

    st.title("📈 Cryptocurrency Price Forecasting")
    st.markdown(
        """
        This mini app downloads historical cryptocurrency prices, fits a SARIMAX model,
        and generates future price forecasts.  
        Use the left sidebar to configure the model and run the forecast.
        """
    )

    # Sidebar controls
    st.sidebar.header("Configuration")

    ticker = st.sidebar.selectbox(
        "Select cryptocurrency:",
        ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD"]
    )

    start_date = st.sidebar.date_input("Start date:", pd.to_datetime("2018-01-01"))

    forecast_days = st.sidebar.slider("Forecast horizon (days):", 7, 60, 30)

    p = st.sidebar.number_input("AR order (p)", min_value=0, max_value=5, value=1)
    d = st.sidebar.number_input("Differencing (d)", min_value=0, max_value=2, value=1)
    q = st.sidebar.number_input("MA order (q)", min_value=0, max_value=5, value=1)

    run_btn = st.sidebar.button("Run forecast")

    if run_btn:
        with st.spinner("Downloading data and fitting model..."):
            df = download_crypto_data(ticker, start=start_date.strftime("%Y-%m-%d"))
            close_series = get_close_price_series(df)

            st.subheader(f"Historical Data for {ticker}")
            st.write(f"Data points: **{len(close_series)}**")

            # Plot full history
            st.pyplot(plot_history(close_series, f"{ticker} Closing Price"))

            # Fit SARIMAX
            order = (int(p), int(d), int(q))
            model_fit = fit_sarimax(close_series, order=order)

            # Evaluate
            metrics = evaluate_model(close_series, model_fit)
            st.subheader("Model Performance (Train/Test Split)")
            col1, col2 = st.columns(2)
            col1.metric("MAE", f"{metrics['MAE']:.2f}")
            col2.metric("RMSE", f"{metrics['RMSE']:.2f}")

            # Forecast future
            future_series = forecast_future(close_series, model_fit, steps=forecast_days)

            st.subheader(f"{forecast_days}-Day Forecast")
            st.pyplot(
                plot_history_with_forecast(
                    close_series, future_series, 365,
                    f"{ticker} – Forecast for next {forecast_days} days"
                )
            )

            # Show forecast table
            st.dataframe(future_series.to_frame(name="Forecasted Close (USD)"))

            st.download_button(
                "Download forecast as CSV",
                future_series.to_csv().encode("utf-8"),
                file_name=f"{ticker}_forecast_{forecast_days}d.csv",
                mime="text/csv"
            )
    else:
        st.info("Adjust the settings on the sidebar and click **Run forecast**.")


if __name__ == "__main__":
    main()

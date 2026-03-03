import streamlit as st
from datetime import date, datetime
import yfinance as yf
from prophet import Prophet
from prophet.plot import plot_plotly
from plotly import graph_objs as go
import pandas as pd
import time

START = '2014-01-01'
END = date.today().strftime('%Y-%m-%d')

# Setting up the Page Configuration
st.set_page_config(
    page_title='Stock Price Prediction Application',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='auto'
)

# Setting up the Page title and summary as animated text
st.header('Stock Prediction Web Application')
st.write('Stock prediction app leverages advanced algorithms to forecast market trends, empowering users with real-time insights for informed investment decisions.')

# Add space before the columns
st.markdown("<br>", unsafe_allow_html=True)

# Create two columns
col1, col2 = st.columns(2)

# Inside the first column
with col1:
    start_date = st.date_input("Select the Start Date:", value=date(2015, 1, 1))

# Inside the second column
with col2:
    end_date = st.date_input("Select the End Date:", value=date.today())

# Add space before the columns
st.markdown("<br>", unsafe_allow_html=True)

# Define top tickers (removed duplicates)
ticker_list = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'V', 'PYPL', 
               'GS', 'INTC', 'CSCO', 'DIS', 'IBM', 'PFE', 'JNJ', 'MRK', 'VZ', 'T', 
               'NFLX', 'C', 'WMT', 'BA', 'PG', 'KO', 'PEP', 'MMM', 'HD', 'AXP', 
               'JPM', 'UNH', 'CVX', 'XOM']

# Allow the user to select a ticker from the drop-down list
selected_stock = st.selectbox('Select a Ticker', ticker_list)

# Sidebar with user input for prediction period
n_years = st.slider('Years of prediction:', 1, 10)
period = n_years * 365

# Display the selected period
st.write('Prediction period in days:', period)

# Function to load data using yfinance with retry logic
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_data(ticker, start, end):
    try:
        # Convert dates to string format
        start_str = start.strftime('%Y-%m-%d')
        end_str = end.strftime('%Y-%m-%d')
        
        # Add a small delay to avoid rate limiting
        time.sleep(1)
        
        # Download historical stock data
        data = yf.download(ticker, start=start_str, end=end_str, progress=False)
        
        if data.empty:
            st.error(f"No data found for {ticker} between {start_str} and {end_str}")
            return pd.DataFrame()
        
        # Reset index to have the date as a column
        data.reset_index(inplace=True)
        
        # Flatten column names if multi-level (from yfinance)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        # Ensure Date column is datetime
        data['Date'] = pd.to_datetime(data['Date'])
        
        # Ensure Close column is numeric
        data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
        
        return data
    except Exception as e:
        st.error(f"Error downloading data: {str(e)}")
        return pd.DataFrame()

# Load data with error handling
with st.spinner('Loading stock data...'):
    data = load_data(selected_stock, start_date, end_date)

# Check if data is empty
if data.empty:
    st.warning("No data available. Please try different dates or ticker.")
    st.stop()

# Flatten column names if multi-level (from yfinance) - keep only the first level
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

st.subheader('Raw data for {}'.format(selected_stock))
st.write(data)

# Plot raw data
def plot_raw_data():
    if data.empty:
        return
    
    fig = go.Figure()

    # Add trace for 'Open' with a specified color
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Open'], name="Open Price", line=dict(color='blue')))

    # Add trace for 'Close' with a different color
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="Close Price", line=dict(color='orange')))

    # Update layout for better visualization
    fig.update_layout(
        title_text='Time Series Data for {}'.format(selected_stock),
        xaxis_rangeslider_visible=True,
        xaxis_title="Date",
        yaxis_title="Price (USD)"
    )

    # Display the Plotly chart in Streamlit
    st.plotly_chart(fig)

# Call the function to plot raw data
plot_raw_data()

# Prepare data for Prophet
df_train = data[['Date', 'Close']].copy()
df_train = df_train.rename(columns={"Date": "ds", "Close": "y"})

# Convert y column to numeric and drop invalid values
df_train['y'] = pd.to_numeric(df_train['y'], errors='coerce')

# Remove any NaN values
df_train = df_train.dropna()

# Ensure data types are correct
df_train['ds'] = pd.to_datetime(df_train['ds'])
df_train['y'] = df_train['y'].astype(float)

# Check if we have enough data for Prophet
if len(df_train) < 2:
    st.error(f"Insufficient data for prediction. Only {len(df_train)} data points available. Need at least 2.")
    st.stop()

# Predict forecast with Prophet
try:
    with st.spinner('Training Prophet model and generating forecast...'):
        # Initialize and fit the Prophet model
        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='multiplicative'
        )
        
        # Fit the model on the training data
        m.fit(df_train)

        # Create a dataframe for the future period for prediction
        future = m.make_future_dataframe(periods=period)

        # Generate the forecast based on the fitted model
        forecast = m.predict(future)

    # Display the forecast data
    st.subheader('Forecast data')
    st.write(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

    # Display and plot the forecast for the specified period
    st.subheader(f'Forecast plot for {n_years} years')
    fig1 = plot_plotly(m, forecast)
    fig1.update_layout(
        title=f'Stock Price Forecast for {selected_stock}',
        xaxis_title="Date",
        yaxis_title="Price (USD)"
    )
    st.plotly_chart(fig1)

    # Display the forecast components
    st.subheader("Forecast components")
    fig2 = m.plot_components(forecast)
    st.pyplot(fig2)

except Exception as e:
    st.error(f"Error in Prophet model: {str(e)}")
    st.exception(e)

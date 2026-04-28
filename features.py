import pandas as pd
import numpy as np

def extract_features(df):
    data = df.copy()

    # Basic Returns
    data['returns'] = data['Close'].pct_change()
    data['log_returns'] = np.log(data['Close'].clip(lower=1e-9) / data['Close'].shift(1).clip(lower=1e-9))

    # Moving Averages
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    
    # Distance to SMAs
    data['Distance_SMA_20'] = (data['Close'] - data['SMA_20']) / data['SMA_20'].replace(0, np.nan)
    data['Distance_SMA_50'] = (data['Close'] - data['SMA_50']) / data['SMA_50'].replace(0, np.nan)

    # RSI (Relative Strength Index)
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    data['RSI'] = 100 - (100 / (1 + rs))
    data['RSI'] = data['RSI'].fillna(100) 

    # Bollinger Bands
    data['Std_20'] = data['Close'].rolling(window=20).std()
    data['BB_Upper'] = data['SMA_20'] + (data['Std_20'] * 2)
    data['BB_Lower'] = data['SMA_20'] - (data['Std_20'] * 2)
    data['BB_Percent_B'] = (data['Close'] - data['BB_Lower']) / (data['BB_Upper'] - data['BB_Lower']).replace(0, np.nan)

    # MACD (Moving Average Convergence Divergence)
    data['EMA_12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA_26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA_12'] - data['EMA_26']
    data['MACD_Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()

    # Volume Features
    data['Volume_Change'] = data['Volume'].replace(0, np.nan).pct_change()


    return data.dropna()
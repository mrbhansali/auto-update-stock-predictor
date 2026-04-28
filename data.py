import yfinance as yf
import pandas as pd
import numpy as np

def get_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date,progress=False)
    data.columns = data.columns.droplevel(1)  
    return data


def extract_features(df):
    data = df.copy()
    
    data['returns'] = data['Close'].pct_change()
    data['log_returns'] = np.log(data['Close'].clip(lower=1e-9) / data['Close'].shift(1).clip(lower=1e-9))
    
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['Distance_SMA_20'] = (data['Close'] - data['SMA_20']) / data['SMA_20'].replace(0, np.nan)
    
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)  # when loss=0, RSI=100, not inf
    data['RSI'] = 100 - (100 / (1 + rs))
    data['RSI'] = data['RSI'].fillna(100)  # loss=0 means all gains → RSI=100
    
    data['Std_20'] = data['Close'].rolling(window=20).std()
    data['BB_Width'] = (data['Std_20'] * 4) / data['SMA_20'].replace(0, np.nan)
    
    data['Volume_Change'] = data['Volume'].replace(0, np.nan).pct_change()
    
    return data.dropna()

def generate_target(df):
    target_df = df.copy()
    
    target_df['next_day_close'] = target_df['Close'].shift(-1)
    
    target_df['target'] = (target_df['next_day_close'] > target_df['Close']).astype(int)
    
    return target_df.dropna()


def train_test_split(X,y, train=0.7, val=0.15):
    n = len(X)
    t = int(n * train)
    v = int(n * (train + val))
    return X[:t], X[t:v], X[v:], y[:t], y[t:v], y[v:]

def make_data(ticker, start_date, end_date):
    raw_data = get_data(ticker, start_date, end_date)
    features = extract_features(raw_data)
    data_with_target = generate_target(features)
    return data_with_target

# df = make_data('RELIANCE.NS', '2010-01-01', '2023-01-01')
# print(df.head())

# df.to_csv('reliance_data.csv', index=False)

# df = pd.read_csv('reliance_data.csv')
# X_train,X_test,X_val,y_train,y_test,y_val = train_test_split(df)
# print(X_train.shape, y_train.shape)

df = get_data('RELIANCE.NS', '2010-01-01', '2023-01-01')

df.to_csv('raw_data.csv')
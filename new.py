import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import GRU, Dense, Dropout, BatchNormalization, LayerNormalization, Conv1D
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.regularizers import l1
from metrics import evaluate

df = pd.read_csv('processed_data.csv')

def create_sequences(X_raw, y_raw, time_steps=60): 
    X, y = [], []
    for i in range(len(X_raw) - time_steps):
        X.append(X_raw[i : i + time_steps])
        y.append(y_raw[i + time_steps])        
    return np.array(X), np.array(y)


def train_val_test_split(df, train=0.7, val=0.15):
    n = len(df)
    t = int(n * train)
    v = int(n * (train + val))
    return df.iloc[:t], df.iloc[t:v], df.iloc[v:]


def create_model(X_train, y_train, X_val, y_val):
    model = Sequential()
    model.add(Conv1D(64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(GRU(128, return_sequences=True))
    model.add(LayerNormalization())
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    model.add(GRU(64, return_sequences=False))
    model.add(LayerNormalization())
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.0001), metrics=['accuracy'])
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, min_delta=0.001)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.000001)
    
    class_weight = {0: (y_train==0).sum()/len(y_train), 1:(y_train==1).sum()/len(y_train)} 
    
    model.fit(X_train, y_train, epochs=50, batch_size=64,
              validation_data=(X_val, y_val), verbose=1, 
              callbacks=[early_stopping, reduce_lr], class_weight=class_weight)
    return model


def pipeline(df):
    target_col = df.columns[-1]   
    feature_cols = df.columns[:-1].tolist()

    train_df, val_df, test_df = train_val_test_split(df)

    X_train_raw = train_df[feature_cols].values
    X_val_raw   = val_df[feature_cols].values
    X_test_raw  = test_df[feature_cols].values

    y_train_raw = train_df[target_col].values 
    y_val_raw   = val_df[target_col].values
    y_test_raw  = test_df[target_col].values

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled   = scaler.transform(X_val_raw)
    X_test_scaled  = scaler.transform(X_test_raw)

    time_steps = 60
    X_train, y_train = create_sequences(X_train_scaled, y_train_raw, time_steps)
    X_val,   y_val   = create_sequences(X_val_scaled,   y_val_raw,   time_steps)
    X_test,  y_test  = create_sequences(X_test_scaled,  y_test_raw,  time_steps)
    
    model = create_model(X_train, y_train, X_val, y_val)
    model.summary()
    
    y_prob = model.predict(X_test)
    y_pred = (y_prob > 0.5).astype("int32")

    metrics = evaluate(y_test, y_pred.flatten(), y_prob.flatten())
    print(metrics)
    return model, metrics


pipeline(df)
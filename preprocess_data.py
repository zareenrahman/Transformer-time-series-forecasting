
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess_data(filepath="LD2011_2014.txt", num_clients=10,
                              input_window=24, forecast_horizon=6):
    # Load dataset
    df = pd.read_csv(filepath, sep=';', index_col=0, parse_dates=True, decimal=',')
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Resample to hourly data
    df_hourly = df.resample('1h').mean()

    # Select subset of clients/meters
    df_selected = df_hourly.iloc[:, :num_clients]
    df_selected = df_selected.dropna()

    # Normalize
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df_selected)
    data_scaled = pd.DataFrame(data_scaled, columns=df_selected.columns, index=df_selected.index)

    # Create sequences
    def create_sequences(data, input_window, forecast_horizon):
        X, y = [], []
        for i in range(len(data) - input_window - forecast_horizon):
            X.append(data.iloc[i:i+input_window].values)
            y.append(data.iloc[i+input_window:i+input_window+forecast_horizon].values)
        return np.array(X), np.array(y)

    X, y = create_sequences(data_scaled, input_window, forecast_horizon)

    return X, y, scaler

if __name__ == "__main__":
    X, y, scaler = load_and_preprocess_data()
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

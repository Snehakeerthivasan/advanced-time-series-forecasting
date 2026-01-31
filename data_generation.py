import pandas as pd
import numpy as np

def generate_data(start="2017-01-01", periods=1500, seed=42):
    np.random.seed(seed)

    ds = pd.date_range(start=start, periods=periods, freq="D")

    trend = np.linspace(20, 80, periods)

    weekly = 6 * np.sin(2 * np.pi * np.arange(periods) / 7)
    yearly = 12 * np.sin(2 * np.pi * np.arange(periods) / 365)

    promo = np.random.binomial(1, 0.1, periods)
    temperature = 25 + 8 * np.sin(2 * np.pi * np.arange(periods) / 365) + np.random.normal(0, 1, periods)

    noise = np.random.normal(0, 2, periods)

    y = trend + weekly + yearly + (promo * 8) - (temperature * 0.3) + noise

    y[900:] = y[900:] + 20

    df = pd.DataFrame({
        "ds": ds,
        "y": y,
        "promo": promo,
        "temperature": temperature
    })

    return df

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("multivariate_data.csv", index=False)

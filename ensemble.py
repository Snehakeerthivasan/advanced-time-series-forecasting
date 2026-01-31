
import numpy as np

def compute_weights(mape_prophet, mape_arima):
    inv_p = 1 / mape_prophet
    inv_a = 1 / mape_arima
    total = inv_p + inv_a
    return inv_p / total, inv_a / total

def ensemble_forecast(prophet_pred, arima_pred, w1, w2):
    return w1 * prophet_pred + w2 * arima_pred


import matplotlib.pyplot as plt

def plot_results(test, prophet_pred, arima_pred, ensemble_pred):
    plt.figure(figsize=(12,6))
    plt.plot(test["ds"], test["y"], label="Actual")
    plt.plot(test["ds"], prophet_pred, label="Optimized Prophet")
    plt.plot(test["ds"], arima_pred, label="ARIMA")
    plt.plot(test["ds"], ensemble_pred, label="Ensemble")
    plt.legend()
    plt.title("Actual vs Forecast Comparison")
    plt.savefig("forecast_comparison.png")

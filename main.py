
import pandas as pd
from prophet import Prophet
from data_generation import generate_data
from prophet_optimization import optimize_prophet
from baseline_arima import train_arima
from ensemble import compute_weights, ensemble_forecast
from metrics import evaluate
from visualization import plot_results

df = generate_data()

train = df.iloc[:900]
val = df.iloc[900:1200]
test = df.iloc[1200:]

best_params = optimize_prophet(train, val)

model = Prophet(**best_params)
model.add_regressor("promo")
model.add_regressor("temperature")
model.fit(train)

prophet_pred = model.predict(test)["yhat"]

arima_model = train_arima(train)
arima_pred = arima_model.forecast(len(test))

mape_p = evaluate(val["y"], model.predict(val)["yhat"])["MAPE"]
mape_a = evaluate(val["y"], arima_model.forecast(len(val)))["MAPE"]

w1, w2 = compute_weights(mape_p, mape_a)
ensemble_pred = ensemble_forecast(prophet_pred.values, arima_pred.values, w1, w2)

metrics_table = pd.DataFrame([
    evaluate(test["y"], prophet_pred),
    evaluate(test["y"], arima_pred),
    evaluate(test["y"], ensemble_pred)
], index=["Prophet", "ARIMA", "Ensemble"])

metrics_table.to_csv("final_metrics.csv")

plot_results(test, prophet_pred, arima_pred, ensemble_pred)

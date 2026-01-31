
from prophet import Prophet
import optuna
from sklearn.metrics import mean_absolute_percentage_error

def objective(trial, train, val):
    params = {
        "seasonality_mode": trial.suggest_categorical("seasonality_mode", ["additive", "multiplicative"]),
        "changepoint_prior_scale": trial.suggest_float("changepoint_prior_scale", 0.01, 0.5),
        "seasonality_prior_scale": trial.suggest_float("seasonality_prior_scale", 1.0, 15.0)
    }

    model = Prophet(**params)
    model.add_regressor("promo")
    model.add_regressor("temperature")

    model.fit(train)
    forecast = model.predict(val)

    return mean_absolute_percentage_error(val["y"], forecast["yhat"])

def optimize_prophet(train, val, n_trials=20):
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda t: objective(t, train, val), n_trials=n_trials)
    return study.best_params

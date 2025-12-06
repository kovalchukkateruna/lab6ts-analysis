import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def exp_smoothing(series, horizon=30):
    """
    Експоненціальне згладжування (Holt-Winters additive)
    """
    model = ExponentialSmoothing(
        series,
        trend="add",
        seasonal=None
    ).fit()

    forecast = model.forecast(horizon)
    return model, forecast


def plot_results(series, model, forecast, save_path=None):
    """
    Графік результатів згладжування
    """
    plt.figure(figsize=(10, 5))
    plt.plot(series, label="Реальні дані")
    plt.plot(model.fittedvalues, label="Згладжені дані")
    plt.plot(range(len(series), len(series) + len(forecast)),
             forecast, label="Прогноз")

    plt.legend()
    plt.title("Експоненціальне згладжування Holt-Winters")
    plt.grid(alpha=0.4)

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()

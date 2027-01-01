import math
import warnings
import numpy as np

from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    Holt,
    ExponentialSmoothing
)

from statsmodels.tsa.statespace.sarimax import (
    SARIMAX
)


def forecast_naive(values, horizon=28):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid input.")

    return np.full(
        horizon,
        values[-1],
        dtype=np.float64
    )


def forecast_seasonal_naive(
    values,
    horizon=28,
    period=7
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if len(values) < period:
        raise ValueError("Insufficient history.")

    return np.tile(
        values[-period:],
        math.ceil(horizon / period)
    )[:horizon]


def forecast_moving_average(
    values,
    horizon=28,
    window=28
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if len(values) < window:
        raise ValueError("Insufficient history.")

    return np.full(
        horizon,
        values[-window:].mean()
    )


def forecast_ses(values, horizon=28):

    fitted = SimpleExpSmoothing(
        np.asarray(values, dtype=float),
        initialization_method="estimated"
    ).fit(optimized=True)

    return np.asarray(
        fitted.forecast(horizon)
    )


def forecast_holt(values, horizon=28):

    fitted = Holt(
        np.asarray(values, dtype=float),
        damped_trend=True,
        initialization_method="estimated"
    ).fit(optimized=True)

    return np.asarray(
        fitted.forecast(horizon)
    )


def forecast_holt_winters(
    values,
    horizon=28,
    period=7
):

    fitted = ExponentialSmoothing(
        np.asarray(values, dtype=float),
        trend="add",
        seasonal="add",
        seasonal_periods=period,
        initialization_method="estimated"
    ).fit(optimized=True)

    return np.asarray(
        fitted.forecast(horizon)
    )


def forecast_sarima(
    values,
    horizon=28,
    order=(1, 0, 0),
    seasonal_order=(1, 0, 0, 7),
    max_iterations=50
):

    model = SARIMAX(
        np.asarray(values, dtype=float),
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(
        disp=False,
        maxiter=max_iterations
    )

    return np.asarray(
        fitted.forecast(horizon)
    )

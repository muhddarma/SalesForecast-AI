import numpy as np
import pandas as pd

from statsmodels.tsa.seasonal import STL

from statsmodels.tsa.stattools import (
    acf,
    pacf
)


def component_strength(
    component,
    residual
):

    component = np.asarray(
        component,
        dtype=np.float64
    )

    residual = np.asarray(
        residual,
        dtype=np.float64
    )

    denominator = np.var(
        component + residual,
        ddof=1
    )

    if denominator <= 1e-12:

        return np.nan

    return float(
        np.clip(
            1 -
            np.var(
                residual,
                ddof=1
            ) / denominator,
            0,
            1
        )
    )


def decompose_series(
    values,
    period=7,
    robust=True
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if (
        not isinstance(
            period,
            (int, np.integer)
        )
        or period < 2
        or values.ndim != 1
        or len(values) < 2 * period
        or not np.isfinite(values).all()
    ):

        raise ValueError(
            "Invalid series or seasonal period."
        )

    result = STL(
        values,
        period=period,
        robust=robust
    ).fit()

    return pd.DataFrame({
        "observed": values,
        "trend": result.trend,
        "seasonal": result.seasonal,
        "residual": result.resid
    })


def correlation_diagnostics(
    values,
    acf_lags=56,
    pacf_lags=28
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or len(values) <= 2 * pacf_lags + 1
        or len(values) <= acf_lags
        or np.std(values) <= 1e-12
        or acf_lags < 1
        or pacf_lags < 1
    ):

        raise ValueError(
            "Invalid autocorrelation input."
        )

    return {
        "acf": acf(
            values,
            nlags=acf_lags,
            fft=True
        ),
        "pacf": pacf(
            values,
            nlags=pacf_lags,
            method="ywm"
        )
    }

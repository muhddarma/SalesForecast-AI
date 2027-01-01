import numpy as np


def calculate_forecast_metrics(
    actual,
    predicted,
    training,
    seasonal_period=7
):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    training = np.asarray(
        training,
        dtype=float
    )

    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or len(actual) != len(predicted)
        or len(actual) == 0
        or len(training) <= seasonal_period
    ):

        raise ValueError(
            "Invalid forecast metric inputs."
        )

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
        and np.isfinite(training).all()
    ):

        raise ValueError(
            "Nonfinite metric inputs."
        )

    error = predicted - actual

    seasonal_difference = (
        training[seasonal_period:]
        - training[:-seasonal_period]
    )

    mase_scale = np.mean(
        np.abs(seasonal_difference)
    )

    rmsse_scale = np.mean(
        seasonal_difference ** 2
    )

    wape_denominator = np.sum(
        np.abs(actual)
    )

    return {
        "mae": float(
            np.mean(np.abs(error))
        ),
        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "wape": float(
            np.sum(np.abs(error))
            / wape_denominator
        ) if wape_denominator > 1e-12 else np.nan,
        "mase": float(
            np.mean(np.abs(error))
            / mase_scale
        ) if mase_scale > 1e-12 else np.nan,
        "rmsse": float(
            np.sqrt(
                np.mean(error ** 2)
                / rmsse_scale
            )
        ) if rmsse_scale > 1e-12 else np.nan,
        "bias": float(
            np.mean(error)
        )
    }

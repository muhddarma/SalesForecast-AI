import numpy as np
import pandas as pd


def evaluate_forecast(
    actual,
    predicted,
    training,
    period=7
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
        len(actual) == 0
        or len(actual) != len(predicted)
        or len(training) <= period
        or not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
        or not np.isfinite(training).all()
    ):

        raise ValueError(
            "Invalid evaluation inputs."
        )

    error = predicted - actual

    differences = (
        training[period:]
        - training[:-period]
    )

    scale_mae = np.mean(
        np.abs(differences)
    )

    scale_mse = np.mean(
        differences ** 2
    )

    actual_sum = np.abs(actual).sum()

    return {
        "mae": float(
            np.mean(np.abs(error))
        ),
        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "wape": float(
            np.abs(error).sum() / actual_sum
        ) if actual_sum > 0 else np.nan,
        "mase": float(
            np.mean(np.abs(error)) / scale_mae
        ) if scale_mae > 1e-12 else np.nan,
        "rmsse": float(
            np.sqrt(
                np.mean(error ** 2) / scale_mse
            )
        ) if scale_mse > 1e-12 else np.nan,
        "bias": float(
            np.mean(error)
        )
    }


def build_leaderboard(
    forecasts,
    metric="wape"
):

    records = []

    for model, group in forecasts.groupby("model"):

        actual = group["actual"].to_numpy(
            dtype=float
        )

        predicted = group["forecast"].to_numpy(
            dtype=float
        )

        error = predicted - actual

        records.append({
            "model": model,
            "mae": float(
                np.mean(np.abs(error))
            ),
            "rmse": float(
                np.sqrt(np.mean(error ** 2))
            ),
            "wape": float(
                np.abs(error).sum()
                / np.abs(actual).sum()
            ),
            "bias": float(
                np.mean(error)
            )
        })

    return pd.DataFrame(records).sort_values(
        metric
    ).reset_index(drop=True)

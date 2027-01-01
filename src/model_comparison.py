import numpy as np
import pandas as pd


def build_model_leaderboard(
    forecast_frame,
    training_by_id
):

    required = {
        "id",
        "model",
        "actual",
        "forecast"
    }

    if not required.issubset(
        forecast_frame.columns
    ):

        raise ValueError(
            "Required forecast columns missing."
        )

    records = []

    for (model, series_id), group in (
        forecast_frame.groupby(
            ["model", "id"]
        )
    ):

        if series_id not in training_by_id:
            raise ValueError(
                "Missing historical training series."
            )

        actual = group["actual"].to_numpy(
            dtype=float
        )

        predicted = group["forecast"].to_numpy(
            dtype=float
        )

        error = predicted - actual

        records.append({
            "model": model,
            "id": series_id,
            "mae": float(
                np.mean(np.abs(error))
            ),
            "rmse": float(
                np.sqrt(np.mean(error ** 2))
            ),
            "wape": float(
                np.abs(error).sum()
                / np.abs(actual).sum()
            ) if np.abs(actual).sum() > 0 else np.nan,
            "bias": float(
                np.mean(error)
            )
        })

    return pd.DataFrame(records)

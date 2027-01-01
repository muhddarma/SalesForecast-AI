import numpy as np
import pandas as pd


LAG_WINDOWS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 28]


def make_feature_row(
    history,
    series_id,
    target_date
):

    history = np.asarray(
        history,
        dtype=np.float64
    )

    if (
        history.ndim != 1
        or len(history) < 28
        or not np.isfinite(history).all()
        or (history < 0).any()
    ):

        raise ValueError(
            "Invalid historical sales."
        )

    row = {}

    for lag in LAG_WINDOWS:

        row[f"lag_{lag}"] = float(
            history[-lag]
        )

    for window in ROLLING_WINDOWS:

        recent = history[-window:]

        row[f"rolling_mean_{window}"] = float(
            recent.mean()
        )

        row[f"rolling_std_{window}"] = float(
            recent.std(ddof=1)
        )

    date = pd.Timestamp(target_date)

    row["weekday"] = int(date.dayofweek)
    row["month"] = int(date.month)
    row["day_of_year"] = int(date.dayofyear)
    row["is_weekend"] = int(date.dayofweek >= 5)
    row["id"] = str(series_id)

    return row


def recursive_feature_forecast(
    model,
    history,
    series_id,
    future_dates,
    encoder,
    feature_columns
):

    history = list(
        np.asarray(history, dtype=float)
    )

    predictions = []

    for date in future_dates:

        features = make_feature_row(
            history,
            series_id,
            date
        )

        encoded = encoder(
            pd.DataFrame([features])
        ).reindex(
            columns=feature_columns,
            fill_value=0
        )

        prediction = float(
            model.predict(encoded)[0]
        )

        if not np.isfinite(prediction):
            raise ValueError(
                "Nonfinite forecast."
            )

        prediction = max(
            0.0,
            prediction
        )

        predictions.append(prediction)

        history.append(prediction)

    return np.asarray(
        predictions,
        dtype=float
    )

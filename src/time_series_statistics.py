import numpy as np
import pandas as pd


def trailing_statistics(
    values,
    window,
    exclude_current=False
):

    if not isinstance(
        window,
        (int, np.integer)
    ) or window < 2:

        raise ValueError(
            "Window must be an integer of at least 2."
        )

    series = pd.Series(
        values,
        dtype=np.float64
    )

    if series.empty:

        raise ValueError(
            "Input series is empty."
        )

    if not np.isfinite(
        series.to_numpy()
    ).all():

        raise ValueError(
            "Input must contain finite values."
        )

    if exclude_current:

        series = series.shift(1)

    return pd.DataFrame({
        "mean": series.rolling(
            window,
            min_periods=window
        ).mean(),
        "std": series.rolling(
            window,
            min_periods=window
        ).std()
    })


def demand_characteristics(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):

        raise ValueError(
            "Expected finite nonnegative sales."
        )

    positive = values[
        values > 0
    ]

    adi = (
        len(values) / len(positive)
        if len(positive)
        else np.nan
    )

    cv_squared = (
        (positive.std(ddof=1)
         / positive.mean()) ** 2
        if len(positive) >= 2
        else np.nan
    )

    if not np.isfinite(
        cv_squared
    ):

        category = "Undefined"

    elif adi < 1.32:

        category = (
            "Smooth"
            if cv_squared < 0.49
            else "Erratic"
        )

    else:

        category = (
            "Intermittent"
            if cv_squared < 0.49
            else "Lumpy"
        )

    return {
        "adi": float(adi),
        "cv_squared": float(cv_squared),
        "zero_sales_rate": float(
            (values == 0).mean()
        ),
        "demand_category": category
    }

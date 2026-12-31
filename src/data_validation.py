import numpy as np
import pandas as pd


def validate_sales_frame(
    frame,
    expected_series=None,
    expected_days=None
):

    required = {
        "id",
        "day_index",
        "date",
        "sales"
    }

    if not required.issubset(frame.columns):
        raise ValueError(
            "Required dataset columns are missing."
        )

    if frame.empty:
        raise ValueError("Dataset is empty.")

    if frame[list(required)].isna().any().any():
        raise ValueError(
            "Required dataset fields contain missing values."
        )

    if frame.duplicated(
        ["id", "day_index"]
    ).any():
        raise ValueError(
            "Duplicate series-day records."
        )

    sales = frame["sales"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(sales).all():
        raise ValueError("Nonfinite sales values.")

    if (sales < 0).any():
        raise ValueError("Negative sales values.")

    if not np.equal(
        sales,
        np.floor(sales)
    ).all():
        raise ValueError("Noninteger unit sales.")

    day_values = frame["day_index"].to_numpy(
        dtype=np.float64
    )

    if (
        not np.isfinite(day_values).all()
        or not np.equal(
            day_values,
            np.floor(day_values)
        ).all()
        or (day_values < 1).any()
    ):
        raise ValueError("Invalid day indices.")

    series_count = frame["id"].nunique()

    if expected_series is not None:

        if series_count != expected_series:
            raise ValueError(
                "Unexpected number of series."
            )

    reference_days = None
    reference_dates = None

    for _, group in frame.groupby("id"):

        group = group.sort_values(
            "day_index"
        )

        days = group["day_index"].to_numpy(
            dtype=np.int64
        )

        dates = pd.to_datetime(
            group["date"],
            errors="raise"
        ).reset_index(drop=True)

        if dates.isna().any():
            raise ValueError("Invalid dates.")

        if expected_days is not None:

            if len(days) != expected_days:
                raise ValueError(
                    "Unexpected series length."
                )

        if not np.all(np.diff(days) == 1):
            raise ValueError(
                "Nonconsecutive historical days."
            )

        if not dates.diff().dropna().eq(
            pd.Timedelta(days=1)
        ).all():
            raise ValueError(
                "Nonconsecutive historical dates."
            )

        if reference_days is None:

            reference_days = days
            reference_dates = dates

        elif (
            not np.array_equal(
                days,
                reference_days
            )
            or not dates.equals(
                reference_dates
            )
        ):
            raise ValueError(
                "Series have inconsistent calendars."
            )

    return {
        "valid": True,
        "rows": int(len(frame)),
        "series_count": int(series_count),
        "day_count": int(
            frame["day_index"].nunique()
        )
    }

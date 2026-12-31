import warnings
import numpy as np

from statsmodels.tsa.stattools import adfuller, kpss


def stationarity_diagnostic(
    values,
    alpha=0.05
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if (
        len(values) < 30
        or not np.isfinite(values).all()
        or np.std(values) <= 1e-12
    ):

        return {
            "status": "undefined",
            "adf_statistic": np.nan,
            "adf_pvalue": np.nan,
            "adf_lags": np.nan,
            "kpss_statistic": np.nan,
            "kpss_pvalue": np.nan,
            "kpss_lags": np.nan,
            "interpretation": "Insufficient variation or data",
            "warnings": ""
        }

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter(
            "always"
        )

        adf_result = adfuller(
            values,
            regression="c",
            autolag="AIC"
        )

        kpss_result = kpss(
            values,
            regression="c",
            nlags="auto"
        )

    adf_reject = (
        adf_result[1] < alpha
    )

    kpss_reject = (
        kpss_result[1] < alpha
    )

    if adf_reject and not kpss_reject:

        interpretation = (
            "Consistent with stationarity"
        )

    elif not adf_reject and kpss_reject:

        interpretation = (
            "Consistent with nonstationarity"
        )

    elif adf_reject and kpss_reject:

        interpretation = (
            "Conflicting evidence"
        )

    else:

        interpretation = "Inconclusive"

    return {
        "status": "completed",
        "adf_statistic": float(
            adf_result[0]
        ),
        "adf_pvalue": float(
            adf_result[1]
        ),
        "adf_lags": int(
            adf_result[2]
        ),
        "kpss_statistic": float(
            kpss_result[0]
        ),
        "kpss_pvalue": float(
            kpss_result[1]
        ),
        "kpss_lags": int(
            kpss_result[2]
        ),
        "interpretation":
            interpretation,
        "warnings": " | ".join(
            str(item.message)
            for item in captured
        )
    }


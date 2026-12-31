from pathlib import Path

import pandas as pd

from research_utils import (
    sha256_file,
    read_json
)

from data_validation import (
    validate_sales_frame
)


def load_processed_dataset(
    dataset_path,
    manifest_path
):

    dataset_path = Path(dataset_path)

    manifest = read_json(manifest_path)

    actual_hash = sha256_file(
        dataset_path
    )

    if actual_hash != manifest["sha256"]:
        raise ValueError(
            "Dataset SHA-256 fingerprint mismatch."
        )

    frame = pd.read_csv(
        dataset_path,
        parse_dates=["date"]
    )

    if len(frame) != manifest["rows"]:
        raise ValueError(
            "Dataset row count mismatch."
        )

    if len(frame.columns) != manifest["columns"]:
        raise ValueError(
            "Dataset column count mismatch."
        )

    validate_sales_frame(
        frame,
        expected_series=manifest["series_count"],
        expected_days=manifest["historical_days"]
    )

    return frame, manifest

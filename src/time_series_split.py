import numpy as np


def chronological_split(
    frame,
    training_end,
    validation_end,
    test_end
):

    if not (
        0 < training_end
        < validation_end
        < test_end
    ):
        raise ValueError(
            "Invalid chronological boundaries."
        )

    if frame.empty:
        raise ValueError("Dataset is empty.")

    if frame["day_index"].isna().any():
        raise ValueError("Missing day indices.")

    if not frame["day_index"].between(
        1,
        test_end
    ).all():
        raise ValueError(
            "Dataset contains out-of-range days."
        )

    result = frame.copy()

    result["split"] = np.select(
        [
            result["day_index"].le(
                training_end
            ),
            result["day_index"].le(
                validation_end
            ),
            result["day_index"].le(
                test_end
            )
        ],
        [
            "train",
            "validation",
            "test"
        ],
        default="unassigned"
    )

    partitions = {
        name: result.loc[
            result["split"].eq(name)
        ].copy()

        for name in [
            "train",
            "validation",
            "test"
        ]
    }

    if any(
        part.empty
        for part in partitions.values()
    ):
        raise ValueError(
            "One or more partitions are empty."
        )

    expected_lengths = {
        "train": training_end,
        "validation": (
            validation_end - training_end
        ),
        "test": (
            test_end - validation_end
        )
    }

    expected_series = set(result["id"])

    for name, part in partitions.items():

        if set(part["id"]) != expected_series:
            raise ValueError(
                "Inconsistent partition series."
            )

        if part.duplicated(
            ["id", "day_index"]
        ).any():
            raise ValueError(
                "Duplicate partition observations."
            )

        if not part.groupby(
            "id"
        ).size().eq(
            expected_lengths[name]
        ).all():
            raise ValueError(
                "Unexpected partition length."
            )

    if not (
        partitions["train"]["day_index"].max()
        <
        partitions["validation"]["day_index"].min()
        and
        partitions["validation"]["day_index"].max()
        <
        partitions["test"]["day_index"].min()
    ):
        raise ValueError(
            "Chronological separation failed."
        )

    return partitions


import numpy as np
import pandas as pd

NUMERIC_RULES = {
    "age": (0, 120),
    "fnlwgt": (1, None),
    "education-num": (1, 16),
    "capital-gain": (0, None),
    "capital-loss": (0, None),
    "hours-per-week": (0, 168)
}

CATEGORICAL_COLUMNS = [
    "workclass", "education", "marital-status",
    "occupation", "relationship", "race",
    "sex", "native-country"
]

INPUT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week", "native-country"
]


def validate_records(data, require_row_id=False):
    required = INPUT_COLUMNS.copy()

    if require_row_id:
        required.append("row_id")

    duplicated = data.columns[data.columns.duplicated()].tolist()

    if duplicated:
        raise ValueError(
            "Duplicate columns: " + ", ".join(duplicated)
        )

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    data = data.copy()

    for column in CATEGORICAL_COLUMNS:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .replace(["", "?"], pd.NA)
            .astype(object)
        )
        data[column] = data[column].where(
            pd.notna(data[column]), np.nan
        )

    for column, (minimum, maximum) in NUMERIC_RULES.items():
        original = data[column].astype("string").str.strip()
        original = original.replace(["", "?"], pd.NA)
        values = pd.to_numeric(original, errors="coerce")

        for row in data.index:
            raw = original.loc[row]
            value = values.loc[row]

            if pd.isna(raw):
                continue

            if pd.isna(value) or not np.isfinite(value):
                raise ValueError(
                    f"Invalid number at row {row}, attribute '{column}'"
                )

            if value % 1 != 0:
                raise ValueError(
                    f"Expected integer at row {row}, attribute '{column}'"
                )

            if minimum is not None and value < minimum:
                raise ValueError(
                    f"Value below minimum at row {row}, attribute '{column}'"
                )

            if maximum is not None and value > maximum:
                raise ValueError(
                    f"Value above maximum at row {row}, attribute '{column}'"
                )

        data[column] = values.astype("float64")

    return data

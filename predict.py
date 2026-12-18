
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from validation import validate_records


# All 14 original input attributes
REQUIRED_COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week", "native-country",
    "row_id"
]

# Validation ranges used by this application
NUMERIC_RULES = {
    "age": (0, 120),
    "fnlwgt": (1, None),
    "education-num": (1, 16),
    "capital-gain": (0, None),
    "capital-loss": (0, None),
    "hours-per-week": (0, 168)
}


def validate_data(data):

    # Check required headers
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Reject duplicate column headers
    if data.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names are not allowed."
        )

    data = data.copy()

    # Convert blank strings and ? to missing values
    for column in data.columns:
        if data[column].dtype == "object":
            data[column] = data[column].str.strip()
            data[column] = data[column].replace(
                ["", "?"],
                np.nan
            )

    # Check numeric fields
    for column, (minimum, maximum) in NUMERIC_RULES.items():

        numeric_values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        malformed = (
            data[column].notna()
            & numeric_values.isna()
        )

        for index in data.index[malformed]:
            raise ValueError(
                f"Invalid numerical value at row "
                f"{index}, attribute '{column}': "
                f"{data.at[index, column]}"
            )

        invalid_finite = (
            numeric_values.notna()
            & ~np.isfinite(numeric_values)
        )

        for index in data.index[invalid_finite]:
            raise ValueError(
                f"Non-finite number at row {index}, "
                f"attribute '{column}'"
            )

        # These Adult Census attributes are integers
        non_integer = (
            numeric_values.notna()
            & (numeric_values % 1 != 0)
        )

        for index in data.index[non_integer]:
            raise ValueError(
                f"Expected an integer at row {index}, "
                f"attribute '{column}'"
            )

        if minimum is not None:
            invalid_low = numeric_values < minimum

            for index in data.index[invalid_low.fillna(False)]:
                raise ValueError(
                    f"Value below minimum at row {index}, "
                    f"attribute '{column}': "
                    f"{numeric_values.at[index]}"
                )

        if maximum is not None:
            invalid_high = numeric_values > maximum

            for index in data.index[invalid_high.fillna(False)]:
                raise ValueError(
                    f"Value above maximum at row {index}, "
                    f"attribute '{column}': "
                    f"{numeric_values.at[index]}"
                )

        data[column] = numeric_values

    return data


def predict(model_path, input_path, output_path):

    saved = joblib.load(model_path)

    if isinstance(saved, dict):
        model = saved["pipeline"]
        threshold = saved.get("threshold", 0.5)
    else:
        model = saved
        threshold = 0.5

    data = pd.read_csv(
        input_path,
        dtype=str,
        keep_default_na=False
    )

    # Validate entire batch before predicting
    data = validate_records(data, require_row_id=True)

    # Always use zero-based input row positions
    row_ids = np.arange(len(data))

    # Remove attributes not used by the model
    features = data.drop(
        columns=["row_id", "income", "fnlwgt"],
        errors="ignore"
    ).copy()

    # Same engineered feature as training
    features["hours_above_40"] = (
        features["hours-per-week"] - 40
    ).clip(lower=0)

    # Use saved preprocessing pipeline
    probabilities = model.predict_proba(features)

    positive_index = list(
        model.classes_
    ).index(">50K")

    positive_probs = probabilities[:, positive_index]

    # Ensure probabilities are valid
    if not np.isfinite(positive_probs).all():
        raise ValueError(
            "Model returned non-finite probabilities."
        )

    if ((positive_probs < 0) | (positive_probs > 1)).any():
        raise ValueError(
            "Model returned probabilities outside [0,1]."
        )

    predictions = [
        ">50K" if probability >= threshold else "<=50K"
        for probability in positive_probs
    ]

    results = pd.DataFrame({
        "row_id": row_ids,
        "predicted_income": predictions,
        "probability_gt_50k": positive_probs
    })

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_path, index=False)

    print("Prediction completed successfully!")
    print("Total records:", len(results))
    print("\nFirst 5 predictions:")
    print(results.head().to_string(index=False))
    print("\nPredictions saved to:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Adult Census Income Prediction"
    )

    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    try:
        predict(
            args.model,
            args.input,
            args.output
        )
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(
            status=1,
            message=f"Prediction error: {error}\n"
        )


if __name__ == "__main__":
    main()

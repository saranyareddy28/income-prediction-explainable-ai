
import argparse
import time
from pathlib import Path
from validation import validate_records

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week",
    "native-country", "income"
]


def load_test_data(path):
    data = pd.read_csv(
        path,
        names=COLUMNS,
        skipinitialspace=True,
        na_values=["?", ""],
        comment="|"
    )

    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].str.strip()

    data["income"] = data["income"].str.rstrip(".")

    if not data["income"].isin(["<=50K", ">50K"]).all():
        raise ValueError("Invalid test income labels")
    
    data = validate_records(data)
    X = data.drop(columns=["income", "fnlwgt"])
    
 

    X["hours_above_40"] = (
        X["hours-per-week"] - 40
    ).clip(lower=0)

    return X, data["income"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    saved = joblib.load(args.model)

    model = (
        saved["pipeline"]
        if isinstance(saved, dict)
        else saved
    )

    threshold = (
        saved.get("threshold", 0.5)
        if isinstance(saved, dict)
        else 0.5
    )

    X, y = load_test_data(args.data)

    start = time.perf_counter()
    probabilities = model.predict_proba(X)
    prediction_time = time.perf_counter() - start

    positive_index = list(model.classes_).index(">50K")
    positive_probs = probabilities[:, positive_index]

    predictions = [
        ">50K" if p >= threshold else "<=50K"
        for p in positive_probs
    ]

    scores = {
        "model": Path(args.model).stem,
        "validation_f1": (
            saved.get("validation_f1")
            if isinstance(saved, dict)
            else None
        ),
        "test_accuracy": accuracy_score(y, predictions),
        "test_precision": precision_score(
            y, predictions, pos_label=">50K"
        ),
        "test_recall": recall_score(
            y, predictions, pos_label=">50K"
        ),
        "test_f1": f1_score(
            y, predictions, pos_label=">50K"
        ),
        "test_roc_auc": roc_auc_score(
            (y == ">50K").astype(int),
            positive_probs
        ),
        "training_time_seconds": (
            saved.get("training_time")
            if isinstance(saved, dict)
            else None
        ),
        "batch_prediction_time_seconds": prediction_time
    }

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([scores]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=["<=50K", ">50K"]
    )

    pd.DataFrame(
        cm,
        index=["Actual <=50K", "Actual >50K"],
        columns=["Predicted <=50K", "Predicted >50K"]
    ).to_csv(output_dir / "confusion_matrix.csv")

    print("\nMODEL EVALUATION RESULTS")
    for key, value in scores.items():
        print(f"{key}: {value}")

    print("\nConfusion Matrix:")
    print(cm)
    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()

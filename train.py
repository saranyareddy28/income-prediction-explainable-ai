
import argparse
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from validation import validate_records

# ----------------------------------------
# 1. Constants
# ----------------------------------------

RANDOM_SEED = 42
THRESHOLD = 0.5

COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week",
    "native-country", "income"
]

NUMERIC_COLUMNS = [
    "age",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "hours_above_40"
]

CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country"
]


# ----------------------------------------
# 2. Load dataset
# ----------------------------------------

def load_data(path):
    data = pd.read_csv(
        path,
        names=COLUMNS,
        skipinitialspace=True,
        na_values=["?"],
        comment="|"
    )

    for column in data.select_dtypes(
        include="object"
    ).columns:
        data[column] = data[column].str.strip()

    data["income"] = data["income"].str.rstrip(".")

    valid_labels = {"<=50K", ">50K"}

    invalid_labels = ~data["income"].isin(valid_labels)

    if invalid_labels.any():
        raise ValueError(
            "Invalid or missing income labels found."
        )

    print("Total rows:", len(data))
    print("Exact duplicate rows:", data.duplicated().sum())
    data = validate_records(data)
    return data


# ----------------------------------------
# 3. Feature engineering
# ----------------------------------------

def add_features(data):
    data = data.copy()

    data["hours_above_40"] = (
        data["hours-per-week"] - 40
    ).clip(lower=0)

    return data


# ----------------------------------------
# 4. Split training and validation data
# ----------------------------------------

def split_data(data):
    X = data.drop(columns=["income", "fnlwgt"])
    y = data["income"]

    X = add_features(X)

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y
    )


# ----------------------------------------
# 5. Preprocessing pipeline
# ----------------------------------------

def build_preprocessor(scale_numeric=True):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_COLUMNS
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_COLUMNS
        )
    ])


# ----------------------------------------
# 6. Hyperparameter configurations
# ----------------------------------------

def get_configs(family):

    if family == "logistic":
        return [
            {"C": 0.1},
            {"C": 1.0},
            {"C": 10.0}
        ]

    if family == "random_forest":
        return [
            {
                "n_estimators": 100,
                "max_depth": None
            },
            {
                "n_estimators": 200,
                "max_depth": 20
            },
            {
                "n_estimators": 300,
                "max_depth": 30
            }
        ]

    if family == "neural_network":
        return [
            {
                "hidden_layer_sizes": (32,),
                "alpha": 0.0001
            },
            {
                "hidden_layer_sizes": (64,),
                "alpha": 0.0001
            },
            {
                "hidden_layer_sizes": (64,),
                "alpha": 0.001
            }
        ]

    raise ValueError("Unknown model family.")


# ----------------------------------------
# 7. Build machine learning model
# ----------------------------------------

def build_model(family, config):

    if family == "logistic":
        return LogisticRegression(
            C=config["C"],
            max_iter=1000,
            random_state=RANDOM_SEED
        )

    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            random_state=RANDOM_SEED,
            n_jobs=-1
        )

    if family == "neural_network":
        return MLPClassifier(
            hidden_layer_sizes=config["hidden_layer_sizes"],
            alpha=config["alpha"],
            max_iter=500,
            early_stopping=False,
            random_state=RANDOM_SEED
        )

    raise ValueError("Unknown model family.")


# ----------------------------------------
# 8. Predict using classification threshold
# ----------------------------------------

def predict_threshold(model, X):

    probabilities = model.predict_proba(X)

    positive_index = list(
        model.classes_
    ).index(">50K")

    positive_probabilities = probabilities[:, positive_index]

    predictions = [
        ">50K" if probability >= THRESHOLD else "<=50K"
        for probability in positive_probabilities
    ]

    return predictions


# ----------------------------------------
# 9. Train and tune model
# ----------------------------------------

def train_family(family, X_train, X_val, y_train, y_val):

    configs = get_configs(family)

    best_model = None
    best_config = None
    best_val_f1 = -1
    best_train_f1 = None
    best_training_time = None

    for config in configs:

        scale_numeric = family != "random_forest"

        preprocessor = build_preprocessor(
            scale_numeric=scale_numeric
        )

        model = build_model(family, config)

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        start_time = time.perf_counter()

        pipeline.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        train_predictions = predict_threshold(
            pipeline,
            X_train
        )

        val_predictions = predict_threshold(
            pipeline,
            X_val
        )

        train_f1 = f1_score(
            y_train,
            train_predictions,
            pos_label=">50K"
        )

        val_f1 = f1_score(
            y_val,
            val_predictions,
            pos_label=">50K"
        )

        print("\nConfiguration:", config)
        print("Training F1:", train_f1)
        print("Validation F1:", val_f1)
        print("Training time:", round(training_time, 2), "seconds")

        if val_f1 > best_val_f1:
            best_model = pipeline
            best_config = config
            best_val_f1 = val_f1
            best_train_f1 = train_f1
            best_training_time = training_time

    return {
        "pipeline": best_model,
        "family": family,
        "best_config": best_config,
        "training_f1": best_train_f1,
        "validation_f1": best_val_f1,
        "training_time": best_training_time,
        "random_seed": RANDOM_SEED,
        "threshold": THRESHOLD
    }


# ----------------------------------------
# 10. Main program
# ----------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--family",
        required=True,
        choices=[
            "logistic",
            "random_forest",
            "neural_network"
        ]
    )

    parser.add_argument(
        "--data",
        required=True
    )

    parser.add_argument(
        "--out",
        required=True
    )

    args = parser.parse_args()

    data = load_data(args.data)

    X_train, X_val, y_train, y_val = split_data(data)

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    result = train_family(
        args.family,
        X_train,
        X_val,
        y_train,
        y_val
    )

    Path(args.out).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(result, args.out)

    print("\nBest configuration:", result["best_config"])
    print("Best training F1:", result["training_f1"])
    print("Best validation F1:", result["validation_f1"])
    print("Saved model to:", args.out)

    print("\nFinal implementation completed successfully!")


if __name__ == "__main__":
    main()

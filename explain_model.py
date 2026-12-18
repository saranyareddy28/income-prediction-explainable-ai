from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
import shap
import json
import argparse

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(
   description="LIME and SHAP explanations for Adult Income"
)

parser.add_argument(
    "--model",
    default="artifacts/random_forest.joblib",
    help="Path to the saved Assignment 1 model"
)

parser.add_argument(
    "--output",
    default="xai_assignment_2/results",
    help="Directory for explanation results"
)

args = parser.parse_args()

MODEL_PATH = ROOT / args.model
OUT = ROOT /args.output
OUT.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain", 
    "capital-loss", "hours-per-week",
    "native-country", "income"
]

ORIGINAL_FEATURES = [
    c for c in COLUMNS
    if c not in ("income", "fnlwgt")
]

CATEGORICAL = [
     "workclass", "education", "marital-status",
     "occupation", "relationship", "race",
     "sex", "native-country"
]


saved = joblib.load(MODEL_PATH)
model = saved["pipeline"] if isinstance(saved, dict) else saved


test_rows =  pd.read_csv(
    ROOT / "data" / "raw" / "adult.test",
    names=COLUMNS,
    skipinitialspace=True,
    na_values=["?", ""],
    comment="|"
)

for col in CATEGORICAL + ["income"]:
    test_rows[col] = (
        test_rows[col].astype("string").str.strip()
    )

test_rows["income"] = (
    test_rows["income"].str.rstrip(".")
)

test_rows = test_rows[
   test_rows["income"].isin(["<=50K", ">50K"])
].copy()


test_rows["row_id"] = test_rows.index


X_test = test_rows[ORIGINAL_FEATURES].copy()

for col in CATEGORICAL:
    X_test[col] = X_test[col].astype(object)
    X_test[col] = X_test[col].where(
        pd.notna(X_test[col]), np.nan
    )


X_test["hours_above_40"] = (
   X_test["hours-per-week"] - 40
).clip(lower=0)


probabilities = model.predict_proba(X_test)
classes = list(model.classes_)

predicted_indices = np.argmax(probabilities, axis=1)
predicted_labels = np.array(classes)[predicted_indices]
predicted_probabilities = probabilities[
   np.arange(len(probabilities)),
   predicted_indices
]

results = pd.DataFrame({
   "row_id": test_rows["row_id"].to_numpy(),
   "true_class": test_rows["income"].to_numpy(),
   "predicted_class": predicted_labels,
   "prob_le_50k": probabilities[
       :, classes.index("<=50K")
   ],
   "prob_gt_50k": probabilities[
       :, classes.index(">50K")
   ],
   "predicted_class_probability": predicted_probabilities
})

results["correct"] = (
    results["true_class"] == results["predicted_class"]
)

correct =  results[results["correct"]].copy()
incorrect = results[~results["correct"]].copy()

if len(correct) < 4 or len(incorrect) < 2:
    raise ValueError(
       "Not enough correct or incorrect predictions "
       "to select the required six instances."
    )


high_correct = correct.sort_values(
    ["predicted_class_probability", "row_id"],
    ascending=[False, True]
).head(2).copy()

high_correct["selection_category"] = "high_confidence_correct"


remaining_correct = correct.drop(high_correct.index)

low_correct = remaining_correct.sort_values(
    ["predicted_class_probability", "row_id"],
    ascending=[True, True]
).head(2).copy()

low_correct["selection_category"] = "low_confidence_correct"


high_incorrect = incorrect.sort_values(
    ["predicted_class_probability", "row_id"],
    ascending=[False, True]
).head(2).copy()

high_incorrect["selection_category"] = "high_confidence_incorrect"


selected = pd.concat(
    [high_correct, low_correct, high_incorrect],
    ignore_index=True
)



selected.to_csv(
    OUT / "selected_instances.csv",
    index=False
)

print("Model loaded successfully.")
print("Total test instances:", len(results))
print("Correct predictions:", len(correct))
print("Incorrect predictions:", len(incorrect))
print("\nSix selected instances:")
print(selected.to_string(index=False))
print("\nSaved to:", OUT / "selected_instances.csv")





from lime.lime_tabular import LimeTabularExplainer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load the original training data.
training_rows = pd.read_csv(
    ROOT / "data" / "raw" / "adult.data",
    names=COLUMNS,
    skipinitialspace=True,
    na_values=["?", ""],
    comment="|"
)

for col in CATEGORICAL + ["income"]:
    training_rows[col] = (
        training_rows[col].astype("string").str.strip()
    )

training_rows = training_rows[
    training_rows["income"].isin(["<=50K", ">50K"])
].copy()

train_rows, _ = train_test_split(
    training_rows,
    test_size=0.20,
    random_state=42,
    stratify=training_rows["income"]
)

# Work with the original features.
category_values = {}

for col in CATEGORICAL:
    values = sorted(
        set(train_rows[col].dropna().astype(str))
        | set(test_rows[col].dropna().astype(str))
    )
    category_values[col] = ["<MISSING>"] + values


def encode_inputs(frame):
    encoded = frame[ORIGINAL_FEATURES].copy()

    for col in CATEGORICAL:
        lookup = {
            value: index
            for index, value in enumerate(category_values[col])
        }
        encoded[col] = (
            encoded[col]
            .fillna("<MISSING>")
            .map(lookup)
            .astype(float)
        )

    return encoded.to_numpy(dtype=float)


def prediction_adapter(rows):
    arr = np.asarray(rows, dtype=float)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    frame = pd.DataFrame(arr, columns=ORIGINAL_FEATURES)

    for col in CATEGORICAL:
        values = category_values[col]
        codes = np.rint(frame[col].to_numpy()).astype(int)
        codes = np.clip(codes, 0, len(values) - 1)

        frame[col] = [
            np.nan if values[i] == "<MISSING>" else values[i]
            for i in codes
        ]

    frame["hours_above_40"] = (
        frame["hours-per-week"] - 40
    ).clip(lower=0)

    return model.predict_proba(frame)


# Verify that the adapter preserves predictions.
encoded_test = encode_inputs(test_rows)

np.testing.assert_allclose(
    model.predict_proba(X_test.iloc[:10]),
    prediction_adapter(encoded_test[:10]),
    atol=1e-10
)

print("\nLIME adapter verification passed.")

# Randomly sample 1,000 training rows.
encoded_train = encode_inputs(train_rows)

rng = np.random.default_rng(16)
reference_ids = rng.choice(
    len(encoded_train),
    size=1000,
    replace=False
)

reference = encoded_train[reference_ids]

categorical_indices = [
    ORIGINAL_FEATURES.index(col)
    for col in CATEGORICAL
]

lime_output = OUT / "lime"
lime_output.mkdir(parents=True, exist_ok=True)

for _, record in selected.iterrows():
    row_id = int(record["row_id"])
    target_class = record["predicted_class"]
    target_col = classes.index(target_class)

    # A fresh explainer gives each instance seed 6.
    lime_explainer = LimeTabularExplainer(
        reference,
        feature_names=ORIGINAL_FEATURES,
        class_names=classes,
        categorical_features=categorical_indices,
        categorical_names={
            ORIGINAL_FEATURES.index(col): category_values[col]
            for col in CATEGORICAL
        },
        mode="classification",
        discretize_continuous=True,
        discretizer="quartile",
        random_state=6
    )

    instance = encoded_test[test_rows.index.get_loc(row_id)]

    explanation = lime_explainer.explain_instance(
        instance,
        prediction_adapter,
        labels=(target_col,),
        num_features=len(ORIGINAL_FEATURES),
        num_samples=2000
    )

    weights = pd.DataFrame(
        explanation.as_list(label=target_col),
        columns=["feature_condition", "lime_weight"]
    )

    weights.to_csv(
        lime_output / f"lime_{row_id}.csv",
        index=False
    )

    top_five = weights.assign(
        absolute_weight=weights["lime_weight"].abs()
    ).nlargest(5, "absolute_weight")

    plt.figure(figsize=(9, 5))
    plt.barh(
        top_five["feature_condition"][::-1],
        top_five["lime_weight"][::-1]
    )
    plt.xlabel("LIME Weight")
    plt.title(f"LIME Explanation - Row {row_id}")
    plt.tight_layout()
    plt.savefig(
        lime_output / f"lime_{row_id}.png",
        dpi=150
    )
    plt.close()

    pd.DataFrame([{
        "row_id": row_id,
        "target_class": target_class,
        "local_fit_r2": explanation.score,
        "surrogate_prediction": float(
            np.asarray(explanation.local_pred).ravel()[0]
        )
    }]).to_csv(
        lime_output / f"lime_metadata_{row_id}.csv",
        index=False
    )

    print(f"LIME completed for row {row_id}")

print("\nAll six LIME explanations saved.")





shap_output = OUT / "shap"
shap_output.mkdir(parents=True, exist_ok=True)

background_ids = np.random.default_rng(66).choice(
    len(encoded_train),
    size=20,
    replace=False
)
background = encoded_train[background_ids]

shap_explainer = shap.KernelExplainer(
    prediction_adapter,
    background,
    link="identity"
)

for _, record in selected.iterrows():
    row_id = int(record["row_id"])
    target_class = record["predicted_class"]
    target_col = classes.index(target_class)

    instance = encoded_test[test_rows.index.get_loc(row_id)]

    np.random.seed(6)
    shap_result = shap_explainer.shap_values(
        instance.reshape(1, -1),
        nsamples=500,
        l1_reg=0
    )

    if isinstance(shap_result, list):
        target_values = np.asarray(shap_result[target_col])[0]
    else:
        shap_array = np.asarray(shap_result)
        if shap_array.ndim == 3:
            target_values = shap_array[0, :, target_col]
        else:
            target_values = shap_array[0]

    expected_value = np.asarray(
        shap_explainer.expected_value
    ).reshape(-1)[target_col]

    shap_df = pd.DataFrame({
        "feature": ORIGINAL_FEATURES,
        "shap_value": target_values
    })

    shap_df.to_csv(
        shap_output / f"shap_{row_id}.csv",
        index=False
    )

    top_five = shap_df.assign(
        absolute_shap=shap_df["shap_value"].abs()
    ).nlargest(5, "absolute_shap")

    plt.figure(figsize=(9, 5))
    plt.barh(
        top_five["feature"][::-1],
        top_five["shap_value"][::-1]
    )
    plt.xlabel("SHAP Value")
    plt.title(f"SHAP Explanation - Row {row_id}")
    plt.tight_layout()
    plt.savefig(
        shap_output / f"shap_{row_id}.png",
        dpi=150
    )
    plt.close()

    with open(shap_output / f"shap_metadata_{row_id}.json", "w") as f:
        json.dump({
            "row_id": row_id,
            "target_class": target_class,
            "shap_baseline": float(expected_value)
        }, f, indent=2)

    print(f"SHAP completed for row {row_id}")

print("\nAll six SHAP explanations saved.")





import re

comparison_rows = []


def original_feature(condition):
    matches = [
        feature for feature in ORIGINAL_FEATURES
        if re.search(
            r"(?<![\w-])" + re.escape(feature) + r"(?![\w-])",
            str(condition)
        )
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Cannot identify original feature: {condition}"
        )

    return matches[0]


def get_top_five(data, feature_col, weight_col):
    ranked = data.copy()
    ranked["absolute_weight"] = ranked[weight_col].abs()
    ranked["feature_order"] = ranked[feature_col].map(
        {name: i for i, name in enumerate(ORIGINAL_FEATURES)}
    )

    if ranked[feature_col].duplicated().any():
        raise ValueError("Duplicate original features in explanation")

    ranked = ranked.sort_values(
        ["absolute_weight", "feature_order"],
        ascending=[False, True]
    )

    return ranked[feature_col].head(5).tolist()


for _, record in selected.iterrows():
    row_id = int(record["row_id"])

    lime_data = pd.read_csv(
        lime_output / f"lime_{row_id}.csv"
    )

    shap_data = pd.read_csv(
        shap_output / f"shap_{row_id}.csv"
    )

    lime_data["feature"] = lime_data[
        "feature_condition"
    ].apply(original_feature)

    lime_top = get_top_five(
        lime_data, "feature", "lime_weight"
    )

    shap_top = get_top_five(
        shap_data, "feature", "shap_value"
    )

    intersection = set(lime_top) & set(shap_top)
    union = set(lime_top) | set(shap_top)

    jaccard = len(intersection) / len(union)

    comparison_rows.append({
        "row_id": row_id,
        "true_class": record["true_class"],
        "predicted_class": record["predicted_class"],
        "target_probability": record[
            "predicted_class_probability"
        ],
        "lime_top_five": ", ".join(lime_top),
        "shap_top_five": ", ".join(shap_top),
        "jaccard_similarity": jaccard
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    OUT / "lime_shap_comparison.csv",
    index=False
)

print("\nLIME vs SHAP Comparison:")
print(comparison_df.to_string(index=False))

print("\nMean Jaccard similarity:",
      round(comparison_df["jaccard_similarity"].mean(), 4))

print("\n Comparison table saved.")







# Select five reference rows from the SHAP background.
reference_indices = np.random.default_rng(16).choice(
    len(background),
    size=5,
    replace=False
)
replacement_rows = background[reference_indices]

# Generate ten random sets of three features.
random_rng = np.random.default_rng(100)
random_feature_sets = [
    random_rng.choice(
        len(ORIGINAL_FEATURES),
        size=3,
        replace=False
    ).tolist()
    for _ in range(10)
]

feature_positions = {
    feature: i
    for i, feature in enumerate(ORIGINAL_FEATURES)
}


def sensitivity(instance, target_col, feature_indices,
                original_probability):
    modified = np.repeat(
        instance.reshape(1, -1),
        len(replacement_rows),
        axis=0
    )

    # Replace only the selected features.
    modified[:, feature_indices] = (
        replacement_rows[:, feature_indices]
    )

    new_probabilities = prediction_adapter(modified)[
        :, target_col
    ]

    return float(
        np.mean(
            np.abs(new_probabilities - original_probability)
        )
    )


sensitivity_results = []

for _, record in selected.iterrows():
    row_id = int(record["row_id"])
    target_col = classes.index(record["predicted_class"])

    instance = encoded_test[
        test_rows.index.get_loc(row_id)
    ]

    original_probability = float(
        record["predicted_class_probability"]
    )

    lime_data = pd.read_csv(
        lime_output / f"lime_{row_id}.csv"
    )
    lime_data["feature"] = lime_data[
        "feature_condition"
    ].apply(original_feature)

    shap_data = pd.read_csv(
        shap_output / f"shap_{row_id}.csv"
    )

    lime_top_three = get_top_five(
        lime_data, "feature", "lime_weight"
    )[:3]

    shap_top_three = get_top_five(
        shap_data, "feature", "shap_value"
    )[:3]

    lime_indices = [
        feature_positions[f] for f in lime_top_three
    ]
    shap_indices = [
        feature_positions[f] for f in shap_top_three
    ]

    lime_change = sensitivity(
        instance, target_col, lime_indices,
        original_probability
    )

    shap_change = sensitivity(
        instance, target_col, shap_indices,
        original_probability
    )

    random_changes = [
        sensitivity(
            instance, target_col, indices,
            original_probability
        )
        for indices in random_feature_sets
    ]

    random_change = float(np.mean(random_changes))

    sensitivity_results.append({
        "row_id": row_id,
        "target_class": record["predicted_class"],
        "lime_top_three": ", ".join(lime_top_three),
        "shap_top_three": ", ".join(shap_top_three),
        "lime_avg_change": lime_change,
        "shap_avg_change": shap_change,
        "random_avg_change": random_change
    })

    print(f"Sensitivity completed for row {row_id}")


sensitivity_df = pd.DataFrame(sensitivity_results)

sensitivity_df.to_csv(
    OUT / "sensitivity_results.csv",
    index=False
)

print("\nSensitivity Results:")
print(sensitivity_df.to_string(index=False))
print("\n completed.")





from itertools import combinations

stability_rows = []
stability_run_rows = []


def calculate_mean_jaccard(feature_sets):
    similarities = []

    for first, second in combinations(feature_sets, 2):
        intersection = set(first) & set(second)
        union = set(first) | set(second)

        similarities.append(
            len(intersection) / len(union)
        )

    if len(similarities) != 15:
        raise ValueError(
            "Expected exactly 15 pairwise comparisons."
        )

    return float(np.mean(similarities))


for _, record in selected.iterrows():
    row_id = int(record["row_id"])
    target_col = classes.index(record["predicted_class"])

    instance = encoded_test[
        test_rows.index.get_loc(row_id)
    ]

    lime_feature_sets = []
    shap_feature_sets = []

    for seed in [1, 2, 3, 4, 5, 6]:

        if seed == 6:
            # Reuse the explanations already saved.
            lime_data = pd.read_csv(
                lime_output / f"lime_{row_id}.csv"
            )

            shap_data = pd.read_csv(
                shap_output / f"shap_{row_id}.csv"
            )

        else:
            # Repeat LIME using the same reference data.
            repeat_lime = LimeTabularExplainer(
                reference,
                feature_names=ORIGINAL_FEATURES,
                class_names=classes,
                categorical_features=categorical_indices,
                categorical_names={
                    ORIGINAL_FEATURES.index(col):
                    category_values[col]
                    for col in CATEGORICAL
                },
                mode="classification",
                discretize_continuous=True,
                discretizer="quartile",
                random_state=seed
            )

            lime_result = repeat_lime.explain_instance(
                instance,
                prediction_adapter,
                labels=(target_col,),
                num_features=len(ORIGINAL_FEATURES),
                num_samples=2000
            )

            lime_data = pd.DataFrame(
                lime_result.as_list(label=target_col),
                columns=[
                    "feature_condition",
                    "lime_weight"
                ]
            )

            # Repeat SHAP using the same background data.
            np.random.seed(seed)

            repeat_shap = shap.KernelExplainer(
                prediction_adapter,
                background,
                link="identity"
            )

            shap_result = repeat_shap.shap_values(
                instance.reshape(1, -1),
                nsamples=500,
                l1_reg=0,
                silent=True
            )

            if isinstance(shap_result, list):
                target_values = np.asarray(
                    shap_result[target_col]
                )[0]
            else:
                shap_array = np.asarray(shap_result)

                if shap_array.ndim == 3:
                    target_values = shap_array[
                        0, :, target_col
                    ]
                else:
                    target_values = shap_array[0]

            shap_data = pd.DataFrame({
                "feature": ORIGINAL_FEATURES,
                "shap_value": target_values
            })

        # Map LIME conditions to original features.
        lime_data["feature"] = lime_data[
            "feature_condition"
        ].apply(original_feature)

        lime_top = get_top_five(
            lime_data, "feature", "lime_weight"
        )

        shap_top = get_top_five(
            shap_data, "feature", "shap_value"
        )

        lime_feature_sets.append(lime_top)
        shap_feature_sets.append(shap_top)

        stability_run_rows.append({
            "row_id": row_id,
            "seed": seed,
            "lime_top_five": ", ".join(lime_top),
            "shap_top_five": ", ".join(shap_top)
        })

    lime_mean = calculate_mean_jaccard(
        lime_feature_sets
    )

    shap_mean = calculate_mean_jaccard(
        shap_feature_sets
    )

    stability_rows.append({
        "row_id": row_id,
        "lime_mean_jaccard": lime_mean,
        "shap_mean_jaccard": shap_mean
    })

    print(f"Stability completed for row {row_id}")


stability_df = pd.DataFrame(stability_rows)

stability_df.to_csv(
    OUT / "stability_results.csv",
    index=False
)

pd.DataFrame(stability_run_rows).to_csv(
    OUT / "stability_runs.csv",
    index=False
)

print("\nStability Results:")
print(stability_df.to_string(index=False))

least_stable_lime = stability_df.loc[
    stability_df["lime_mean_jaccard"].idxmin(),
    "row_id"
]

least_stable_shap = stability_df.loc[
    stability_df["shap_mean_jaccard"].idxmin(),
    "row_id"
]

print("\nLeast stable LIME row:", least_stable_lime)
print("Least stable SHAP row:", least_stable_shap)

print("\ncompleted successfully.")


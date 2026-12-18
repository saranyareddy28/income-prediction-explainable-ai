# Income prediction with LIME and SHAP

Compare three classifiers on UCI Adult data and measure the stability of individual explanations.

## Setup

Use Python 3.11 in a virtual environment. Run `python -m pip install -r requirements.txt` from the repository root. 

## Usage



Download the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) and place adult.data and adult.test in data/raw/. Run these commands from the repository root.

~~~sh
python train.py --family random_forest --data data/raw/adult.data --out artifacts/random_forest.joblib
python evaluate.py --model artifacts/random_forest.joblib --data data/raw/adult.test --out reports/random_forest
python explain_model.py --model artifacts/random_forest.joblib --output results
~~~

| Model | Validation F1 | Test accuracy |
| --- | ---: | ---: |
| Logistic regression | 0.6711 | 85.28% |
| Neural network | 0.6714 | 83.80% |
| Random forest | 0.6843 | 86.22% |

The selection criterion was validation F1 for income above $50,000. The selected model reached 0.671 test F1. Across three records, SHAP feature rankings had higher mean Jaccard similarity than LIME rankings under repeated runs. This small comparison only measures stability on those records.

AI assistance supported debugging and the design of explanation comparisons. The original academic work used separate script folders. These scripts share a directory here.

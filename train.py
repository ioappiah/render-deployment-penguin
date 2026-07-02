"""
train.py — trains a penguin-species classifier and saves it as ONE pipeline.

Multiclass problem: predict species (Adelie / Chinstrap / Gentoo) from physical
measurements. Preprocessing (scaling + one-hot encoding) is baked INTO the saved
pipeline, so the deployed artifact accepts raw penguin records — the exact shape
the API receives — instead of pre-cleaned numeric matrices.

Run:  python train.py
Out:  app/penguin_model.pkl
"""

import joblib
import pandas as pd
from palmerpenguins import load_penguins
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = "app/penguin_model.pkl"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]
CATEGORICAL_FEATURES = ["island", "sex"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "species"


def load_data() -> pd.DataFrame:
    """Load Palmer Penguins and drop rows with missing feature/target values."""
    df = load_penguins()
    df = df[FEATURES + [TARGET]].dropna().reset_index(drop=True)
    return df


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def main() -> None:
    df = load_data()
    print(f"Loaded {len(df)} penguins after cleaning.")
    print("Class balance:\n", df[TARGET].value_counts(), sep="")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe = build_pipeline()

    # 5-fold CV on the training set for a stability estimate.
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
    print(f"\n5-fold CV accuracy: {cv.mean():.3f} (+/- {cv.std():.3f})")

    pipe.fit(X_train, y_train)
    print("\n=== Held-out test set ===")
    print(classification_report(y_test, pipe.predict(X_test), digits=3))

    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved deployable pipeline -> {MODEL_PATH}")


if __name__ == "__main__":
    main()

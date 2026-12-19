"""Evaluate placement classifiers on a user-supplied CSV with train-only preprocessing."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_data(frame, target="Placement_Status", exclude=()):
    if target not in frame:
        raise ValueError(f"Missing target column: {target}")
    if frame[target].isna().any():
        raise ValueError("Target labels contain missing values.")
    if frame[target].nunique() != 2:
        raise ValueError("Expected exactly two outcome classes.")
    unknown = set(exclude) - set(frame.columns)
    if unknown:
        raise ValueError(f"Unknown excluded columns: {sorted(unknown)}")
    ignored = {target, *exclude}
    ignored.update(c for c in frame if c.strip().lower() == "student_id")
    features = frame.drop(columns=list(ignored))
    if features.empty:
        raise ValueError("No feature columns remain.")
    labels = frame[target]
    return train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )


def build_pipeline(features, estimator):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([("preprocessing", preprocessing), ("model", estimator)])


def evaluate(frame, target="Placement_Status", exclude=()):
    x_train, x_test, y_train, y_test = split_data(frame, target, exclude)
    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random forest": RandomForestClassifier(max_depth=5, random_state=42),
    }
    results = {}
    for name, estimator in models.items():
        pipeline = build_pipeline(x_train, estimator)
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        order = pipeline.classes_
        results[name] = {
            "accuracy": accuracy_score(y_test, predicted),
            "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
            "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
            "class_order": list(order),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=order),
            "classification_report": classification_report(
                y_test, predicted, labels=order, zero_division=0
            ),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", default="Placement_Status")
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    try:
        data = pd.read_csv(args.data)
        results = evaluate(data, args.target, args.exclude)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Records: {len(data)}; target: {args.target}")
    print("Single 80:20 stratified holdout; seed=42. Not cross-validation.")
    for name, result in results.items():
        print(f"\n{name}")
        print(f"Accuracy: {result['accuracy']:.3f}")
        print(f"Balanced accuracy: {result['balanced_accuracy']:.3f}")
        print(f"Macro F1: {result['macro_f1']:.3f}")
        print(f"Confusion matrix class order: {result['class_order']}")
        print(result["confusion_matrix"])
        print(result["classification_report"])


if __name__ == "__main__":
    main()

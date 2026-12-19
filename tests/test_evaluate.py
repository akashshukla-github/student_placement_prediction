"""Synthetic fixtures only; no claims about real student placement accuracy."""
import unittest

import pandas as pd
from sklearn.linear_model import LogisticRegression

from evaluate import build_pipeline, evaluate, split_data


def fixture():
    return pd.DataFrame({
        "Student_ID": range(60),
        "CGPA": [5 + (i % 10) * 0.4 for i in range(60)],
        "Branch": ["A", "B", "C"] * 20,
        "Placement_Status": ["Not Placed", "Placed"] * 30,
    })


class EvaluationTests(unittest.TestCase):
    def test_split_is_stratified_and_drops_identifier(self):
        x_train, x_test, y_train, y_test = split_data(fixture())
        self.assertEqual(len(x_train), 48)
        self.assertEqual(len(x_test), 12)
        self.assertNotIn("Student_ID", x_train)
        self.assertNotIn("Placement_Status", x_train)
        self.assertEqual(y_test.value_counts().tolist(), [6, 6])
        self.assertFalse(set(x_train.index) & set(x_test.index))

    def test_pipeline_handles_unseen_category(self):
        x_train, x_test, y_train, _ = split_data(fixture())
        model = build_pipeline(x_train, LogisticRegression(max_iter=1000))
        model.fit(x_train, y_train)
        unknown = x_test.iloc[:1].copy()
        unknown["Branch"] = "unseen"
        self.assertEqual(len(model.predict(unknown)), 1)

    def test_all_models_report_metrics(self):
        result = evaluate(fixture())
        self.assertEqual(len(result), 3)
        for model in result.values():
            self.assertTrue(0 <= model["macro_f1"] <= 1)
            self.assertEqual(model["confusion_matrix"].sum(), 12)

    def test_missing_target_raises(self):
        with self.assertRaisesRegex(ValueError, "Missing target"):
            split_data(fixture().drop(columns=["Placement_Status"]))


if __name__ == "__main__":
    unittest.main()

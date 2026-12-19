# Student Placement Prediction

**Supervised classification · Model evaluation · Exploratory data analysis**

This learning project compares Logistic Regression and Random Forest for binary placement-status prediction using student academic, skill and experience-related features. It demonstrates exploratory analysis, preprocessing, classification and interpretation of model outputs.

This is an educational experiment, not a tool for hiring, admission or judging individual students. The dataset's provenance and generalizability have not been established.

## Dataset and reproducibility

The initial project documentation described 45,000 records. The source CSV is not included in this repository, so this figure and the original evaluation results cannot currently be independently verified.

The original script expects `student_placement_dataset.csv` in the working directory, with columns such as `Student_ID`, `CGPA` and `Placement_Status`, along with categorical and numeric feature columns.

Provide a legitimately accessible CSV and confirm its source, license, target definition and whether the data is synthetic. Do not use private student records.

## Reproduce an improved evaluation

```bash
git clone https://github.com/akashshukla-github/student_placement_prediction.git
cd student_placement_prediction
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python evaluate.py --data student_placement_dataset.csv
python -m unittest discover -s tests -v
```

The new evaluation script:

1. Removes the identifier column, checks the target and splits the raw features into a stratified 80:20 train/test split (seed 42).
2. Fits numeric imputation/scaling and categorical imputation/one-hot encoding only on training data through scikit-learn pipelines.
3. Compares a majority-class baseline, Logistic Regression and Random Forest.
4. Prints held-out accuracy, balanced accuracy, macro F1, per-class classification reports and confusion matrices.

Use `--exclude COLUMN [COLUMN ...]` to exclude known post-outcome or leaky fields, and `--target COLUMN` if the target has a different name. The original [training/EDA script](student_placement_prediction.py) remains available for historical reference; the improved evaluation is separate.

## Original experimental outputs

The initial README reported the following **unverified historical** accuracy values:

| Model | Reported accuracy |
| --- | ---: |
| Logistic Regression | 86.4% |
| Random Forest | ~99% |

Near-perfect accuracy is a reason to investigate target leakage, duplicate records, synthetic label construction and train/test independence. It is **not** evidence of real-world placement prediction performance. These historic results are not results of the new pipeline.

| Placement distribution | CGPA vs. outcome |
| --- | --- |
| ![Placement distribution](placement_distribution.png) | ![CGPA vs placement](cgpa_vs_placement.png) |
| **Feature importance (original Random Forest)** | **Confusion matrix (original run)** |
| ![Feature importance](feature_importance.png) | ![Confusion matrix](confusion_matrix.png) |

Feature importance measures model association, not causal influence.

## Next steps

- Document data provenance, inspect duplicate or related rows, and audit every feature for post-outcome information.
- Use cross-validation on the training set for selection, keeping the test set untouched.
- Report class distribution and uncertainty; evaluate fairness across relevant groups if appropriate.
- Save reproducible evaluation outputs once the actual dataset is supplied.

## Files

- `evaluate.py`: improved, command-line evaluation pipeline.
- `student_placement_prediction.py`: original ML and EDA experiment.
- `tests/test_evaluate.py`: small synthetic-data smoke tests (not evidence of dataset performance).
- PNG files: original exploratory and evaluation visualizations.

**Author:** Akash Shukla

"""
FloraSense — Plant Stress ML Training Script
=============================================
Dataset  : data/plant_dataset.csv
Model out: models/plant_model.pkl

Dataset columns
---------------
  moisture     – soil moisture level    (0 – 100 %)
  temperature  – ambient temperature    (°C)
  humidity     – relative humidity      (%)
  vibration    – combined vibration     (0.0 – 1.0)
  label        – plant condition class  (string)

Label classes
-------------
  Happy | SlightStress | HighStress | NeedWater | Critical

Usage
-----
  python train_floraSense.py
"""

# ─── Standard library ───────────────────────────────────────────
import os
import sys

# ─── Third-party ────────────────────────────────────────────────
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ────────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────────

DATASET_PATH = os.path.join("data", "plant_dataset.csv")
MODEL_PATH   = os.path.join("models", "plant_model.pkl")

# Feature columns used for training
FEATURE_COLS = ["moisture", "temperature", "humidity", "vibration"]

# Target column
LABEL_COL = "label"

# Expected class order (used for consistent confusion matrix display)
CLASS_ORDER = ["Happy", "SlightStress", "HighStress", "NeedWater", "Critical"]

# Train / test split ratio
TEST_SIZE   = 0.20
RANDOM_STATE = 42


# ────────────────────────────────────────────────────────────────
# STEP 1 — Load Dataset
# ────────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """
    Load the CSV dataset from the given path.
    Raises a clear error if the file is missing or columns are wrong.
    """
    if not os.path.exists(path):
        sys.exit(
            f"\n[ERROR] Dataset not found: '{path}'\n"
            "  → Make sure 'data/plant_dataset.csv' exists before running."
        )

    df = pd.read_csv(path)

    # Validate expected columns are present
    required = set(FEATURE_COLS + [LABEL_COL])
    missing  = required - set(df.columns)
    if missing:
        sys.exit(
            f"\n[ERROR] Missing columns in dataset: {missing}\n"
            f"  → Found columns: {list(df.columns)}"
        )

    print(f"[1] Dataset loaded       : {path}")
    print(f"    Rows                 : {len(df)}")
    print(f"    Columns              : {list(df.columns)}")
    return df


# ────────────────────────────────────────────────────────────────
# STEP 2 — Separate Features and Labels
# ────────────────────────────────────────────────────────────────

def extract_features_labels(df: pd.DataFrame):
    """
    Separate the feature matrix X from the target vector y.
    Drops any rows with NaN values before splitting.
    """
    # Drop rows with missing values to keep training data clean
    original_len = len(df)
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL]).reset_index(drop=True)
    dropped = original_len - len(df)
    if dropped:
        print(f"    Dropped {dropped} row(s) with NaN values.")

    X = df[FEATURE_COLS].values   # shape: (n_samples, 4)
    y = df[LABEL_COL].values      # shape: (n_samples,)  — string labels

    print(f"\n[2] Features extracted   : {FEATURE_COLS}")
    print(f"    Feature matrix shape : {X.shape}")
    print(f"    Labels shape         : {y.shape}")
    return X, y


# ────────────────────────────────────────────────────────────────
# STEP 3 — Encode Labels
# ────────────────────────────────────────────────────────────────

def encode_labels(y: np.ndarray) -> tuple[np.ndarray, LabelEncoder]:
    """
    Encode string class labels to integers using LabelEncoder.
    The encoder is returned so it can be saved with the model for
    inverse-transforming predictions at inference time.

    Encoding example:
        Critical     → 0
        Happy        → 1
        HighStress   → 2
        NeedWater    → 3
        SlightStress → 4
    """
    encoder = LabelEncoder()
    encoder.fit(CLASS_ORDER)          # fit on fixed order for consistency
    y_encoded = encoder.transform(y)

    print(f"\n[3] Label encoding")
    print(f"    Classes  : {list(encoder.classes_)}")
    print(f"    Mapping  : { {cls: int(enc) for cls, enc in zip(encoder.classes_, encoder.transform(encoder.classes_))} }")
    return y_encoded, encoder


# ────────────────────────────────────────────────────────────────
# STEP 4 — Train / Test Split
# ────────────────────────────────────────────────────────────────

def split_data(X: np.ndarray, y: np.ndarray):
    """
    Split dataset into training (80%) and test (20%) sets.
    stratify=y ensures each class has the same proportion in
    both splits, which matters for imbalanced datasets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y,
    )

    print(f"\n[4] Train / test split")
    print(f"    Train samples : {len(X_train)}  ({100 - TEST_SIZE*100:.0f}%)")
    print(f"    Test  samples : {len(X_test)}   ({TEST_SIZE*100:.0f}%)")
    return X_train, X_test, y_train, y_test


# ────────────────────────────────────────────────────────────────
# STEP 5 — Train RandomForestClassifier
# ────────────────────────────────────────────────────────────────

def train_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """
    Train a RandomForestClassifier on the training set.

    Key hyperparameters:
        n_estimators  – 200 trees for stable predictions
        max_depth     – None (trees grow until pure leaves)
        class_weight  – 'balanced' to handle any class imbalance
        random_state  – fixed for reproducibility
        n_jobs        – -1 uses all available CPU cores
    """
    model = RandomForestClassifier(
        n_estimators  = 200,
        max_depth     = None,
        min_samples_split = 2,
        min_samples_leaf  = 1,
        max_features  = "sqrt",
        class_weight  = "balanced",
        random_state  = RANDOM_STATE,
        n_jobs        = -1,
    )

    print(f"\n[5] Training RandomForestClassifier …")
    model.fit(X_train, y_train)
    print(f"    Training complete  ✓")
    return model


# ────────────────────────────────────────────────────────────────
# STEP 6 — Print Model Accuracy
# ────────────────────────────────────────────────────────────────

def evaluate_accuracy(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoder: LabelEncoder,
) -> np.ndarray:
    """
    Predict on the test set, print overall accuracy and a
    per-class classification report.  Returns predictions array.
    """
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n[6] Model Accuracy")
    print(f"    {'─'*40}")
    print(f"    Test Accuracy  :  {acc * 100:.2f} %")
    print(f"    {'─'*40}")

    print("\n    Classification Report:")
    report = classification_report(
        y_test, y_pred,
        target_names = encoder.classes_,
        zero_division = 0,
    )
    # Indent each report line for consistent log formatting
    for line in report.splitlines():
        print(f"    {line}")

    return y_pred


# ────────────────────────────────────────────────────────────────
# STEP 7 — Display Confusion Matrix
# ────────────────────────────────────────────────────────────────

def display_confusion_matrix(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    encoder: LabelEncoder,
) -> None:
    """
    Print a labelled confusion matrix to the console.
    Rows = actual class, Columns = predicted class.
    """
    cm     = confusion_matrix(y_test, y_pred)
    labels = list(encoder.classes_)

    print(f"\n[7] Confusion Matrix  (rows = Actual, cols = Predicted)")

    # Header row
    col_w = max(len(lbl) for lbl in labels) + 2
    header = f"{'Actual \\ Pred':<{col_w}}" + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    print(f"    {header}")
    print(f"    {'─' * len(header)}")

    # Data rows
    for i, row_label in enumerate(labels):
        row_vals = "".join(f"{val:>{col_w}}" for val in cm[i])
        print(f"    {row_label:<{col_w}}{row_vals}")

    print()

    # Per-class summary (diagonal = correctly classified)
    print("    Per-class correct predictions:")
    for i, lbl in enumerate(labels):
        correct = cm[i, i]
        total   = cm[i].sum()
        bar     = "█" * int((correct / total) * 20) if total else ""
        print(f"    {lbl:<14}  {correct:>3}/{total:<3}  {bar}")


# ────────────────────────────────────────────────────────────────
# STEP 8 & 9 — Save Model with joblib
# ────────────────────────────────────────────────────────────────

def save_model(
    model: RandomForestClassifier,
    encoder: LabelEncoder,
    path: str,
) -> None:
    """
    Bundle the trained model + label encoder into a single dict
    and save to disk with joblib.

    Loading example:
        bundle  = joblib.load('models/plant_model.pkl')
        model   = bundle['model']
        encoder = bundle['encoder']
        y_pred  = encoder.inverse_transform(model.predict(X_new))
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    bundle = {
        "model":         model,
        "encoder":       encoder,
        "feature_cols":  FEATURE_COLS,
        "class_order":   CLASS_ORDER,
    }

    joblib.dump(bundle, path)
    size_kb = os.path.getsize(path) / 1024
    print(f"[8] Model saved          : {path}  ({size_kb:.1f} KB)")


# ────────────────────────────────────────────────────────────────
# FEATURE IMPORTANCE (bonus — useful insight)
# ────────────────────────────────────────────────────────────────

def print_feature_importance(model: RandomForestClassifier) -> None:
    """Print a simple bar chart of feature importances to the console."""
    importances = model.feature_importances_
    print("\n    Feature Importances:")
    for feat, imp in sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"    {feat:<14}  {imp:.4f}  {bar}")


# ────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 56)
    print("  FloraSense — Plant Stress ML Training")
    print("=" * 56)

    # 1. Load dataset
    df = load_dataset(DATASET_PATH)

    # 2. Separate features and labels
    X, y = extract_features_labels(df)

    # 3. Encode string labels → integers
    y_encoded, encoder = encode_labels(y)

    # 4. Train / test split (80 / 20)
    X_train, X_test, y_train, y_test = split_data(X, y_encoded)

    # 5. Train RandomForestClassifier
    model = train_model(X_train, y_train)

    # 6. Print accuracy + classification report
    y_pred = evaluate_accuracy(model, X_test, y_test, encoder)

    # 7. Display confusion matrix
    display_confusion_matrix(y_test, y_pred, encoder)

    # Bonus: feature importance breakdown
    print_feature_importance(model)

    # 8 & 9. Save model + encoder via joblib
    save_model(model, encoder, MODEL_PATH)

    print("\n  Done. ✅")
    print("=" * 56)


if __name__ == "__main__":
    main()

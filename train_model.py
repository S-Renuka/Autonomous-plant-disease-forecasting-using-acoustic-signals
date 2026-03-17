"""
FloraSense AI — Model Training Script
======================================
Trains a RandomForestClassifier on the plant sensor dataset
and saves a reusable model bundle to models/plant_model.pkl.

Dataset  : data/plant_dataset.csv
Model    : models/plant_model.pkl

Run:
    python train_model.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for scripts & servers
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────

DATASET_PATH  = os.path.join("data",   "plant_dataset.csv")
MODEL_PATH    = os.path.join("models", "plant_model.pkl")

FEATURE_COLS  = ["moisture", "temperature", "humidity", "vibration"]
LABEL_COL     = "label"

# Fixed ordering ensures consistent label ↔ integer mapping
CLASS_ORDER   = ["Happy", "SlightStress", "HighStress", "NeedWater", "Critical"]

TEST_SIZE     = 0.20
RANDOM_STATE  = 42


# ─────────────────────────────────────────────────────────
# STEP 1 — Load Dataset
# ─────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load CSV and validate all required columns are present."""
    if not os.path.exists(path):
        sys.exit(
            f"\n[ERROR] Dataset not found: '{path}'\n"
            "  → Run  python generate_dataset.py  first."
        )

    df = pd.read_csv(path)

    required = set(FEATURE_COLS + [LABEL_COL])
    missing  = required - set(df.columns)
    if missing:
        sys.exit(
            f"\n[ERROR] Missing columns: {missing}\n"
            f"  → Found: {list(df.columns)}"
        )

    unknown = set(df[LABEL_COL].unique()) - set(CLASS_ORDER)
    if unknown:
        sys.exit(
            f"\n[ERROR] Unknown label values: {unknown}\n"
            f"  → Expected: {CLASS_ORDER}"
        )

    print(f"[1] Dataset loaded       : {path}  ({len(df)} rows)")
    return df


# ─────────────────────────────────────────────────────────
# STEP 2 — Separate Features and Labels
# ─────────────────────────────────────────────────────────

def extract_features_labels(df: pd.DataFrame) -> tuple:
    """Drop NaN rows, return feature matrix X and label vector y."""
    initial = len(df)
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL]).reset_index(drop=True)
    if len(df) < initial:
        print(f"    Dropped {initial - len(df)} row(s) containing NaN.")

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values

    print(f"[2] Features extracted   : {FEATURE_COLS}")
    print(f"    Feature matrix shape : {X.shape}")
    return X, y


# ─────────────────────────────────────────────────────────
# STEP 3 — Encode Labels
# ─────────────────────────────────────────────────────────

def encode_labels(y: np.ndarray) -> tuple:
    """
    Encode string labels to integers with a fixed class order.
    Returns (y_encoded, fitted LabelEncoder).
    """
    encoder = LabelEncoder()
    encoder.fit(CLASS_ORDER)
    y_enc = encoder.transform(y)

    print(f"[3] Label encoding")
    print(f"    Mapping : { {c: int(encoder.transform([c])[0]) for c in CLASS_ORDER} }")
    return y_enc, encoder


# ─────────────────────────────────────────────────────────
# STEP 4 — Train / Test Split (80 / 20, stratified)
# ─────────────────────────────────────────────────────────

def split_data(X: np.ndarray, y: np.ndarray) -> tuple:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y,
    )
    print(f"[4] Train/test split     : {len(X_train)} train / {len(X_test)} test  "
          f"({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)})")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────
# STEP 5 — Train RandomForestClassifier
# ─────────────────────────────────────────────────────────

def train_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """
    Fit a RandomForestClassifier on the training set.

    Hyperparameters
    ---------------
    n_estimators  = 200   – ensemble of 200 decision trees
    max_features  = sqrt  – sqrt(n_features) candidates per split
    class_weight  = balanced – handles class imbalance automatically
    n_jobs        = -1    – exploit all CPU cores
    random_state  = 42    – reproducible results
    """
    model = RandomForestClassifier(
        n_estimators     = 200,
        max_depth        = None,
        min_samples_split= 2,
        min_samples_leaf = 1,
        max_features     = "sqrt",
        class_weight     = "balanced",
        random_state     = RANDOM_STATE,
        n_jobs           = -1,
    )

    print("[5] Training RandomForestClassifier …")
    model.fit(X_train, y_train)
    print("    Training complete  ✓")
    return model


# ─────────────────────────────────────────────────────────
# STEP 6 — Print Accuracy
# ─────────────────────────────────────────────────────────

def evaluate_accuracy(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoder: LabelEncoder,
) -> np.ndarray:
    """Predict on test set, print overall accuracy."""
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"[6] Model accuracy")
    print(f"    {'─'*42}")
    print(f"    Test Accuracy   :  {acc * 100:.2f} %")
    print(f"    {'─'*42}")

    print("    Running 5-fold cross-validation …", end="", flush=True)
    cv = cross_val_score(model, X_test, y_test, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"\r    CV Mean Accuracy:  {cv.mean()*100:.2f} %  ±  {cv.std()*100:.2f} %")
    return y_pred


# ─────────────────────────────────────────────────────────
# STEP 7 — Precision / Recall / F1 Report
# ─────────────────────────────────────────────────────────

def print_classification_report(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    encoder: LabelEncoder,
) -> None:
    """Print the per-class precision, recall, and F1-score table."""
    print("\n[7] Classification report")
    report = classification_report(
        y_test, y_pred,
        target_names = encoder.classes_,
        zero_division= 0,
    )
    for line in report.splitlines():
        print(f"    {line}")


# ─────────────────────────────────────────────────────────
# STEP 8 — Confusion Matrix
# ─────────────────────────────────────────────────────────

def display_confusion_matrix(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    encoder: LabelEncoder,
) -> None:
    """Print a labelled confusion matrix and per-class accuracy bars."""
    cm     = confusion_matrix(y_test, y_pred)
    labels = list(encoder.classes_)
    cw     = max(len(l) for l in labels) + 2

    print("\n[8] Confusion Matrix  (rows = Actual | cols = Predicted)")
    header = f"{'':>{cw}}" + "".join(f"{l:>{cw}}" for l in labels)
    print(f"    {header}")
    print(f"    {'─' * len(header)}")
    for i, row_lbl in enumerate(labels):
        row = "".join(f"{v:>{cw}}" for v in cm[i])
        print(f"    {row_lbl:<{cw}}{row}")

    print("\n    Per-class accuracy:")
    for i, lbl in enumerate(labels):
        ok    = cm[i, i]
        total = cm[i].sum()
        bar   = "█" * int(ok / total * 24) if total else ""
        print(f"    {lbl:<14}  {ok:>3}/{total:<3}  {bar}")


# ─────────────────────────────────────────────────────────
# Feature Importance
# ─────────────────────────────────────────────────────────

def print_feature_importance(model: RandomForestClassifier) -> None:
    imps = model.feature_importances_
    print("\n    Feature importances:")
    for feat, imp in sorted(zip(FEATURE_COLS, imps), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"    {feat:<14}  {imp:.4f}  {bar}")


# ─────────────────────────────────────────────────────────
# STEP 9a — Seaborn Confusion Matrix Heatmap
# ─────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    encoder: LabelEncoder,
    out_dir: str = "models",
) -> None:
    """
    Save a colour-coded seaborn heatmap of the confusion matrix to
    ``<out_dir>/confusion_matrix.png``.

    Rows = Actual class, Columns = Predicted class.
    """
    cm     = confusion_matrix(y_test, y_pred)
    labels = list(encoder.classes_)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot      = True,
        fmt        = "d",
        cmap       = "YlOrRd",
        xticklabels= labels,
        yticklabels= labels,
        linewidths = 0.5,
        ax         = ax,
    )
    ax.set_title("FloraSense — Confusion Matrix", fontsize=14, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label",    fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"\n[9a] Confusion matrix plot saved : {save_path}")


# ─────────────────────────────────────────────────────────
# STEP 9b — Matplotlib Feature Importance Bar Chart
# ─────────────────────────────────────────────────────────

def plot_feature_importance(
    model: RandomForestClassifier,
    out_dir: str = "models",
) -> None:
    """
    Save a horizontal bar chart of Random Forest feature importances to
    ``<out_dir>/feature_importance.png``.
    """
    imps    = model.feature_importances_
    indices = np.argsort(imps)[::-1]
    sorted_feats = [FEATURE_COLS[i] for i in indices]
    sorted_imps  = imps[indices]

    # Colour-map: darker = more important
    colours = plt.cm.RdYlGn(sorted_imps / sorted_imps.max())

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(sorted_feats[::-1], sorted_imps[::-1], color=colours[::-1], edgecolor="grey")

    for bar, val in zip(bars, sorted_imps[::-1]):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center", fontsize=9,
        )

    ax.set_title("FloraSense — Sensor Feature Importance", fontsize=13, pad=10)
    ax.set_xlabel("Mean Decrease in Impurity (Gini)", fontsize=10)
    ax.set_xlim(0, sorted_imps.max() * 1.18)
    ax.invert_yaxis()
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "feature_importance.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[9b] Feature importance plot saved: {save_path}")


# ─────────────────────────────────────────────────────────
# STEP 10 — Save Model Bundle with joblib
# ─────────────────────────────────────────────────────────

def save_model(
    model: RandomForestClassifier,
    encoder: LabelEncoder,
    path: str,
) -> None:
    """
    Save a bundle dict so both model and encoder travel together.

    Loading:
        bundle  = joblib.load('models/plant_model.pkl')
        model   = bundle['model']
        encoder = bundle['encoder']
        labels  = encoder.inverse_transform(model.predict(X_new))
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
    print(f"\n[10] Model saved         : {path}  ({size_kb:.1f} KB)")


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 56)
    print("  FloraSense AI — Model Training")
    print("=" * 56)

    df                              = load_dataset(DATASET_PATH)
    X, y                            = extract_features_labels(df)
    y_enc, encoder                  = encode_labels(y)
    X_train, X_test, y_train, y_test = split_data(X, y_enc)
    model                           = train_model(X_train, y_train)
    y_pred                          = evaluate_accuracy(model, X_test, y_test, encoder)

    print_classification_report(y_test, y_pred, encoder)
    display_confusion_matrix(y_test, y_pred, encoder)
    print_feature_importance(model)
    plot_confusion_matrix(y_test, y_pred, encoder)
    plot_feature_importance(model)
    save_model(model, encoder, MODEL_PATH)

    print("\n  All done. ✅")
    print("=" * 56)


if __name__ == "__main__":
    main()

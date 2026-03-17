"""
FloraSense AI — Synthetic Dataset Generator
============================================
Generates a realistic labelled CSV dataset for training the
plant stress classification model.

Output  : data/plant_dataset.csv
Columns : moisture, temperature, humidity, vibration, label

Label classes
-------------
  Happy | SlightStress | HighStress | NeedWater | Critical

Sensor ranges
-------------
  moisture    : 0  – 100  (% soil water)
  temperature : 10 – 50   (°C)
  humidity    : 10 – 100  (% relative)
  vibration   : 0.0 – 1.0 (normalised combined Piezo + ADXL345 + MPU6050)

Run:
    python generate_dataset.py
"""

import os
import numpy as np
import pandas as pd

# ────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────
SEED              = 42
SAMPLES_PER_CLASS = 800           # 800 × 5 = 4 000 total rows
OUTPUT_PATH       = os.path.join("data", "plant_dataset.csv")

np.random.seed(SEED)


# ────────────────────────────────────────────────
# Helper — Clipped Gaussian Sampling
# ────────────────────────────────────────────────
def cg(mean: float, std: float, low: float, high: float, n: int) -> np.ndarray:
    """Draw n samples from N(mean, std) clamped to [low, high]."""
    return np.clip(np.random.normal(mean, std, n), low, high)


# ────────────────────────────────────────────────
# Per-class sensor distributions
# ────────────────────────────────────────────────
CLASS_SPECS: dict = {
    # label → { feature: (mean, std, min, max) }

    "Happy": {
        # Optimal conditions: good moisture, mild temp, moderate humidity, low vibration
        "moisture":    (60,   8,   40,  75),
        "temperature": (22,   2,   18,  26),
        "humidity":    (60,   6,   50,  72),
        "vibration":   (0.12, 0.04, 0.0, 0.28),
    },

    "SlightStress": {
        # Slightly low moisture, slightly elevated temp
        "moisture":    (32,   5,   24,  42),
        "temperature": (28,   2,   24,  33),
        "humidity":    (45,   7,   34,  56),
        "vibration":   (0.38, 0.07, 0.25, 0.54),
    },

    "HighStress": {
        # Significantly low moisture, high temp, low humidity, elevated vibration
        "moisture":    (20,   5,   10,  32),
        "temperature": (35,   3,   28,  42),
        "humidity":    (30,   6,   18,  42),
        "vibration":   (0.65, 0.07, 0.50, 0.80),
    },

    "NeedWater": {
        # Very low moisture is the dominant signal
        "moisture":    (12,   4,    4,  22),
        "temperature": (25,   4,   18,  36),
        "humidity":    (38,   8,   20,  56),
        "vibration":   (0.28, 0.09, 0.08, 0.50),
    },

    "Critical": {
        # Emergency: near-zero moisture, extreme heat, very low humidity, peak vibration
        "moisture":    (5,    3,    0,  13),
        "temperature": (43,   4,   36,  50),
        "humidity":    (16,   4,   10,  26),
        "vibration":   (0.88, 0.05, 0.76, 1.0),
    },
}


# ────────────────────────────────────────────────
# Dataset generation
# ────────────────────────────────────────────────
def generate_class_data(label: str, n: int = SAMPLES_PER_CLASS) -> pd.DataFrame:
    """Generate n rows for a single label class."""
    spec = CLASS_SPECS[label]
    return pd.DataFrame({
        "moisture":    np.round(cg(*spec["moisture"],    n), 2),
        "temperature": np.round(cg(*spec["temperature"], n), 2),
        "humidity":    np.round(cg(*spec["humidity"],    n), 2),
        "vibration":   np.round(cg(*spec["vibration"],   n), 3),
        "label":       label,
    })


def main() -> None:
    os.makedirs("data", exist_ok=True)

    frames = [generate_class_data(lbl) for lbl in CLASS_SPECS]
    df     = pd.concat(frames, ignore_index=True)

    # Shuffle rows so classes are interleaved
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    df.to_csv(OUTPUT_PATH, index=False)

    # ── Summary ──────────────────────────────────
    print("=" * 54)
    print("  FloraSense AI — Dataset Generator")
    print("=" * 54)
    print(f"\n  Saved   : {OUTPUT_PATH}")
    print(f"  Rows    : {len(df)}")
    print(f"  Columns : {list(df.columns)}\n")
    print("  Class distribution:")
    for lbl, count in df["label"].value_counts().sort_index().items():
        bar = "█" * int(count / SAMPLES_PER_CLASS * 20)
        print(f"    {lbl:<14}  {count}  {bar}")

    print("\n  Feature statistics:")
    print(df[["moisture", "temperature", "humidity", "vibration"]]
          .describe().round(3).to_string(index=True))
    print("\n  Done. ✅")
    print("=" * 54)


if __name__ == "__main__":
    main()

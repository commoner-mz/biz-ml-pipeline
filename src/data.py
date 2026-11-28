"""Data processing: dataset construction, cleaning, and stratified train/validation split.

The bundled builder produces a reproducible imbalanced binary-classification
dataset so the pipeline runs without external dependencies. Replace
`build_dataset` with a production data connector when integrating a real source.
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_dataset(n_samples=6000, random_state=42):
    """Build an imbalanced binary-classification dataset (~8% positive rate)."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.92, 0.08],
        flip_y=0.01,
        random_state=random_state,
    )
    cols = [f"f{i:02d}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    # Cleaning: drop duplicate records (mirrors production log deduplication)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_and_save(df):
    """Stratified split preserving the label ratio; persist both splits as CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train, valid = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )
    train.to_csv(DATA_DIR / "train.csv", index=False)
    valid.to_csv(DATA_DIR / "valid.csv", index=False)
    pos_rate = float(df["label"].mean())
    print(f"[data] rows={len(df)} positive_rate={pos_rate:.2%} (imbalanced; handled via sample weights)")
    return train, valid


if __name__ == "__main__":
    split_and_save(build_dataset())

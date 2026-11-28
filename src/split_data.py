"""Script to split raw data/dataset.csv into custom train and dev splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = Path("data/dataset.csv")
OUT_DIR = Path("data/custom_splits")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading raw dataset from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df):,} rows.")

    # Remove completely empty rows if any
    valid_df = df.dropna(subset=["Franco", "Egyptian"]).copy()
    print(f"Valid non-null rows: {len(valid_df):,}")

    train_df, dev_df = train_test_split(
        valid_df,
        test_size=0.10,
        random_state=42,
        shuffle=True,
    )
    print(f"Split completed: Train = {len(train_df):,} rows, Dev = {len(dev_df):,} rows.")

    train_path = OUT_DIR / "train.csv"
    dev_path = OUT_DIR / "dev.csv"

    print(f"Saving train split to {train_path}...")
    train_df.to_csv(train_path, index=False)

    print(f"Saving dev split to {dev_path}...")
    dev_df.to_csv(dev_path, index=False)

    print("Splits successfully written to data/custom_splits/")


if __name__ == "__main__":
    main()

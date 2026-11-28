"""Load the GonzaloA/fake_news dataset from the Hugging Face Hub.

~45k English news articles (title + text), label 0 = fake, 1 = real.
It comes with train / validation / test splits, which we keep as they are.
"""

import pandas as pd

DATASET = "GonzaloA/fake_news"
LABELS = {0: "fake", 1: "real"}


def load_split(split: str) -> pd.DataFrame:
    """Return one split as a DataFrame with columns: title, text, label, content."""
    from datasets import load_dataset  # imported here so tests don't need it

    df = load_dataset(DATASET, split=split).to_pandas()
    df = df[["title", "text", "label"]].fillna("")
    df["content"] = (df["title"] + ". " + df["text"]).str.strip()
    df = df[df["content"].str.len() > 20]          # drop empty articles
    return df.drop_duplicates("content").reset_index(drop=True)


def load_all() -> dict[str, pd.DataFrame]:
    return {s: load_split(s) for s in ("train", "validation", "test")}


if __name__ == "__main__":
    for name, df in load_all().items():
        counts = df["label"].map(LABELS).value_counts().to_dict()
        print(f"{name:10s} {len(df):6d} articles  {counts}")

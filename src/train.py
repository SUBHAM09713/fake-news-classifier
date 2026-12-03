"""Train and compare models, then save the best one.

Usage:
    python -m src.train               # with shortcut clues removed (honest model)
    python -m src.train --keep-shortcuts   # leave them in, to see the leakage effect
"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.clean import clean
from src.data import load_all
from src.model import candidate_models, make_pipeline, top_words

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def train_app_model(model_name: str = "linear svm"):
    """Quick path for the app on a fresh deployment: train only the model that
    won the full comparison (Linear SVM on clean text) and save it.
    Run `python -m src.train` for the full comparison and metrics."""
    from sklearn.base import clone
    train = load_all()["train"]
    X = [clean(t, True) for t in train["content"]]
    pipe = make_pipeline(clone(candidate_models()[model_name])).fit(X, train["label"].values)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / "model_clean.joblib")
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-shortcuts", action="store_true",
                        help="don't strip Reuters datelines, image credits, links")
    args = parser.parse_args()
    strip = not args.keep_shortcuts
    tag = "clean" if strip else "with_shortcuts"

    print("Loading data ...")
    splits = load_all()
    X = {k: [clean(t, strip) for t in df["content"]] for k, df in splits.items()}
    y = {k: df["label"].values for k, df in splits.items()}

    # Choose the model on the validation split; test is used once at the end.
    print(f"\n=== shortcuts removed: {strip} ===")
    best = (None, -1.0, None)
    for name, model in candidate_models().items():
        pipe = make_pipeline(model).fit(X["train"], y["train"])
        f1 = f1_score(y["validation"], pipe.predict(X["validation"]))
        print(f"{name:20s} validation F1: {f1:.4f}")
        if f1 > best[1]:
            best = (name, f1, pipe)

    name, _, pipe = best
    pred = pipe.predict(X["test"])
    metrics = {
        "model": name,
        "shortcuts_removed": strip,
        "accuracy": round(accuracy_score(y["test"], pred), 4),
        "F1": round(f1_score(y["test"], pred), 4),
        "confusion_matrix [[TN, FP], [FN, TP]] (positive = real)":
            confusion_matrix(y["test"], pred).tolist(),
        "top_words": top_words(pipe, 15),
    }
    print(f"\nBest: {name}")
    print(classification_report(y["test"], pred, target_names=["fake", "real"], digits=4))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / f"model_{tag}.joblib")
    (MODELS_DIR / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model_{tag}.joblib and metrics_{tag}.json to {MODELS_DIR}")


if __name__ == "__main__":
    main()

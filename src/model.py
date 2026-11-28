"""Model definitions and helpers shared by training and the app."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42


def make_vectorizer() -> TfidfVectorizer:
    # Unigrams + bigrams, ignore very rare and very common words,
    # sublinear tf so long articles don't dominate.
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                           max_features=100_000, sublinear_tf=True,
                           stop_words="english")


def candidate_models() -> dict:
    return {
        "naive bayes": MultinomialNB(alpha=0.1),
        "logistic regression": LogisticRegression(C=4, max_iter=2000),
        "linear svm": LinearSVC(C=0.5, random_state=SEED),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([("tfidf", make_vectorizer()), ("model", model)])


def real_probability(pipe: Pipeline, texts: list[str]) -> np.ndarray:
    """P(real) for each text. LinearSVC has no predict_proba, so we squash
    its decision score with a sigmoid (a rough confidence, not calibrated)."""
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(texts)[:, 1]
        except AttributeError:
            pass
    return 1 / (1 + np.exp(-pipe.decision_function(texts)))


def word_weights(pipe: Pipeline) -> np.ndarray:
    """One weight per vocabulary term: positive pushes towards 'real',
    negative towards 'fake'. Works for all three model types."""
    model = pipe.named_steps["model"]
    if hasattr(model, "coef_"):
        return model.coef_[0]
    return model.feature_log_prob_[1] - model.feature_log_prob_[0]  # naive bayes


def explain(pipe: Pipeline, text: str, top: int = 8):
    """Words in this text that pushed the prediction most each way."""
    vec = pipe.named_steps["tfidf"]
    x = vec.transform([text]).tocoo()
    contrib = x.data * word_weights(pipe)[x.col]
    terms = vec.get_feature_names_out()[x.col]
    order = np.argsort(contrib)
    fake = [(terms[i], contrib[i]) for i in order[:top] if contrib[i] < 0]
    real = [(terms[i], contrib[i]) for i in order[::-1][:top] if contrib[i] > 0]
    return fake, real


def top_words(pipe: Pipeline, n: int = 20):
    terms = pipe.named_steps["tfidf"].get_feature_names_out()
    w = word_weights(pipe)
    order = np.argsort(w)
    return {"fake": terms[order[:n]].tolist(), "real": terms[order[::-1][:n]].tolist()}

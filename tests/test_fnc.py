from src.clean import clean, remove_shortcuts
from src.model import candidate_models, explain, make_pipeline, real_probability

REAL = [
    "The central bank raised interest rates by a quarter point on Wednesday, "
    "citing steady growth in employment and inflation near its target.",
    "Lawmakers approved the budget bill after months of negotiation, "
    "sending it to the president, who is expected to sign it this week.",
] * 10
FAKE = [
    "SHOCKING!!! You won't believe what this celebrity said about the "
    "election, the truth they don't want you to know is finally out!",
    "BREAKING: Secret documents prove the government is hiding the cure, "
    "share this before they delete it, wake up people!",
] * 10


def test_reuters_dateline_removed():
    out = remove_shortcuts("WASHINGTON (Reuters) - The Senate voted on Tuesday.")
    assert "reuters" not in out.lower()
    assert "Senate voted" in out


def test_image_credit_and_links_removed():
    out = clean("Big news today. pic.twitter.com/abc123 Featured image via Getty")
    assert "twitter" not in out and "getty" not in out and "featured" not in out


def test_clean_keeps_letters_only():
    assert clean("Hello, World! 2024", strip_shortcuts=False) == "hello world"


def test_all_models_train_predict_and_explain():
    X = [clean(t) for t in REAL + FAKE]
    y = [1] * len(REAL) + [0] * len(FAKE)
    for name, model in candidate_models().items():
        pipe = make_pipeline(model)
        pipe.named_steps["tfidf"].set_params(min_df=1, max_df=1.0)
        pipe.fit(X, y)
        p = real_probability(pipe, [X[0], X[-1]])
        assert p[0] > p[1], name
        fake, real = explain(pipe, X[-1])
        assert fake, name

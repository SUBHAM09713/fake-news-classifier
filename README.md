# 📰 Fake News Classifier

[![tests](https://github.com/SUBHAM09713/fake-news-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/fake-news-classifier/actions/workflows/tests.yml)

> **Highlights**
> - **97.3% accuracy** (F1 0.975) on 8,000+ held-out articles with TF-IDF + Linear SVM
> - Found and removed **data leakage** (Reuters datelines, image credits), then showed the model *still* relies on source style, with evidence from the learned word weights
> - Streamlit app that explains **which words** drove each prediction
>
> **Tech:** Python · NLP · TF-IDF · scikit-learn · Streamlit · pytest

Classifies a news article as **fake** or **real** using TF-IDF features and linear models, and shows **which words** pushed the prediction each way. Includes a Streamlit app where you can paste any article.

Built with Python, scikit-learn and Streamlit on the [GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news) dataset (~45k English articles, mostly US politics, 2016–2017).

![Demo: a made-up sensational article flagged as fake, with the words behind the decision](assets/demo.jpg)

*A made-up clickbait-style article: flagged as fake (93%), with the words that pushed each way.*

## What's interesting about this project: data leakage

In this dataset, almost all real articles come from **Reuters** and start with a dateline like `WASHINGTON (Reuters) - ...`, while many fake ones end with `Featured image via ...` or contain `pic.twitter.com` links. A model can score close to 100% just by spotting these markers, without understanding the news at all. It would then fail on any article from a different source.

So I train **two versions**:

| Version | What it sees |
|---|---|
| **With shortcuts** | Raw text, including source markers |
| **Clean** (used in the app) | Text with datelines, "Reuters", image credits, links and @handles removed |

The gap between the two scores shows how much of the "accuracy" was really just the model recognising the source.

## Results

Held-out test set (8,117 articles):

| Version | Best model | Accuracy | F1 |
|---|---|---|---|
| With shortcuts | Linear SVM | 97.9% | 0.981 |
| Clean | Linear SVM | 97.3% | 0.975 |

**Top words the models rely on:**

| | Pushes towards **fake** | Pushes towards **real** |
|---|---|---|
| With shortcuts | video, read, *featured image*, *getty*, breaking, watch | *reuters*, *washington reuters*, said, nov, wednesday |
| Clean | video, read, gop, breaking, watch, didn | said, wednesday, tuesday, thursday, said statement, didnt |

### What the results show

- The leaky model's top words prove the leakage: *reuters* and *featured image / getty* are among its strongest signals.
- Removing those markers only drops accuracy from 97.9% to 97.3%, but that's **not** because the model is now reading the content. It found **other shortcuts**:
  - **Reuters house style:** real articles say *"said"* and name the weekday (*"on Wednesday"*); fake ones use *"watch"*, *"breaking"*, *"video"*.
  - **A formatting artefact:** in fake articles "didn't" becomes `didn` + `t`, but in real ones the apostrophe was already stripped in the source data (`didnt`, `hillarys`, `trumps`). The model partly learns punctuation habits.
- **Lesson:** ~97% here mostly measures "does this look like Reuters?", not "is this true?". A real-world fake-news detector needs training data from many sources, and testing on a different dataset.

Models compared: Multinomial Naive Bayes, Logistic Regression, Linear SVM. The best one is chosen on the **validation** split, and the **test** split is used only once at the end.

## Project structure

```
├── app.py                 # Streamlit app with word-level explanations
├── notebooks/01_eda.ipynb # class balance, lengths, leakage markers, word clouds
├── src/
│   ├── data.py            # load dataset from Hugging Face
│   ├── clean.py           # text cleaning + shortcut removal
│   ├── model.py           # TF-IDF pipeline, models, explanations
│   └── train.py           # model comparison, evaluation, saving
├── tests/                 # pytest checks
└── models/                # trained models + metrics
```

## Run it yourself

```bash
git clone https://github.com/SUBHAM09713/fake-news-classifier.git
cd fake-news-classifier
python -m venv .venv && .venv\Scripts\activate     # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.data                    # download + show split sizes
python -m src.train                   # clean model (used by the app)
python -m src.train --keep-shortcuts  # leaky model, for comparison
streamlit run app.py
pytest
```

No laptop setup? Everything also runs in Google Colab.

## How it works

1. **Text** = title + article body, lower-cased, letters only. Shortcut markers removed (see `src/clean.py`).
2. **TF-IDF** turns each article into a vector of word and two-word-phrase weights (100k features, English stop words removed).
3. **Linear models** learn one weight per term: positive means "real", negative means "fake".
4. **Explanation:** for a given article, each term's contribution is `tf-idf value × weight`. The app shows the biggest ones each way.

## Limitations

- The model learns **writing style and topic**, not truth. It can't fact-check.
- Training data is 2016–2017 US political news, so it will be unreliable on other countries, topics or years.
- Even after cleaning, some source style (e.g. Reuters' neutral wording) remains, so real-world accuracy will be lower than the test score.

## Next steps

- [ ] Normalise apostrophes (`didn't` / `didnt`) and drop weekday names to remove the remaining shortcuts, then re-measure
- [ ] Fine-tune DistilBERT on Colab and compare with TF-IDF
- [ ] Test on a different dataset (e.g. LIAR) to measure how well it generalises
- [ ] Deploy on Streamlit Community Cloud

## Author

**Subham**, B.Tech CSE (AI & ML), KL University, Vijayawada · [GitHub](https://github.com/SUBHAM09713)

"""TF-IDF + logistic regression baselines (word and character n-grams).

Note on the word tokenizer: sklearn's default token_pattern uses \\w, and in
Python's re module \\w does NOT match Devanagari/Tamil vowel signs (they are
category Mn/Mc). The default pattern therefore cuts words like "दिल्ली" into
pieces. We split on whitespace and strip punctuation instead.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# ascii punctuation + danda (।॥) + common unicode quotes/dashes
_PUNCT = re.compile(r"[!-/:-@\[-`{-~।॥‘’“”–—…]+")


def whitespace_tokens(text):
    return [t for t in _PUNCT.sub(" ", text).split() if t]


def make_tfidf(kind, C=10.0, seed=0):
    if kind == "word":
        vec = TfidfVectorizer(
            tokenizer=whitespace_tokens, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), sublinear_tf=True, min_df=1,
        )
    elif kind == "char":
        vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), lowercase=False,
            sublinear_tf=True, min_df=1, max_features=300_000,
        )
    else:
        raise ValueError(f"kind must be 'word' or 'char', got {kind!r}")
    clf = LogisticRegression(C=C, max_iter=3000, random_state=seed)
    return make_pipeline(vec, clf)

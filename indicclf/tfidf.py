import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# sklearn's default token_pattern is (?u)\b\w\w+\b, and in python's re \w
# doesn't match the vowel signs (matras) of devanagari / tamil, they are
# unicode category Mn/Mc. so "चलने" becomes "चलन" and so on.
# split on whitespace + strip punctuation instead
_PUNCT = re.compile(r"[!-/:-@\[-`{-~।॥‘’“”–—…]+")


def whitespace_tokens(text):
    return [t for t in _PUNCT.sub(" ", text).split() if t]


def make_tfidf(kind, C=10.0):
    if kind == "word":
        vec = TfidfVectorizer(tokenizer=whitespace_tokens, token_pattern=None, lowercase=False,
                              ngram_range=(1, 2), sublinear_tf=True)
    else:
        # char_wb = char ngrams inside word boundaries, no tokenizer problems
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False,
                              sublinear_tf=True, max_features=300_000)
    return make_pipeline(vec, LogisticRegression(C=C, max_iter=3000))

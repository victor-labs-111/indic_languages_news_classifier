import re

from sklearn.feature_extraction.text import TfidfVectorizer

# sklearn's default token_pattern is (?u)\b\w\w+\b, and in python's re \w
# doesn't match the vowel signs (matras) of devanagari / tamil, they are
# unicode category Mn/Mc. so "चलने" becomes "चलन" and so on.
# split on whitespace + strip punctuation instead
_PUNCT = re.compile(r"[!-/:-@\[-`{-~।॥‘’“”–—…]+")


def whitespace_tokens(text):
    return [t for t in _PUNCT.sub(" ", text).split() if t]


def word_vectorizer():
    return TfidfVectorizer(tokenizer=whitespace_tokens, token_pattern=None, lowercase=False, sublinear_tf=True)

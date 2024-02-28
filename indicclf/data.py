import re
import unicodedata

import pandas as pd

DATA_DIR = "data/indic_glue"

CONFIGS = {"hi": "bbca.hi", "ta": "inltkh.ta"}

# inltkh labels are ints into this list (from the dataset card)
INLTKH_NAMES = ["entertainment", "business", "tech", "sports", "state",
                "spirituality", "tamil-cinema", "positive", "negative", "neutral"]


def normalise(text):
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def load_split(lang, split):
    df = pd.read_parquet(f"{DATA_DIR}/{CONFIGS[lang]}/{split}-00000-of-00001.parquet")
    if lang == "ta":
        df["label"] = df["label"].map(lambda i: INLTKH_NAMES[i])
    df["text"] = df["text"].map(normalise)
    return df


def training_pool(lang):
    """train split without texts that are also in test, and without repeats.
    test stays as it is"""
    train = load_split(lang, "train")
    test = load_split(lang, "test")
    in_test = train.text.isin(set(test.text))
    repeated = train.text.duplicated(keep="first")
    print(f"{lang}: {in_test.sum()} train rows also in test, {(repeated & ~in_test).sum()} repeats dropped")
    return train[~in_test & ~repeated].reset_index(drop=True)

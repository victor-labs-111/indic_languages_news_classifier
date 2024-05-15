"""Loading IndicGLUE news classification data (Hindi bbca.hi, Tamil inltkh.ta).

Files come from the Hugging Face copy of IndicGLUE, pinned to one revision
(see scripts/download_data.py). Every row gets a stable id like
"hi-train-00042" (language, official split, row number in the parquet file)
so samples can be written down and compared later.
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/indic_glue")

CONFIGS = {"hi": "bbca.hi", "ta": "inltkh.ta"}

# inltkh.* stores labels as ints into this shared 10-name list (from the
# dataset card). Tamil only uses 1, 5 and 6.
INLTKH_NAMES = [
    "entertainment", "business", "tech", "sports", "state",
    "spirituality", "tamil-cinema", "positive", "negative", "neutral",
]


def normalise(text):
    """NFC + collapse whitespace. Used for duplicate checks and as model input."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def splits_for(lang):
    return ["train", "test"] if lang == "hi" else ["train", "validation", "test"]


def load_split(lang, split, data_dir=DATA_DIR):
    if lang not in CONFIGS:
        raise ValueError(f"unknown language {lang!r}, expected one of {list(CONFIGS)}")
    if split not in splits_for(lang):
        raise ValueError(f"{lang} has no {split!r} split (has {splits_for(lang)})")
    path = Path(data_dir) / CONFIGS[lang] / f"{split}-00000-of-00001.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing, run scripts/download_data.py first")
    df = pd.read_parquet(path)
    if df["label"].dtype.kind in "iu":
        df["label"] = df["label"].map(lambda i: INLTKH_NAMES[i])
    df = df.reset_index(drop=True)
    df.insert(0, "id", [f"{lang}-{split}-{i:05d}" for i in range(len(df))])
    df["text"] = df["text"].map(normalise)
    df["lang"] = lang
    return df[["id", "lang", "text", "label"]]


def training_pool(lang, data_dir=DATA_DIR):
    """Official train split minus (a) rows whose text also appears in the test
    split and (b) repeated texts inside train (first occurrence kept).
    Test sets are never changed. Returns (pool, audit dict)."""
    train = load_split(lang, "train", data_dir)
    test = load_split(lang, "test", data_dir)
    in_test = train["text"].isin(set(test["text"]))
    repeated = train["text"].duplicated(keep="first")
    audit = {
        "lang": lang,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_rows_also_in_test": int(in_test.sum()),
        "train_repeated_rows_dropped": int((repeated & ~in_test).sum()),
        "test_repeated_rows": int(test["text"].duplicated().sum()),
    }
    if "validation" in splits_for(lang):
        val = load_split(lang, "validation", data_dir)
        audit["validation_rows_also_in_test"] = int(val["text"].isin(set(test["text"])).sum())
        audit["train_rows_also_in_validation"] = int(train["text"].isin(set(val["text"])).sum())
    pool = train[~in_test & ~repeated].reset_index(drop=True)
    audit["pool_rows"] = len(pool)
    return pool, audit

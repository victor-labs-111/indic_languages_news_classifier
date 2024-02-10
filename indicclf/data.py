import pandas as pd

DATA_DIR = "data/indic_glue"

CONFIGS = {"hi": "bbca.hi", "ta": "inltkh.ta"}

# inltkh labels are ints into this list (from the dataset card)
INLTKH_NAMES = ["entertainment", "business", "tech", "sports", "state",
                "spirituality", "tamil-cinema", "positive", "negative", "neutral"]


def load_split(lang, split):
    df = pd.read_parquet(f"{DATA_DIR}/{CONFIGS[lang]}/{split}-00000-of-00001.parquet")
    if lang == "ta":
        df["label"] = df["label"].map(lambda i: INLTKH_NAMES[i])
    return df

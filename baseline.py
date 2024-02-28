import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from indicclf.data import load_split, training_pool
from indicclf.sampling import sample_budget
from indicclf.tfidf import make_tfidf

BUDGETS = [100, 400, 1600, "full"]
SEEDS = [0, 1, 2]

rows = []
for lang in ["hi", "ta"]:
    train = training_pool(lang)
    test = load_split(lang, "test")
    for budget in BUDGETS:
        n = len(train) if budget == "full" else budget
        for seed in SEEDS if budget != "full" else [0]:
            sub = sample_budget(train, n, seed=seed)
            for kind in ["word", "char"]:
                t = time.time()
                model = make_tfidf(kind).fit(sub.text, sub.label)
                pred = model.predict(test.text)
                f1 = f1_score(test.label, pred, average="macro")
                rows.append({"lang": lang, "model": f"tfidf-{kind}", "budget": budget, "seed": seed,
                             "macro_f1": f1, "seconds": time.time() - t})
                print(rows[-1])

Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/baseline.csv", index=False)

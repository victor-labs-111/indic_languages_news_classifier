import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from indicclf.runs import BUDGETS, LANGS, seeds_for, test_frame, train_frame
from indicclf.sampling import ids_digest
from indicclf.tfidf import make_tfidf

# samples come from results/samples/ (python make_samples.py) so that every
# model trains on exactly the same ids

rows = []
for lang in LANGS:
    test = test_frame(lang)
    for budget in BUDGETS:
        for seed in seeds_for(budget):
            train, ids = train_frame(lang, budget, seed)
            for kind in ["word", "char"]:
                t = time.time()
                model = make_tfidf(kind).fit(train.text, train.label)
                pred = model.predict(test.text)
                f1 = f1_score(test.label, pred, average="macro")
                rows.append({"lang": lang, "model": f"tfidf-{kind}", "budget": budget, "seed": seed,
                             "ids": ids_digest(ids), "macro_f1": f1, "seconds": time.time() - t})
                print(rows[-1])

Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/baseline.csv", index=False)

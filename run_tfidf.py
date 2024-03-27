"""TF-IDF baselines for every language x budget x seed.

    python run_tfidf.py
"""
import time

from indicclf.runs import BUDGETS, LANGS, record, seeds_for, test_frame, train_frame
from indicclf.tfidf import make_tfidf

KINDS = ["word", "char"]


def mono():
    for lang in LANGS:
        test = test_frame(lang)
        for budget in BUDGETS:
            for seed in seeds_for(budget):
                train, ids = train_frame(lang, budget, seed)
                for kind in KINDS:
                    t0 = time.time()
                    model = make_tfidf(kind, seed=seed).fit(train["text"], train["label"])
                    t1 = time.time()
                    preds = list(model.predict(test["text"]))
                    rec = record(
                        f"tfidf-{kind}_mono_{lang}_b{budget}_s{seed}", f"tfidf-{kind}", "mono", lang, budget, seed,
                        ids, test, preds, lang,
                        extra={"train_seconds": round(t1 - t0, 2), "predict_seconds": round(time.time() - t1, 2)},
                    )
                    print(f"{rec['run']:32s} macroF1={rec['macro_f1']:.3f}")


if __name__ == "__main__":
    mono()

"""TF-IDF baselines for every language x budget x seed, plus the Hindi -> Tamil
transfer check on the two common classes.

    python run_tfidf.py
"""
import time

from indicclf.labels import common_subset
from indicclf.runs import BUDGETS, LANGS, record, seeds_for, test_frame, train_frame
from indicclf.sampling import sample_ids
from indicclf.data import training_pool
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


def transfer(src="hi", tgt="ta"):
    """train on src common classes, test on tgt common classes. In-language
    reference: tgt model trained on the same number of tgt examples."""
    src_pool = common_subset(training_pool(src)[0], src)
    tgt_pool = common_subset(training_pool(tgt)[0], tgt)
    tgt_test = common_subset(test_frame(tgt), tgt)
    n = len(src_pool)
    for kind in KINDS:
        model = make_tfidf(kind).fit(src_pool["text"], src_pool["common"])
        preds = list(model.predict(tgt_test["text"]))
        rec = record(f"tfidf-{kind}_transfer_{src}-{tgt}_s0", f"tfidf-{kind}", "transfer", src, n, 0,
                     list(src_pool["id"]), tgt_test, preds, tgt, label_col="common")
        print(f"{rec['run']:32s} macroF1={rec['macro_f1']:.3f}")
        for seed in [0, 1, 2]:
            tgt_pool_c = tgt_pool.rename(columns={"label": "native", "common": "label"})
            ids = sample_ids(tgt_pool_c, n, seed, tgt)
            tr = tgt_pool_c.set_index("id").loc[ids]
            model = make_tfidf(kind, seed=seed).fit(tr["text"], tr["label"])
            preds = list(model.predict(tgt_test["text"]))
            rec = record(f"tfidf-{kind}_inlang_{tgt}-{tgt}_s{seed}", f"tfidf-{kind}", "inlang-common", tgt, n, seed,
                         ids, tgt_test, preds, tgt, label_col="common")
            print(f"{rec['run']:32s} macroF1={rec['macro_f1']:.3f}")


if __name__ == "__main__":
    mono()
    transfer()

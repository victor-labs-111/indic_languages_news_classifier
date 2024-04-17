"""Fine-tune multilingual BERT.

    python run_bert.py mono --lang hi --budget 100 --seed 0
    python run_bert.py joint --budget 100 --seed 0        # hi + ta samples together
    python run_bert.py transfer --seed 0                  # hi common classes -> ta, plus ta reference

CPU only, ~3 s per step for Hindi (128 tokens), see README for timings.
"""
import argparse

import torch

from indicclf.bert import MAX_LEN, BertClassifier, truncation_stats
from indicclf.data import training_pool
from indicclf.labels import common_subset
from indicclf.runs import record, test_frame, train_frame
from indicclf.sampling import sample_ids

torch.set_num_threads(max(1, torch.get_num_threads()))


def _budget(b):
    return b if b == "full" else int(b)


def mono(lang, budget, seed):
    train, ids = train_frame(lang, budget, seed)
    test = test_frame(lang)
    labels = sorted(train["label"].unique())
    clf = BertClassifier(labels, seed=seed).fit(train["text"], train["label"], [lang] * len(train))
    preds = clf.predict(list(test["text"]), lang)
    extra = {**clf.train_info, "predict_seconds": clf.predict_seconds,
             "truncation_test": truncation_stats(clf.tokenizer, test["text"], MAX_LEN[lang]),
             "labels_seen_in_training": labels}
    rec = record(f"mbert_mono_{lang}_b{budget}_s{seed}", "mbert", "mono", lang, budget, seed, ids, test, preds, lang, extra)
    print(f"{rec['run']} macroF1={rec['macro_f1']:.3f} ({clf.train_info['train_seconds']}s)")


def joint(budget, seed):
    frames, all_ids = [], {}
    for lang in ["hi", "ta"]:
        df, ids = train_frame(lang, budget, seed)
        df["label"] = lang + ":" + df["label"]
        frames.append(df)
        all_ids[lang] = ids
    import pandas as pd

    train = pd.concat(frames, ignore_index=True)
    labels = sorted(train["label"].unique())
    clf = BertClassifier(labels, seed=seed).fit(train["text"], train["label"], train["lang"])
    for lang in ["hi", "ta"]:
        test = test_frame(lang)
        allowed = [l for l in labels if l.startswith(lang + ":")]
        preds = [p.split(":", 1)[1] for p in clf.predict(list(test["text"]), lang, allowed=allowed)]
        extra = {**clf.train_info, "predict_seconds": clf.predict_seconds,
                 "joint_train_ids_digest_other": {k: len(v) for k, v in all_ids.items()}}
        rec = record(f"mbert_joint_{lang}_b{budget}_s{seed}", "mbert", "joint", "hi+ta", budget, seed,
                     all_ids[lang], test, preds, lang, extra)
        print(f"{rec['run']} macroF1={rec['macro_f1']:.3f}")


def transfer(seed, src="hi", tgt="ta"):
    src_pool = common_subset(training_pool(src)[0], src)
    tgt_pool = common_subset(training_pool(tgt)[0], tgt)
    tgt_test = common_subset(test_frame(tgt), tgt)
    n = len(src_pool)
    labels = sorted(src_pool["common"].unique())

    clf = BertClassifier(labels, seed=seed).fit(src_pool["text"], src_pool["common"], [src] * n)
    preds = clf.predict(list(tgt_test["text"]), tgt)
    rec = record(f"mbert_transfer_{src}-{tgt}_s{seed}", "mbert", "transfer", src, n, seed, list(src_pool["id"]),
                 tgt_test, preds, tgt, {**clf.train_info, "predict_seconds": clf.predict_seconds}, label_col="common")
    print(f"{rec['run']} macroF1={rec['macro_f1']:.3f}")

    # same-size in-language reference, same sampling as run_tfidf.py
    tgt_c = tgt_pool.rename(columns={"label": "native", "common": "label"})
    ids = sample_ids(tgt_c, n, seed, tgt)
    tr = tgt_c.set_index("id").loc[ids]
    clf = BertClassifier(labels, seed=seed).fit(tr["text"], tr["label"], [tgt] * n)
    preds = clf.predict(list(tgt_test["text"]), tgt)
    rec = record(f"mbert_inlang_{tgt}-{tgt}_s{seed}", "mbert", "inlang-common", tgt, n, seed, ids,
                 tgt_test, preds, tgt, {**clf.train_info, "predict_seconds": clf.predict_seconds}, label_col="common")
    print(f"{rec['run']} macroF1={rec['macro_f1']:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["mono", "joint", "transfer"])
    p.add_argument("--lang", choices=["hi", "ta"])
    p.add_argument("--budget", default="100")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "mono":
        if not a.lang:
            p.error("mono needs --lang")
        mono(a.lang, _budget(a.budget), a.seed)
    elif a.mode == "joint":
        joint(_budget(a.budget), a.seed)
    else:
        transfer(a.seed)

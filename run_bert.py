"""Fine-tune multilingual BERT.

    python run_bert.py mono --lang hi --budget 100 --seed 0

CPU only, ~3 s per step for Hindi (128 tokens), see README for timings.
"""
import argparse

import torch

from indicclf.bert import MAX_LEN, BertClassifier, truncation_stats
from indicclf.runs import record, test_frame, train_frame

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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["mono"])
    p.add_argument("--lang", choices=["hi", "ta"])
    p.add_argument("--budget", default="100")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "mono":
        if not a.lang:
            p.error("mono needs --lang")
        mono(a.lang, _budget(a.budget), a.seed)

import sys

from sklearn.metrics import f1_score

from indicclf.bert import BertClassifier, truncation_stats
from indicclf.runs import test_frame, train_frame

lang, budget, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
train, ids = train_frame(lang, budget, seed)
test = test_frame(lang)

clf = BertClassifier(sorted(train.label.unique()), seed=seed).fit(train.text, train.label, [lang] * len(train))
print(clf.train_info)
print(truncation_stats(clf.tokenizer, test.text, 128 if lang == "hi" else 64))
pred = clf.predict(list(test.text), lang)
print(lang, budget, seed, "macro f1", f1_score(test.label, pred, average="macro"))

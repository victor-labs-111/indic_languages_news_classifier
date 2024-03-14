import sys

from sklearn.metrics import f1_score

from indicclf.bert import BertClassifier, truncation_stats
from indicclf.runs import test_frame, train_frame

lang, budget, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
train, ids = train_frame(lang, budget, seed)
test = test_frame(lang)

clf = BertClassifier(sorted(train.label.unique()), lang).fit(train.text, train.label)
print(truncation_stats(clf.tokenizer, test.text, clf.max_len))
pred = clf.predict(test.text)
print(lang, budget, seed, "macro f1", f1_score(test.label, pred, average="macro"))

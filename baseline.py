from sklearn.metrics import accuracy_score, f1_score

from indicclf.data import load_split
from indicclf.tfidf import make_tfidf

for lang in ["hi", "ta"]:
    train = load_split(lang, "train")
    test = load_split(lang, "test")
    for kind in ["word", "char"]:
        model = make_tfidf(kind).fit(train.text, train.label)
        pred = model.predict(test.text)
        print(lang, kind, "acc %.3f  macro f1 %.3f" % (accuracy_score(test.label, pred),
                                                     f1_score(test.label, pred, average="macro")))

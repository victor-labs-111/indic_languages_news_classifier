from sklearn.metrics import f1_score

from indicclf.data import load_split
from indicclf.sampling import sample_budget
from indicclf.tfidf import make_tfidf

BUDGETS = [100, 400]

for lang in ["hi", "ta"]:
    train = load_split(lang, "train")
    test = load_split(lang, "test")
    for budget in BUDGETS:
        sub = sample_budget(train, budget, seed=0)
        print(lang, budget, "classes in sample:", sub.label.nunique(), "/", train.label.nunique())
        for kind in ["word", "char"]:
            model = make_tfidf(kind).fit(sub.text, sub.label)
            pred = model.predict(test.text)
            print("   ", kind, "macro f1 %.3f" % f1_score(test.label, pred, average="macro"))

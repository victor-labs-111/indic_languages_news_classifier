from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from indicclf.data import load_split

for lang in ["hi", "ta"]:
    train = load_split(lang, "train")
    test = load_split(lang, "test")

    vec = TfidfVectorizer(sublinear_tf=True)
    X_tr = vec.fit_transform(train.text)
    X_te = vec.transform(test.text)
    print(lang, "vocab", len(vec.vocabulary_))
    # hindi vocab is tiny (7k for 3.5k long articles??) and tokens look cut up
    print(vec.build_analyzer()(train.text.iloc[0])[:15])

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, train.label)
    pred = clf.predict(X_te)

    print(lang, "acc", accuracy_score(test.label, pred))
    print(lang, "macro f1", f1_score(test.label, pred, average="macro"))

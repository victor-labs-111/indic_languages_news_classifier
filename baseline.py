from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from indicclf.data import load_split

train = load_split("hi", "train")
test = load_split("hi", "test")

vec = TfidfVectorizer(sublinear_tf=True)
X_tr = vec.fit_transform(train.text)
X_te = vec.transform(test.text)
print("vocab", len(vec.vocabulary_))

clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr, train.label)
pred = clf.predict(X_te)

print("acc", accuracy_score(test.label, pred))
print("macro f1", f1_score(test.label, pred, average="macro"))
# print(classification_report(test.label, pred))

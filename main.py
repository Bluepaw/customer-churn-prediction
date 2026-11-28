import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
rng = np.random.default_rng(42)
X = rng.integers(1, 60, size=(200, 1))
y = (X[:, 0] + rng.normal(0, 10, 200) < 25).astype(int)
a,b,c,d = train_test_split(X,y,random_state=42,stratify=y)
model = LogisticRegression().fit(a,c)
print(classification_report(d,model.predict(b)))
# TODO: inspect the confusion matrix and explain recall.

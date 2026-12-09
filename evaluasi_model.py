"""Evaluasi Agen 2 (Random Forest) dengan 5-fold CV pada data unik."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

df = pd.read_csv("maternal_health_risk.csv", encoding="utf-8-sig").drop_duplicates()
X, y = df.drop(columns="RiskLevel"), df["RiskLevel"]
print(y.value_counts().to_string())
pred = cross_val_predict(RandomForestClassifier(n_estimators=200, random_state=42), X, y,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
urut = ["low risk", "mid risk", "high risk"]
print(classification_report(y, pred, labels=urut, digits=3))
print(confusion_matrix(y, pred, labels=urut))

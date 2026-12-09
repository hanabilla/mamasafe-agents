import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

df = pd.read_csv("maternal_health_risk.csv", encoding="utf-8-sig")
print("baris:", len(df), "duplikat:", df.duplicated().sum())
df = df.drop_duplicates()            # wajib: duplikat membuat akurasi "bocor"
X, y = df.drop(columns="RiskLevel"), df["RiskLevel"]

model = RandomForestClassifier(n_estimators=200, random_state=42)
lipatan = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
skor = cross_val_score(model, X, y, cv=lipatan)
print("unik:", len(df), "akurasi 5-fold:", round(skor.mean(), 3))

model.fit(X, y)
joblib.dump(model, "model.pkl")

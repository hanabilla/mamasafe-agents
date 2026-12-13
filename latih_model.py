import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def muat_data():
    df = pd.read_csv("maternal_health_risk.csv", encoding="utf-8-sig")
    print("baris:", len(df), "duplikat:", df.duplicated().sum())
    df = df.drop_duplicates()            # wajib: duplikat membuat akurasi "bocor"
    return df.drop(columns="RiskLevel"), df["RiskLevel"]


def buat_model(seed=42):
    # daun minimal 8 data = pohon tidak menghafal; balanced = kelas kecil (sedang, tinggi) tidak diabaikan
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=8, class_weight="balanced", random_state=seed)


if __name__ == "__main__":
    X, y = muat_data()
    lipatan = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    skor = cross_val_score(buat_model(), X, y, cv=lipatan)
    print("unik:", len(X), "akurasi 5-fold:", round(skor.mean(), 3))
    joblib.dump(buat_model().fit(X, y), "model.pkl")

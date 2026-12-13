"""Evaluasi Agen 2: bandingkan model, lalu pilih ambang ragu. Semua angka dari data uji (5-fold CV diulang 4 kali)."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from latih_model import buat_model, muat_data

URUT = ["low risk", "mid risk", "high risk"]
SEED = range(42, 46)
X, y = muat_data()
print("baris dengan angka sama tetapi label berbeda:", X.duplicated(keep=False).sum(), "dari", len(X))


def lipatan(seed):
    return StratifiedKFold(5, shuffle=True, random_state=seed)


MODEL = {
    "Tebak mayoritas": lambda s: DummyClassifier(),
    "Logistic Regression": lambda s: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
    "SVM": lambda s: make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
    "RF versi progres": lambda s: RandomForestClassifier(200, random_state=s),
    "RF final": buat_model,
}
print(f"\n{'Model':<21}{'Akurasi':>8}{'F1 macro':>10}{'Rec.rendah':>12}{'Rec.sedang':>12}{'Rec.tinggi':>12}")
for nama, buat in MODEL.items():
    skor = []
    for s in SEED:
        tebak = cross_val_predict(buat(s), X, y, cv=lipatan(s))
        skor.append([(tebak == y).mean(), f1_score(y, tebak, average="macro"),
                     *recall_score(y, tebak, labels=URUT, average=None)])
    a = np.mean(skor, axis=0)
    print(f"{nama:<21}{a[0]:>8.3f}{a[1]:>10.3f}{a[2]:>12.3f}{a[3]:>12.3f}{a[4]:>12.3f}")

# Tiap pengulangan dihitung sendiri lalu dirata-rata, supaya keyakinannya setara dengan satu model yang dipakai sistem
kelas, asli = np.unique(y), y.to_numpy()
peluang = [cross_val_predict(buat_model(s), X, y, cv=lipatan(s), method="predict_proba") for s in SEED]
print("\nMatriks kebingungan RF final (baris = asli, kolom = tebakan; rendah, sedang, tinggi), seed 42")
print(confusion_matrix(asli, kelas[peluang[0].argmax(1)], labels=URUT))

print(f"\n{'Ambang':<8}{'Kasus ragu':>12}{'Akurasi otomatis':>18}{'Tinggi lolos tanpa bidan':>26}{'Total ke bidan':>16}")
for ambang in (0, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
    hasil = []
    for pel in peluang:
        tebak, yakin = kelas[pel.argmax(1)], pel.max(1) >= ambang
        lolos = (asli == "high risk") & yakin & (tebak != "high risk")
        hasil.append([(~yakin).mean(), (tebak == asli)[yakin].mean(), lolos.sum(), (~yakin | (tebak == "high risk")).mean()])
    h = np.mean(hasil, axis=0)
    print(f"{ambang:<8}{h[0]:>12.1%}{h[1]:>18.1%}{h[2]:>17.1f} dari {(asli == 'high risk').sum()}{h[3]:>16.1%}")

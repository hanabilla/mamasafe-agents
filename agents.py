import json
import re
from pathlib import Path

import joblib
import pandas as pd
from langchain_core.runnables import RunnableLambda
from langgraph.types import interrupt

from state import StateIbu

KOLOM = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
LABEL = {"low risk": "rendah", "mid risk": "sedang", "high risk": "tinggi"}
AMBANG_RAGU = 0.5  # di bawah ini diteruskan ke bidan; alasan angkanya ada di hasil_evaluasi.txt
MODEL = joblib.load(Path(__file__).with_name("model.pkl"))

def rapikan(data):
    bersih = {k: float(data[k]) for k in KOLOM}
    catatan = []
    if bersih["HeartRate"] < 40:
        catatan.append("denyut jantung < 40, kemungkinan salah ketik")
    if bersih["Age"] < 15:
        catatan.append("usia < 15 tahun, perlu dicek bidan")
    return {**bersih, "valid": not catatan, "catatan": catatan}

# Agen 1
def pemeriksa_data(s: StateIbu):
    return {"data_bersih": RunnableLambda(rapikan).invoke(s["data_mentah"])}

# Agen 2 (model AI)
def penilai_risiko(s: StateIbu):
    x = pd.DataFrame([{k: s["data_bersih"][k] for k in KOLOM}])
    peluang = MODEL.predict_proba(x)[0]
    i = peluang.argmax()
    return {"risiko": LABEL[MODEL.classes_[i]], "keyakinan": round(float(peluang[i]), 2)}

def tanya_bidan(s: StateIbu, alasan: str):
    # Mode rekap: jangan berhenti, catat saja ke antrean bidan.
    if s.get("mode_rekap"):
        return {"perlu_bidan": s.get("perlu_bidan", []) + [alasan]}
    jawaban = interrupt({"alasan": alasan, "data": s["data_bersih"],
                         "tebakan_model": s.get("risiko"), "keyakinan": s.get("keyakinan"),
                         "petunjuk": "isi tinggi, sedang, atau rendah; resume kosong berarti setuju dengan tebakan model"})
    if jawaban in ("", None, {}) and s.get("risiko"):  # sebagian versi Studio mengirim resume kosong
        return {"risiko": s["risiko"]}
    return {"risiko": baca_jawaban(jawaban)}


def baca_jawaban(jawaban):
    """Kotak resume di Studio bisa mengirim teks, teks JSON, atau JSON yang terbungkus dua kali; cukup cari label risikonya."""
    ketemu = set(re.findall(r"rendah|sedang|tinggi", json.dumps(jawaban).lower()))
    if len(ketemu) != 1:
        raise ValueError(f"jawaban bidan tidak dikenal: {jawaban!r}. Isi kotak resume dengan: tinggi, sedang, atau rendah")
    return ketemu.pop()


# Titik bidan 1 & 2: data aneh atau model ragu
def review_bidan(s: StateIbu):
    alasan = "data tidak wajar" if not s["data_bersih"]["valid"] else "model ragu"
    hasil = tanya_bidan(s, alasan)
    hasil.setdefault("risiko", s.get("risiko") or "sedang")  # mode rekap: pakai tebakan model, atau "sedang" bila data aneh
    return hasil

# Titik bidan 3: konfirmasi sebelum merujuk
def konfirmasi_rujukan(s: StateIbu):
    return tanya_bidan(s, "konfirmasi risiko tinggi sebelum rujuk")

# Agen 3a/3b/3c
def agen_rujukan(s: StateIbu):
    return {"tindakan": "rujukan ke RS + ringkasan pemeriksaan"}

def agen_jadwal_kontrol(s: StateIbu):
    return {"tindakan": "jadwal kontrol ulang lebih rapat"}

def agen_edukasi(s: StateIbu):
    return {"tindakan": "edukasi gizi dan tanda bahaya kehamilan"}

# Agen 4 (RAG + LLM) -- shortcut: teks templat, ganti dengan retriever + LLM LangChain
def penulis_pesan(s: StateIbu):
    if s["risiko"] == "tinggi" and s.get("jumlah_revisi", 0) == 0:
        pesan = "Ibu mengalami preeklampsia."  # sengaja salah untuk memperlihatkan loop revisi
    else:
        pesan = f"Ibu, hasil pemeriksaan menunjukkan perlu {s['tindakan']}. Silakan hubungi bidan bila ada keluhan."
    return {"pesan": pesan, "sumber": ["(contoh) dokumen pedoman kehamilan"]}

# Agen 5
TERLARANG = ["preeklampsia", "diagnosis", "mg", "dosis"]

def pemeriksa_keamanan(s: StateIbu):
    lolos = not any(kata in s["pesan"].lower() for kata in TERLARANG)
    return {"cek_keamanan": "lolos" if lolos else "tidak lolos",
            "jumlah_revisi": s.get("jumlah_revisi", 0) + (0 if lolos else 1)}

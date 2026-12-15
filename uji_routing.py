"""Uji Conditional Routing: tampilkan urutan agen yang dilewati tiap kasus (mode rekap = bidan tidak ditanya langsung)."""
from graph import graf_ibu

KASUS = {
    "Risiko rendah": {"Age": 25, "SystolicBP": 110, "DiastolicBP": 89, "BS": 7.01, "BodyTemp": 98, "HeartRate": 77},
    "Risiko sedang": {"Age": 20, "SystolicBP": 120, "DiastolicBP": 75, "BS": 7.01, "BodyTemp": 100, "HeartRate": 70},
    "Risiko tinggi": {"Age": 35, "SystolicBP": 140, "DiastolicBP": 90, "BS": 13, "BodyTemp": 98, "HeartRate": 70},
    "Model ragu": {"Age": 35, "SystolicBP": 120, "DiastolicBP": 80, "BS": 7.5, "BodyTemp": 98, "HeartRate": 80},
    "Data tidak wajar": {"Age": 23, "SystolicBP": 100, "DiastolicBP": 65, "BS": 7, "BodyTemp": 98, "HeartRate": 7},
}

for nama, data in KASUS.items():
    jalur, akhir = [], {}
    for langkah in graf_ibu.stream({"data_mentah": data, "mode_rekap": True}, stream_mode="updates"):
        for node, isi in langkah.items():
            jalur.append(node)
            akhir.update(isi or {})
    print(f"{nama:<17}| risiko={akhir.get('risiko')} keyakinan={akhir.get('keyakinan')} "
          f"| bidan={akhir.get('perlu_bidan', '-')} | revisi={akhir.get('jumlah_revisi')}")
    print("   jalur:", " -> ".join(jalur))

# Jawaban resume dari Studio bisa berupa teks
import json
from agents import baca_jawaban
for j in ({"risiko": "tinggi"}, '{"risiko": "tinggi"}', "tinggi", " Tinggi ", '"tinggi"', json.dumps('{"risiko": "tinggi"}'), {"resume": "tinggi"}):
    assert baca_jawaban(j) == "tinggi", j
try:
    baca_jawaban('"'); raise AssertionError("salah ketik harus ditolak")
except ValueError:
    pass
from langgraph.types import Command
from graph import graf_ibu_terminal
cfg = {"configurable": {"thread_id": "resume-kosong"}}
graf_ibu_terminal.invoke({"data_mentah": KASUS["Risiko tinggi"]}, cfg)
assert graf_ibu_terminal.invoke(Command(resume=""), cfg)["risiko"] == "tinggi"
print("jawaban bidan: dict, teks JSON, dan teks biasa diterima; resume kosong = setuju dengan model")

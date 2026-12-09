from pathlib import Path
from typing import TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents import (AMBANG_RAGU, agen_edukasi, agen_jadwal_kontrol, agen_rujukan,
                    konfirmasi_rujukan, pemeriksa_data, pemeriksa_keamanan,
                    penilai_risiko, penulis_pesan, review_bidan)
from state import StateIbu

MAKS_REVISI = 2

def cek_validasi(s):
    return "penilai_risiko" if s["data_bersih"]["valid"] else "review_bidan"

def arah_risiko(s):
    if s["keyakinan"] < AMBANG_RAGU:
        return "review_bidan"
    return {"tinggi": "konfirmasi_rujukan", "sedang": "agen_jadwal_kontrol",
            "rendah": "agen_edukasi"}[s["risiko"]]

def arah_setelah_bidan(s):
    return {"tinggi": "konfirmasi_rujukan", "sedang": "agen_jadwal_kontrol",
            "rendah": "agen_edukasi"}[s["risiko"]]

def arah_setelah_konfirmasi(s):
    # bidan bisa menurunkan risiko saat konfirmasi
    return {"tinggi": "agen_rujukan", "sedang": "agen_jadwal_kontrol",
            "rendah": "agen_edukasi"}[s["risiko"]]

def arah_keamanan(s):
    if s["cek_keamanan"] == "lolos" or s["jumlah_revisi"] >= MAKS_REVISI:
        return END
    return "penulis_pesan"  # loop revisi

g = StateGraph(StateIbu)
for nama, fungsi in [("pemeriksa_data", pemeriksa_data), ("penilai_risiko", penilai_risiko),
                     ("review_bidan", review_bidan), ("konfirmasi_rujukan", konfirmasi_rujukan),
                     ("agen_rujukan", agen_rujukan), ("agen_jadwal_kontrol", agen_jadwal_kontrol),
                     ("agen_edukasi", agen_edukasi), ("penulis_pesan", penulis_pesan),
                     ("pemeriksa_keamanan", pemeriksa_keamanan)]:
    g.add_node(nama, fungsi)

g.add_edge(START, "pemeriksa_data")
g.add_conditional_edges("pemeriksa_data", cek_validasi, ["penilai_risiko", "review_bidan"])
g.add_conditional_edges("penilai_risiko", arah_risiko,
                        ["review_bidan", "konfirmasi_rujukan", "agen_jadwal_kontrol", "agen_edukasi"])
g.add_conditional_edges("review_bidan", arah_setelah_bidan,
                        ["konfirmasi_rujukan", "agen_jadwal_kontrol", "agen_edukasi"])
g.add_conditional_edges("konfirmasi_rujukan", arah_setelah_konfirmasi,
                        ["agen_rujukan", "agen_jadwal_kontrol", "agen_edukasi"])
for t in ["agen_rujukan", "agen_jadwal_kontrol", "agen_edukasi"]:
    g.add_edge(t, "penulis_pesan")
g.add_edge("penulis_pesan", "pemeriksa_keamanan")
g.add_conditional_edges("pemeriksa_keamanan", arah_keamanan, ["penulis_pesan", END])

graf_ibu = g.compile()                                     # untuk Studio (Studio menyediakan checkpointer)
graf_ibu_terminal = g.compile(checkpointer=MemorySaver())  # untuk main.py (interrupt butuh checkpointer)

# Agen 6: graf rekap harian memanggil graf_ibu berulang kali
class StateRekap(TypedDict, total=False):
    jumlah_ibu: int
    rekap: dict
    antrean_bidan: list[dict]

def agen_pelapor(s: StateRekap):
    df = pd.read_csv(Path(__file__).with_name("maternal_health_risk.csv"), encoding="utf-8-sig")
    df = df.drop_duplicates().head(s.get("jumlah_ibu", 20))
    rekap = {"dirujuk": 0, "kontrol": 0, "edukasi": 0}
    antrean = []
    for i, baris in enumerate(df.drop(columns="RiskLevel").to_dict("records")):
        h = graf_ibu.invoke({"data_mentah": baris, "mode_rekap": True})
        if h.get("perlu_bidan"):
            antrean.append({"no": i, "alasan": h["perlu_bidan"], "risiko": h["risiko"]})
        kunci = {"tinggi": "dirujuk", "sedang": "kontrol", "rendah": "edukasi"}[h["risiko"]]
        rekap[kunci] += 1
    return {"rekap": rekap, "antrean_bidan": antrean}

r = StateGraph(StateRekap)
r.add_node("agen_pelapor", agen_pelapor)
r.add_edge(START, "agen_pelapor")
r.add_edge("agen_pelapor", END)
graf_rekap = r.compile()

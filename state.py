from typing import TypedDict

class StateIbu(TypedDict, total=False):
    data_mentah: dict      # diisi saat mulai
    data_bersih: dict      # Agen 1: data + valid + catatan
    risiko: str            # Agen 2 / bidan: rendah | sedang | tinggi
    keyakinan: float       # Agen 2: peluang kelas tertinggi (0-1)
    tindakan: str          # Agen 3a/3b/3c
    pesan: str             # Agen 4
    sumber: list[str]      # Agen 4 (RAG)
    cek_keamanan: str      # Agen 5: lolos | tidak lolos
    jumlah_revisi: int     # Agen 5
    mode_rekap: bool       # True = jalan massal, bidan tidak ditanya langsung
    perlu_bidan: list[str] # alasan kasus masuk antrean bidan (mode rekap)

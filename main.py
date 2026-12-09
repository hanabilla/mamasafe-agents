from langgraph.types import Command

from graph import graf_ibu_terminal, graf_rekap

ibu_a = {"Age": 35, "SystolicBP": 140, "DiastolicBP": 90, "BS": 13, "BodyTemp": 98, "HeartRate": 70}
ibu_b = {"Age": 23, "SystolicBP": 100, "DiastolicBP": 65, "BS": 7, "BodyTemp": 98, "HeartRate": 7}

for nama, data in [("Ibu A", ibu_a), ("Ibu B", ibu_b)]:
    cfg = {"configurable": {"thread_id": nama}}
    h = graf_ibu_terminal.invoke({"data_mentah": data}, cfg)
    while "__interrupt__" in h:                     # sistem berhenti menunggu bidan
        info = h["__interrupt__"][0].value
        print(nama, "-> bidan ditanya:", info["alasan"], "| tebakan:", info["tebakan_model"])
        jawab = "tinggi" if info["alasan"].startswith("konfirmasi") else "rendah"  # simulasi jawaban bidan
        h = graf_ibu_terminal.invoke(Command(resume={"risiko": jawab}), cfg)
    print(nama, "->", h["risiko"], h.get("keyakinan"), "|", h["tindakan"], "| revisi:", h["jumlah_revisi"], "|", h["pesan"])

rekap = graf_rekap.invoke({"jumlah_ibu": 20})
print("Rekap 20 ibu:", rekap["rekap"], "| antrean bidan:", len(rekap["antrean_bidan"]))

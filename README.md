# MamaSafe Agents

Multi-Agent System (LangGraph + LangChain) pendamping bidan untuk skrining risiko ibu hamil.
Dataset: Maternal Health Risk (UCI).

Kelompok MamaSafe Agents (IS-07-03): Nabilla Hannah Wardani (102062400056), Anata Budi Ayuni (102062400041).

## Menjalankan (Windows PowerShell)

```powershell
git clone https://github.com/hanabilla/mamasafe-agents.git
cd mamasafe-agents
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # bila ditolak: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

python latih_model.py             # latih ulang model -> model.pkl
python main.py                    # demo interrupt bidan + rekap harian
python uji_routing.py             # uji semua jalur Conditional Routing
```

macOS / Linux: aktifkan dengan `source .venv/bin/activate`.

## LangSmith Studio

```powershell
copy .env.example .env            # isi LANGSMITH_API_KEY milik sendiri
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\langgraph.exe dev --port 2025
```

Buka https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2025, lalu pilih graf `ibu` atau `rekap_harian`.

- Input graf `ibu`: `{"data_mentah": {"Age": 35, "SystolicBP": 140, "DiastolicBP": 90, "BS": 13, "BodyTemp": 98, "HeartRate": 70}}`, lalu resume dengan `{"risiko": "tinggi"}`.
- Input graf `rekap_harian`: `{"jumlah_ibu": 20}`.

# Parkinson's Voice Detection — Hybrid ML + Fuzzy Logic

> Student BTP: Parkinson’s early detection using voice.  
> Repo owner: Aastha. Handover to: Mahatvi.

## Project status (short)

- ✅ Backend: baseline ML and hybrid (ML + fuzzy) evaluation implemented (session-wise LOSO).
- ✅ Hybrid model + fuzzy rules implemented and evaluated on provided dataset.
- ✅ Streamlit demo UI implemented (connects to local API).
- ✅ Evaluation scripts and result CSVs saved under `results/`.
- ⚠️ Remaining: robust API error handling, audio→feature extraction pipeline for arbitrary WAVs, model retraining on multi-subject audio features (recommended), UI polish, and final report.

---

## Quick demo (how to run locally)

> Use PowerShell with the repository root as current working directory. Activate the virtualenv first.

```powershell
# 1) Activate your venv
.\.venv\Scripts\Activate.ps1

# 2) Start the backend API (open in a terminal you can watch)
python -m src.api.app

# 3) In a second terminal (also with venv active), run the Streamlit UI
streamlit run streamlit_app.py
```

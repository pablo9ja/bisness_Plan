# Fractal Vision

Exploratory Streamlit app for surface-crack analysis using local box-counting fractal dimension.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy

Upload `app.py` and `requirements.txt` to a GitHub repository, then deploy the repository through Streamlit Community Cloud.

## Important

This is a demonstration prototype. Fractal dimension alone cannot reliably distinguish cracks from scratches, shadows, stains, machining marks, or material texture. Validate with inspector-confirmed labels before production use.

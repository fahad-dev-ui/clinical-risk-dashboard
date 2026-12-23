# Explainable Clinical Risk Dashboard (research prototype)

An interactive dashboard that predicts risk of **type 2 diabetes** and **heart disease** from
public, de-identified data and explains each prediction in two ways:

- **Why this prediction:** SHAP values show which patient values push risk up or down.
- **What would change it:** a counterfactual search finds the smallest plausible change to
  changeable values (for example glucose, BMI, blood pressure) that brings predicted risk below
  a target. Age, sex and other fixed characteristics are never changed, and each value only
  moves in a clinically sensible direction.

> **Not for clinical use.** Small public datasets, no external validation. Counterfactuals show
> what changes the model's output, not proven clinical effects.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the public datasets from OpenML (internet needed), then a browser tab
opens at http://localhost:8501.

## Data

- Pima Indians Diabetes Database (OpenML ID 37)
- Statlog Heart Disease dataset (OpenML ID 53)

## Files

- `app.py` – the dashboard interface (Streamlit)
- `core.py` – model training, SHAP explanation and counterfactual search

## Authorship

[Describe honestly who wrote what, for example: "Initial scaffold generated with AI assistance
(Claude, Anthropic) and then modified, tested and extended by Fahad Ahmed."]

## License

MIT

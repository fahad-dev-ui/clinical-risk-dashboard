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

## Authorship and Acknowledgments

### Author and Maintainer

**Fahad Ahmed** ([@fahad-dev-ui](https://github.com/fahad-dev-ui))

This research-oriented software prototype was developed, implemented, reviewed, and tested by Fahad Ahmed, who is responsible for its technical development, publication, maintenance, and continued improvement.

The project represents an ongoing research initiative focused on advancing explainable artificial intelligence (XAI) and predictive analytics for healthcare applications, with particular emphasis on clinical decision support, model interpretability, and counterfactual explanations under clinically relevant constraints.
The counterfactual explanations use the clinexplain package by Fahad Ahmed.Fahad Ahmed then constrained skin-fold thickness to decrease only, so counterfactuals stay clinically plausible.

### Research Objectives and Future Development

This prototype provides an interactive demonstration of explainable machine learning techniques designed to support transparent and interpretable clinical decision-making.

Future research and development objectives include:

- Integration with the [clinexplain](https://github.com/fahad-dev-ui/clinexplain) Python package.
- Evaluation and validation using larger and more diverse clinical datasets.
- Enhancement of clinically constrained counterfactual explanation methods.
- Assessment of model reliability, interpretability, and generalizability.
- Usability evaluation in collaboration with healthcare professionals.

### Data and Open-Source Acknowledgments

**Datasets:** The Pima Indians Diabetes Database and Statlog Heart Disease dataset, publicly available through [OpenML](https://www.openml.org). Appropriate credit is extended to the original dataset creators and contributors.

**Open-source technologies:** This project utilizes Streamlit, scikit-learn, SHAP, pandas, and Altair. The author gratefully acknowledges the developers and contributors of these open-source libraries.

### Research Disclaimer

This software is intended exclusively for academic research, educational purposes, and technical demonstration. It has not been clinically validated and is not intended to replace professional medical judgment, diagnosis, or treatment.

### Contributions and Collaboration

Contributions, constructive feedback, research collaborations, and technical suggestions from researchers, developers, and healthcare professionals are welcome.

## License

MIT

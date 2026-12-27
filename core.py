"""Model, explanation and counterfactual logic for the clinical risk dashboard.

Research prototype only. Not for clinical use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

# Public datasets on OpenML (downloaded on first run, then cached by scikit-learn).
DATASETS = {
    "Type 2 diabetes": {
        "openml_id": 37,  # Pima Indians Diabetes
        "source": "Pima Indians Diabetes Database (OpenML 37)",
        "positive_labels": {"tested_positive", "1", "pos"},
        "immutable": ["age", "preg", "pedi"],
        # Allowed direction of change: -1 = may only decrease, +1 = may only increase.
        "direction": {"plas": -1, "pres": -1, "mass": -1,"skin": -1},
        "labels": {
            "preg": "Pregnancies",
            "plas": "Glucose (mg/dL)",
            "pres": "Diastolic BP (mmHg)",
            "skin": "Skin fold (mm)",
            "insu": "Insulin (μU/mL)",
            "mass": "BMI (kg/m²)",
            "pedi": "Diabetes pedigree",
            "age": "Age (years)",
        },
    },
    "Heart disease": {
        "openml_id": 53,  # Statlog (Heart)
        "source": "Statlog Heart Disease dataset (OpenML 53)",
        "positive_labels": {"present", "2", "1"},
        "immutable": ["age", "sex", "chest", "thal", "number_of_major_vessels"],
        "direction": {"resting_blood_pressure": -1, "serum_cholestoral": -1,
                      "maximum_heart_rate_achieved": +1, "oldpeak": -1},
        "labels": {},
    },
}


@dataclass
class TrainedModel:
    name: str
    source: str
    model: GradientBoostingClassifier
    X_train: pd.DataFrame
    features: list[str]
    labels: dict[str, str]
    immutable: list[str]
    direction: dict[str, int]
    auroc: float
    brier: float
    n_train: int
    n_test: int
    synthetic: bool = False
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    def label(self, f: str) -> str:
        return self.labels.get(f, f.replace("_", " ").capitalize())

    def predict(self, x: pd.DataFrame) -> float:
        return float(self.model.predict_proba(x[self.features])[0, 1])


def _synthetic(name: str, n: int = 800, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Fallback data if the download fails (for testing the app offline)."""
    rng = np.random.default_rng(seed)
    if name == "Type 2 diabetes":
        X = pd.DataFrame({
            "preg": rng.integers(0, 10, n), "plas": rng.normal(120, 30, n).clip(50, 200),
            "pres": rng.normal(70, 12, n).clip(40, 110), "skin": rng.normal(25, 9, n).clip(5, 60),
            "insu": rng.normal(100, 60, n).clip(10, 400), "mass": rng.normal(32, 7, n).clip(18, 55),
            "pedi": rng.gamma(2, 0.25, n).clip(0.05, 2.4), "age": rng.integers(21, 80, n),
        })
        logit = -9 + 0.035 * X.plas + 0.09 * X.mass + 0.02 * X.age + 0.8 * X.pedi
    else:
        X = pd.DataFrame({
            "age": rng.integers(29, 77, n), "sex": rng.integers(0, 2, n),
            "resting_blood_pressure": rng.normal(131, 17, n).clip(94, 200),
            "serum_cholestoral": rng.normal(245, 50, n).clip(126, 564),
            "maximum_heart_rate_achieved": rng.normal(150, 23, n).clip(71, 202),
            "oldpeak": rng.gamma(1.2, 0.9, n).clip(0, 6.2),
        })
        logit = (-4 + 0.04 * X.age + 0.9 * X.sex + 0.012 * X.resting_blood_pressure
                 + 0.004 * X.serum_cholestoral - 0.03 * X.maximum_heart_rate_achieved + 0.7 * X.oldpeak + 3)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


def load_data(name: str) -> tuple[pd.DataFrame, pd.Series, bool]:
    cfg = DATASETS[name]
    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml(data_id=cfg["openml_id"], as_frame=True, parser="auto")
        X = ds.data.apply(pd.to_numeric, errors="coerce")
        X = X.loc[:, X.notna().mean() > 0.9].fillna(X.median(numeric_only=True))
        y = ds.target.astype(str).str.strip().str.lower()
        y = y.isin({p.lower() for p in cfg["positive_labels"]}).astype(int)
        if y.nunique() < 2:
            raise ValueError("could not identify the positive class")
        return X, y, False
    except Exception:
        X, y = _synthetic(name)
        return X, y, True


def train(name: str, seed: int = 42) -> TrainedModel:
    cfg = DATASETS[name]
    X, y, synthetic = load_data(name)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       subsample=0.8, random_state=seed).fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    bounds = {c: (float(X[c].quantile(0.01)), float(X[c].quantile(0.99))) for c in X.columns}
    return TrainedModel(
        name=name, source=cfg["source"] + (" — SYNTHETIC FALLBACK" if synthetic else ""),
        model=model, X_train=Xtr, features=list(X.columns), labels=cfg["labels"],
        immutable=[f for f in cfg["immutable"] if f in X.columns],
        direction={f: d for f, d in cfg.get("direction", {}).items() if f in X.columns},
        auroc=float(roc_auc_score(yte, p)), brier=float(brier_score_loss(yte, p)),
        n_train=len(Xtr), n_test=len(Xte), synthetic=synthetic, bounds=bounds,
    )


def explain(tm: TrainedModel, x: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution to this prediction (SHAP values, log-odds scale)."""
    import shap
    explainer = shap.TreeExplainer(tm.model)
    vals = np.asarray(explainer.shap_values(x[tm.features])).reshape(-1)[: len(tm.features)]
    df = pd.DataFrame({
        "feature": [tm.label(f) for f in tm.features],
        "value": x[tm.features].iloc[0].values,
        "contribution": vals,
    })
    df["direction"] = np.where(df.contribution >= 0, "Raises risk", "Lowers risk")
    return df.reindex(df.contribution.abs().sort_values(ascending=False).index)


def counterfactual(tm: TrainedModel, x: pd.DataFrame, target: float = 0.5,
                   max_steps: int = 60, max_features: int = 3) -> tuple[pd.DataFrame, float]:
    """Greedy search for a small, plausible change that brings risk below `target`.

    Only changeable features move, each only in its clinically sensible direction,
    values stay inside the 1st–99th percentile of the training data, and at most
    `max_features` features are changed.
    """
    mutable = [f for f in tm.features if f not in tm.immutable]
    cur = x[tm.features].copy().astype(float)
    p = tm.predict(cur)
    changed: set[str] = set()
    for _ in range(max_steps):
        if p < target:
            break
        best = None
        for f in mutable:
            if len(changed) >= max_features and f not in changed:
                continue
            lo, hi = tm.bounds[f]
            span = (hi - lo) or 1.0
            allowed = tm.direction.get(f)
            for frac in (0.04, 0.10, 0.20):
                for sign in (-1, 1):
                    if allowed is not None and sign != allowed:
                        continue
                    cand = cur.copy()
                    new_v = float(np.clip(cur[f].iloc[0] + sign * frac * span, lo, hi))
                    if new_v == cur[f].iloc[0]:
                        continue
                    cand.iloc[0, cand.columns.get_loc(f)] = new_v
                    gain = p - tm.predict(cand)
                    # prefer large risk reduction per unit of change; small bonus for reusing a feature
                    score = gain / frac * (1.2 if f in changed else 1.0)
                    if gain > 1e-6 and (best is None or score > best[0]):
                        best = (score, f, cand)
        if best is None:
            break
        _, f, cur = best
        changed.add(f)
        p = tm.predict(cur)
    rows = [{"feature": tm.label(f), "current": float(x[f].iloc[0]), "suggested": float(cur[f].iloc[0])}
            for f in tm.features if f in changed]
    df = pd.DataFrame(rows, columns=["feature", "current", "suggested"])
    if not df.empty:
        df["change"] = df.suggested - df.current
    return df, p

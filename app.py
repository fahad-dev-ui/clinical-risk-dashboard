"""Explainable multi-disease risk dashboard (research prototype).

Run:  streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from core import DATASETS, counterfactual, explain, train

st.set_page_config(page_title="Explainable Clinical Risk Dashboard", layout="wide")


@st.cache_resource(show_spinner="Training models on public data…")
def get_models():
    return {name: train(name) for name in DATASETS}


models = get_models()

st.title("Explainable Clinical Risk Dashboard")
st.warning("Research prototype using public, de-identified data. **Not for clinical use.**")

# ---- Sidebar: patient input -------------------------------------------------
st.sidebar.header("Patient values")
condition = st.sidebar.selectbox("Condition to examine", list(models))
tm = models[condition]
defaults = tm.X_train.median()
values = {}
for f in tm.features:
    lo, hi = tm.bounds[f]
    is_int = float(tm.X_train[f].round().eq(tm.X_train[f]).all()) == 1.0
    if is_int:
        values[f] = st.sidebar.slider(tm.label(f), int(lo), int(max(hi, lo + 1)), int(round(defaults[f])))
    else:
        values[f] = st.sidebar.slider(tm.label(f), float(lo), float(hi), float(defaults[f]))
x = pd.DataFrame([values])[tm.features]

# ---- Top row: risk for every condition ---------------------------------------
st.subheader("Risk overview")
cols = st.columns(len(models))
for col, (name, m) in zip(cols, models.items()):
    if name == condition:
        risk = m.predict(x)
        col.metric(name, f"{risk:.0%}", help="Predicted probability from the model for this condition")
    else:
        col.metric(name, "—", help="Select this condition in the sidebar to enter values for it")

risk = tm.predict(x)
level = "High" if risk >= 0.5 else "Moderate" if risk >= 0.3 else "Low"
st.markdown(f"**{condition}: {risk:.0%} predicted risk ({level}).**")

tab1, tab2, tab3 = st.tabs(["Why this prediction", "What would change it", "Model information"])

# ---- Explanation -------------------------------------------------------------
with tab1:
    st.caption("SHAP values: how much each value pushed this patient's risk up (red) or down (blue).")
    exp = explain(tm, x)
    chart = (
        alt.Chart(exp)
        .mark_bar()
        .encode(
            x=alt.X("contribution:Q", title="Contribution to risk (log-odds)"),
            y=alt.Y("feature:N", sort=None, title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                           range=["#c0392b", "#2e6da4"]), title=None),
            tooltip=["feature", "value", alt.Tooltip("contribution:Q", format=".3f")],
        )
        .properties(height=36 * len(exp))
    )
    st.altair_chart(chart, width="stretch")

# ---- Counterfactual ----------------------------------------------------------
with tab2:
    target = st.slider("Target risk", 0.1, 0.6, 0.4, 0.05)
    if risk < target:
        st.success(f"Predicted risk is already below {target:.0%}.")
    else:
        cf, new_risk = counterfactual(tm, x, target=target)
        if cf.empty:
            st.info("No plausible change found within the allowed ranges.")
        else:
            st.markdown(f"Smallest change found: risk **{risk:.0%} → {new_risk:.0%}**")
            st.dataframe(cf.round(2), hide_index=True, width="stretch")
            if new_risk >= target:
                st.caption("The target was not reached within the allowed changes; this is the closest found.")
        st.caption("Fixed features (never changed): " + ", ".join(tm.label(f) for f in tm.immutable))

# ---- Model card --------------------------------------------------------------
with tab3:
    st.markdown(f"""
| Item | Value |
|---|---|
| Data | {tm.source} |
| Model | Gradient boosting (scikit-learn) |
| Training / test patients | {tm.n_train} / {tm.n_test} |
| Discrimination (AUROC, test set) | {tm.auroc:.3f} |
| Calibration (Brier score, lower is better) | {tm.brier:.3f} |
""")
    st.markdown(
        "**Limitations:** small public datasets, one population each, no external validation yet, "
        "and counterfactuals show what changes the *model*, not proven clinical effects."
    )
    if tm.synthetic:
        st.error("The public dataset could not be downloaded, so synthetic data is shown. Check your internet connection.")

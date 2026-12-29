"""Streamlit demo UI (calls the same model code; deployable on Streamlit Cloud)."""
import streamlit as st
from app.data import FEATURES
from app.model import train

st.title("Predictive Maintenance — Failure Risk Demo")
st.caption("Trained on SYNTHETIC simulated telemetry. Demo only, not for real plant decisions.")
clf, iso, metrics = train()
vals = {}
defaults = dict(temperature_c=78.5, vibration_mm_s=6.1, pressure_bar=5.4, rpm=1400.0,
                load_pct=82.0, temp_roll_mean_6h=76.0, vib_roll_mean_6h=5.6,
                vib_trend_6h=0.8, hours_since_service=640.0)
for f in FEATURES:
    vals[f] = st.number_input(f, value=defaults[f])
if st.button("Predict failure risk (24h)"):
    x = [[vals[f] for f in FEATURES]]
    st.metric("Failure risk", f"{clf.predict_proba(x)[0][1]:.1%}")
    st.write("Anomaly:", bool(iso.predict(x)[0] == -1))
st.json(metrics)

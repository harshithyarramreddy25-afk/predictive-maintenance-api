"""FastAPI service: failure-risk + anomaly scoring for machine telemetry."""
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .data import FEATURES
from .model import train

app = FastAPI(title="Predictive Maintenance API", version="1.0.0")
_clf, _iso, _metrics = train()

class Telemetry(BaseModel):
    temperature_c: float = Field(examples=[78.5])
    vibration_mm_s: float = Field(examples=[6.1])
    pressure_bar: float = Field(examples=[5.4])
    rpm: float = Field(examples=[1400])
    load_pct: float = Field(examples=[82])
    temp_roll_mean_6h: float = Field(examples=[76.0])
    vib_roll_mean_6h: float = Field(examples=[5.6])
    vib_trend_6h: float = Field(examples=[0.8])
    hours_since_service: float = Field(examples=[640])

@app.get("/health")
def health():
    return {"status": "ok", "model": "HistGradientBoosting + IsolationForest",
            "data_note": "trained on synthetic simulated telemetry"}

@app.get("/metrics")
def metrics():
    return _metrics

@app.post("/predict")
def predict(t: Telemetry):
    x = [[getattr(t, f) for f in FEATURES]]
    risk = float(_clf.predict_proba(x)[0][1])
    anomaly = bool(_iso.predict(x)[0] == -1)
    level = "high" if risk >= 0.5 else "medium" if risk >= 0.2 else "low"
    action = {"high": "Schedule maintenance within 24h",
              "medium": "Increase monitoring, inspect at next planned stop",
              "low": "No action"}[level]
    return {"failure_risk_24h": round(risk, 4), "risk_level": level,
            "anomaly_detected": anomaly, "recommended_action": action}

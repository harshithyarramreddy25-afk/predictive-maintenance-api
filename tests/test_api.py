from fastapi.testclient import TestClient
from app.main import app
from app.data import generate, FEATURES

client = TestClient(app)
HEALTHY = dict(temperature_c=60, vibration_mm_s=2.0, pressure_bar=6.1, rpm=1460, load_pct=65,
               temp_roll_mean_6h=60, vib_roll_mean_6h=2.0, vib_trend_6h=0.0, hours_since_service=50)
WORN = dict(temperature_c=84, vibration_mm_s=7.5, pressure_bar=5.0, rpm=1360, load_pct=90,
            temp_roll_mean_6h=82, vib_roll_mean_6h=7.0, vib_trend_6h=1.2, hours_since_service=900)

def test_health():
    r = client.get("/health"); assert r.status_code == 200 and r.json()["status"] == "ok"

def test_predict_range_and_ordering():
    lo = client.post("/predict", json=HEALTHY).json()
    hi = client.post("/predict", json=WORN).json()
    assert 0 <= lo["failure_risk_24h"] <= 1 and 0 <= hi["failure_risk_24h"] <= 1
    assert hi["failure_risk_24h"] > lo["failure_risk_24h"]
    assert hi["risk_level"] in ("medium", "high")

def test_generator_shape():
    df = generate(n_machines=3, hours=48, seed=1)
    assert len(df) == 144 and set(FEATURES) <= set(df.columns)
    assert df["fail_24h"].isin([0, 1]).all()

def test_metrics_honest_label():
    m = client.get("/metrics").json()
    assert "SYNTHETIC" in m["data"] and 0.5 < m["roc_auc"] <= 1.0

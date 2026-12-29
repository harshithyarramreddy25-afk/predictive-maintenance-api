"""Synthetic sensor-data generator.

IMPORTANT: the data is SIMULATED (labelled synthetic everywhere). It mimics
industrial machine telemetry (temperature, vibration, pressure, rpm, load)
with a degradation process so failure-risk modelling can be demonstrated
end to end. It is not real plant data and metrics do not transfer to a
real factory without retraining on real telemetry.
"""
import numpy as np
import pandas as pd

FEATURES = ["temperature_c", "vibration_mm_s", "pressure_bar", "rpm", "load_pct",
            "temp_roll_mean_6h", "vib_roll_mean_6h", "vib_trend_6h", "hours_since_service"]

def generate(n_machines=40, hours=720, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_machines):
        wear = rng.uniform(0, 0.4)
        wear_rate = rng.uniform(0.0004, 0.0016)
        base_temp, base_vib = rng.normal(62, 3), rng.normal(2.2, 0.4)
        since_service = int(rng.integers(0, 300))
        fail_wear = float(rng.normal(0.98, 0.05))  # wear level at which this machine fails
        for h in range(hours):
            wear = min(wear + wear_rate * rng.uniform(0.5, 1.5), 1.2)
            load = float(np.clip(rng.normal(70, 12), 20, 100))
            temp = base_temp + 14 * wear + 0.12 * (load - 70) + rng.normal(0, 1.6)
            vib = max(0.2, base_vib + 5.5 * wear ** 2 + rng.normal(0, 0.45))
            pressure = 6.0 - 0.9 * wear + rng.normal(0, 0.25)
            rpm = 1450 + rng.normal(0, 35) - 60 * wear
            # label: machine will reach its failure wear level within ~24h
            fail_24h = int(wear + 24 * wear_rate >= fail_wear)
            rows.append(dict(machine_id=m, hour=h, temperature_c=temp, vibration_mm_s=vib,
                             pressure_bar=pressure, rpm=rpm, load_pct=load,
                             hours_since_service=since_service + h, wear=wear, fail_24h=fail_24h))
            if wear >= fail_wear:  # failure/maintenance resets the machine
                fail_wear = float(rng.normal(0.98, 0.05))
                wear, since_service = rng.uniform(0, 0.15), -h
    df = pd.DataFrame(rows)
    df = df.sort_values(["machine_id", "hour"]).reset_index(drop=True)
    g = df.groupby("machine_id")
    df["temp_roll_mean_6h"] = g["temperature_c"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["vib_roll_mean_6h"] = g["vibration_mm_s"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["vib_trend_6h"] = df["vibration_mm_s"] - g["vibration_mm_s"].shift(6).fillna(df["vibration_mm_s"])
    return df

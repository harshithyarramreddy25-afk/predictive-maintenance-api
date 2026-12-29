# Learning notes — Predictive Maintenance API
- Wear process: each simulated machine degrades; temperature/vibration rise,
  pressure/rpm fall; failure probability is a logistic function of wear.
- Leakage lesson: splitting rows randomly would leak the same machine into
  train+test and inflate scores; split by machine instead.
- Imbalanced labels: report PR-AUC and F1, not accuracy.
- Serving: model trained at startup for demo simplicity; production would
  load a versioned artefact and monitor drift.
- Exercises: add C-MAPSS real data; calibrate probabilities; add SHAP;
  threshold tuning by maintenance cost vs downtime cost.

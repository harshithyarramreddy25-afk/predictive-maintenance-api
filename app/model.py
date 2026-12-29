"""Train/evaluate failure-risk model. Time-based split by machine to avoid leakage."""
import json
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix
from .data import generate, FEATURES

def train(seed=42):
    df = generate(seed=seed)
    train_m = df.machine_id.unique()[:30]
    tr, te = df[df.machine_id.isin(train_m)], df[~df.machine_id.isin(train_m)]
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=seed)
    clf.fit(tr[FEATURES], tr["fail_24h"])
    prob = clf.predict_proba(te[FEATURES])[:, 1]
    pred = (prob >= 0.5).astype(int)
    iso = IsolationForest(contamination=0.02, random_state=seed).fit(tr[FEATURES])
    metrics = {
        "data": "SYNTHETIC simulated telemetry (not real plant data)",
        "rows_total": int(len(df)), "machines": int(df.machine_id.nunique()),
        "test_rows": int(len(te)), "positive_rate_test": round(float(te.fail_24h.mean()), 4),
        "roc_auc": round(float(roc_auc_score(te.fail_24h, prob)), 4),
        "pr_auc": round(float(average_precision_score(te.fail_24h, prob)), 4),
        "f1_at_0.5": round(float(f1_score(te.fail_24h, pred)), 4),
        "confusion_matrix": confusion_matrix(te.fail_24h, pred).tolist(),
        "split": "by machine (30 train / 10 test) to prevent leakage",
    }
    return clf, iso, metrics

if __name__ == "__main__":
    _, _, m = train()
    print(json.dumps(m, indent=2))
    open("metrics.json", "w").write(json.dumps(m, indent=2))

import json
from pathlib import Path
import joblib
from preprocessing import encode_row

DIR = Path(__file__).parent / "models"

def load_meta():
    meta = json.loads((DIR / "meta.json").read_text())
    results = [json.loads(p.read_text()) for p in DIR.glob("*.json") if p.name != "meta.json"]
    return meta, sorted(results, key=lambda r: -r["recall"])

def predict(raw, result, columns):
    model = joblib.load(DIR / f"{result['file']}.joblib")
    X = encode_row(raw, columns)
    if result["scaled"]:
        X = joblib.load(DIR / "scaler.joblib").transform(X)  # saved scaler, never refitted
    prob = float(model.predict_proba(X)[0, 1]) if hasattr(model, "predict_proba") else None
    return int(model.predict(X)[0]), prob

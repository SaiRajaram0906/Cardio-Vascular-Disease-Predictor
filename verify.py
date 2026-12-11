"""Check saved models against notebook results, and one-row encoding against training."""
import joblib, numpy as np
from preprocessing import *
from prediction import load_meta, predict, DIR

NOTEBOOK = {"rf": (.4993, .4970), "xgb": (.5000, .4983), "svm": (.5066, .4983),
            "knn": (.5014, .5003), "dt": (.5597, .4945), "lr": (.5031, .5041)}
meta, R = load_meta()
assert meta["synthetic"], "Notebook comparison applies only to the synthetic data"
for r in R:
    ok = np.allclose((r["recall"], r["accuracy"]), NOTEBOOK[r["file"]], atol=6e-5)
    print(r["name"], "matches notebook" if ok else "DIFFERS")
raw = synthetic_data()
X = encode_training(engineer(raw))[meta["columns"]]
for i in range(25):
    row = raw.iloc[i].to_dict(); row["age_years"] = row["age"] / 365.25
    assert np.allclose(encode_row(row, meta["columns"]).astype(float), X.iloc[[i]].astype(float))
    for r in R:
        if i < 3:
            x = X.iloc[[i]]
            if r["scaled"]: x = joblib.load(DIR / "scaler.joblib").transform(x)
            assert predict(row, r, meta["columns"])[0] == joblib.load(DIR / f"{r['file']}.joblib").predict(x)[0]
print("Encoding and predictions verified")

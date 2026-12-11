"""Train the six notebook models.  python train_model.py [--data cardio_train.csv]"""
import argparse, json, joblib, sklearn, xgboost
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as m
from preprocessing import synthetic_data, engineer, encode_training

S = 42
MODELS = {  # name: (file, needs scaling, estimator) - notebook configurations
 "Random Forest": ("rf", False, RandomForestClassifier(n_estimators=300, max_depth=15,
     min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=S, class_weight="balanced")),
 "XGBoost": ("xgb", False, xgboost.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
     subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss",
     random_state=S, n_jobs=-1, verbosity=0)),
 "SVM": ("svm", True, SVC(kernel="rbf", probability=True, random_state=S, cache_size=2000)),
 "KNN": ("knn", True, KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
 "Decision Tree": ("dt", False, DecisionTreeClassifier(max_depth=15, random_state=S, class_weight="balanced")),
 "Logistic Regression": ("lr", True, LogisticRegression(max_iter=1000, random_state=S, class_weight="balanced")),
}

p = argparse.ArgumentParser()
p.add_argument("--data"); p.add_argument("--no-svm-proba", action="store_true"); p.add_argument("--only", nargs="*")
a = p.parse_args()
raw = pd.read_csv(a.data, sep=";") if a.data else synthetic_data()
df = encode_training(engineer(raw))
X, y = df.drop(columns=["cardio", "id"]), df["cardio"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=S, stratify=y)
scaler = StandardScaler().fit(Xtr)  # fitted on training rows only
joblib.dump(scaler, "models/scaler.joblib")

for name, (f, scale, clf) in MODELS.items():
    if a.only and f not in a.only: continue
    tr, te = (scaler.transform(Xtr), scaler.transform(Xte)) if scale else (Xtr, Xte)
    if f == "svm" and a.no_svm_proba: clf.set_params(probability=False)
    clf.fit(tr, ytr)
    pred = clf.predict(te)
    prob = clf.predict_proba(te)[:, 1] if hasattr(clf, "predict_proba") else None
    roc, auc = None, None
    if prob is not None:
        fpr, tpr, _ = m.roc_curve(yte, prob)
        step = max(1, len(fpr) // 200)
        roc = [fpr[::step].tolist() + [1], tpr[::step].tolist() + [1]]
        auc = float(m.roc_auc_score(yte, prob))
    imp = getattr(clf, "feature_importances_", getattr(clf, "coef_", [None])[0] if f == "lr" else None)
    res = {"name": name, "file": f, "scaled": scale,
        "recall": m.recall_score(yte, pred), "accuracy": m.accuracy_score(yte, pred),
        "precision": m.precision_score(yte, pred), "f1": m.f1_score(yte, pred),
        "auc": auc, "cm": m.confusion_matrix(yte, pred).tolist(),
        "roc": roc,
        "importance": None if imp is None else dict(zip(X.columns, map(float, imp)))}
    joblib.dump(clf, f"models/{f}.joblib", compress=("xz", 3))
    json.dump(res, open(f"models/{f}.json", "w"))
    print(name, {k: None if res[k] is None else round(float(res[k]), 4) for k in ("recall", "accuracy", "auc")}, flush=True)

ranges = {c: [float(raw[c].min()), float(raw[c].max())] for c in ("height", "weight", "ap_hi", "ap_lo")}
ranges["age_years"] = [float(X.age_years.min()), float(X.age_years.max())]
json.dump({"synthetic": not a.data, "columns": list(X.columns), "ranges": ranges,
           "levels": {c: sorted(map(int, raw[c].unique())) for c in ("cholesterol", "gluc", "gender")},
           "rows": len(df), "train": len(Xtr), "test": len(Xte),
           "versions": [sklearn.__version__, xgboost.__version__]},
          open("models/meta.json", "w"))

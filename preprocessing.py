"""Notebook preprocessing (cells 9-11), shared by training and prediction."""
import numpy as np
import pandas as pd

def synthetic_data(n=70000):
    """Cell 9, same random-call order. The label is independent of every feature."""
    np.random.seed(42)
    r = np.random.randint
    c = np.random.choice
    return pd.DataFrame({
        "id": range(1, n + 1), "age": r(10000, 23000, n), "gender": c([1, 2], n),
        "height": r(140, 210, n), "weight": r(40, 150, n),
        "ap_hi": r(90, 200, n), "ap_lo": r(50, 130, n),
        "cholesterol": c([0, 1, 2, 3], n), "gluc": c([0, 1, 2, 3], n),
        "smoke": c([0, 1], n), "alco": c([0, 1], n), "active": c([0, 1], n),
        "cardio": c([0, 1], n, p=[0.5, 0.5])})

def engineer(df):
    df = df.copy()
    df["age_years"] = (df["age"] / 365.25).round(2)
    df = df.drop(columns=["age"])
    df = df[df.ap_hi.between(80, 250) & df.ap_lo.between(40, 140)].copy()
    df["BMI"] = (df["weight"] / (df["height"] / 100.0) ** 2).round(2)
    return df.drop(columns=["height", "weight"])

def encode_training(df):
    return pd.get_dummies(df, columns=["cholesterol", "gluc"], drop_first=True,
                          prefix=["chol", "gluc"])

def encode_row(raw, columns):
    """One person -> the exact training column order. get_dummies is not used here
    because drop_first on a single row would drop the only category."""
    d = {k: raw[k] for k in ("gender", "ap_hi", "ap_lo", "smoke", "alco", "active")}
    d["age_years"] = round(raw["age_years"], 2)
    d["BMI"] = round(raw["weight"] / (raw["height"] / 100.0) ** 2, 2)
    for col in columns:
        if col.startswith(("chol_", "gluc_")):
            prefix, level = col.split("_")
            d[col] = raw["cholesterol" if prefix == "chol" else "gluc"] == int(level)
    return pd.DataFrame([d])[columns]

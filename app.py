import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from prediction import load_meta, predict

st.set_page_config("CVD Screening Lab", "🫀", layout="wide")
st.html(f"<style>{(Path(__file__).parent / 'assets/style.css').read_text()}</style>")
try:
    meta, R = load_meta()
    assert len(R) == 6
except Exception:
    st.error("Model files are missing or incomplete. Run: python train_model.py")
    st.stop()
by_name = {r["name"]: r for r in R}
best = R[0]
METRICS = {"recall": "Recall", "accuracy": "Accuracy", "precision": "Precision", "f1": "F1-score", "auc": "ROC-AUC"}
table = pd.DataFrame([{"Model": r["name"], **{v: r[k] for k, v in METRICS.items()}} for r in R])

def warn():
    if meta["synthetic"]:
        st.warning("Demo only. These models were trained on random synthetic data with random labels, "
                   "so predictions carry no medical information.")
    else:
        st.info("Experimental screening output. Not a diagnosis and not clinically validated.")

def bar(df, x, y):
    fig = px.bar(df, x=x, y=y, orientation="h", color_discrete_sequence=["#0f766e"])
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed", title=None))
    st.plotly_chart(fig)

def home():
    st.title("Cardiovascular disease screening lab")
    st.write("Six classifiers compared on one pipeline, ranked by recall, because a missed case matters most in screening.")
    st.page_link(P[1], label="Start prediction", icon="🫀")
    warn()
    c = st.columns(4)
    c[0].metric("Models", len(R)); c[1].metric("Records", f"{meta['rows']:,}")
    c[2].metric("Highest recall", f"{best['recall']:.2%}", best["name"], delta_color="off")
    c[3].metric("Model inputs", len(meta["columns"]))
    st.subheader("Recall by model")
    bar(table, "Recall", "Model")
    st.subheader("Objectives")
    st.markdown("- Screen for cardiovascular disease from routine measurements.\n- Compare six algorithms on the same held-out test set.\n- Favour recall to reduce false negatives.")

def prediction_page():
    st.title("Disease prediction")
    warn()
    g, lv = meta["ranges"], meta["levels"]
    name = st.selectbox("Model", list(by_name), help="Listed from highest to lowest test recall")
    def num(label, key, default, help):
        lo, hi = map(int, g[key])
        return st.number_input(label, lo, hi, min(max(default, lo), hi), help=help)
    def level(label, key):
        return st.selectbox(label, lv[key], format_func=lambda v: f"Code {v}",
                            help="Dataset category code" + (" (synthetic, no clinical meaning)" if meta["synthetic"] else ""))
    yes = lambda label, help: int(st.toggle(label, help=help))
    with st.form("f"):
        a, b, c = st.columns(3)
        with a:
            raw = {"age_years": num("Age (years)", "age_years", 50, "Age in years"),
                   "gender": level("Gender", "gender"),
                   "height": num("Height (cm)", "height", 170, "Used with weight to compute BMI"),
                   "weight": num("Weight (kg)", "weight", 70, "Used with height to compute BMI")}
        with b:
            raw.update(ap_hi=num("Systolic blood pressure (mmHg)", "ap_hi", 120, "Upper reading"),
                       ap_lo=num("Diastolic blood pressure (mmHg)", "ap_lo", 80, "Lower reading"),
                       cholesterol=level("Cholesterol", "cholesterol"), gluc=level("Glucose", "gluc"))
        with c:
            raw.update(smoke=yes("Smokes", "Current smoker"), alco=yes("Drinks alcohol", "Alcohol intake"),
                       active=yes("Physically active", "Regular physical activity"))
        go_btn = st.form_submit_button("Predict", type="primary")
    if not go_btn:
        return
    if raw["ap_lo"] >= raw["ap_hi"]:
        st.error("Diastolic pressure must be lower than systolic pressure. Check both readings.")
        return
    try:
        label, prob = predict(raw, by_name[name], meta["columns"])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return
    (st.error if label else st.success)(f"{name}: {'flagged as CVD (class 1)' if label else 'not flagged (class 0)'}")
    if prob is None:
        st.caption("Probability is not available for this saved model.")
    else:
        st.metric("Model probability of class 1", f"{prob:.1%}")
        st.progress(prob)
        if name == "SVM": st.caption("SVM probabilities are calibrated separately and can disagree with the class.")
    st.caption(f"This model's test recall is {by_name[name]['recall']:.2%}. This is not a medical diagnosis.")

def comparison():
    st.title("Model comparison")
    warn()
    st.dataframe(table.style.format({v: "{:.4f}" for v in METRICS.values()}, na_rep="Not available")
                 .highlight_max(subset=["Recall"], color="#ccfbf1"), hide_index=True)
    key = st.segmented_control("Chart metric", list(METRICS.values()), default="Recall") or "Recall"
    bar(table.dropna(subset=[key]), key, "Model")
    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        r = by_name[st.selectbox("Model", list(by_name))]
        fig = px.imshow(r["cm"], text_auto=True, color_continuous_scale="Teal",
                        x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"])
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig)
    with b:
        st.subheader("ROC curves")
        fig = go.Figure([go.Scatter(x=r["roc"][0], y=r["roc"][1], name=r["name"]) for r in R if r["roc"]])
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(dash="dash", color="gray"))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig)

HOW = {"Random Forest": "Averages 300 decision trees, each trained on a random sample.",
 "XGBoost": "Adds 200 shallow trees in sequence, each correcting earlier errors.",
 "SVM": "Finds a curved (RBF kernel) boundary with the widest margin. Uses scaled inputs.",
 "KNN": "Takes a vote among the 5 most similar training records. Uses scaled inputs.",
 "Decision Tree": "Asks a series of yes/no questions, up to 15 deep.",
 "Logistic Regression": "Weights each input and converts the sum to a probability. Uses scaled inputs."}

def insights():
    st.title("Model insights")
    warn()
    name = st.selectbox("Model", list(by_name))
    r = by_name[name]
    st.write(HOW[name])
    if r["importance"]:
        s = pd.Series(r["importance"])
        s = s.reindex(s.abs().sort_values(ascending=False).index)
        st.subheader("Coefficients (scaled inputs)" if r["file"] == "lr" else "Feature importance")
        bar(pd.DataFrame({"Feature": s.index, "Value": s.values}), "Value", "Feature")
        st.write("Most influential: " + ", ".join(s.index[:3]))
        if meta["synthetic"]: st.caption("With random labels, these rankings reflect noise, not risk factors.")
    else:
        st.info("This model has no built-in feature importance.")
    tn, fp, fn, tp = sum(r["cm"], [])
    a, b = st.columns(2)
    a.metric("False negatives", f"{fn:,}", help="People with CVD that the model missed")
    b.metric("False positives", f"{fp:,}", help="People without CVD that the model flagged")
    st.write("A false negative can delay care. A false positive leads to follow-up testing that was not needed.")
    st.subheader("All models")
    st.table(pd.DataFrame({"Model": list(HOW), "How it works": list(HOW.values())}).set_index("Model"))

def about():
    st.title("About the project")
    warn()
    st.markdown(f"""
### Problem statement
Cardiovascular disease screening should miss as few true cases as possible.

### Objectives
Build and compare six classifiers, using recall as the primary metric.

### Dataset
{meta['rows']:,} records ({'generated synthetically in the notebook with seed 42' if meta['synthetic'] else 'loaded from CSV'}). Inputs: age, gender, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol, activity. Target: `cardio`.

### Workflow
1. Convert age from days to years.
2. Keep systolic 80–250 and diastolic 40–140.
3. Compute BMI, then drop height and weight.
4. One-hot encode cholesterol and glucose, dropping the first level.
5. Split 80/20, stratified ({meta['train']:,} train, {meta['test']:,} test).
6. Fit the scaler on training data for SVM, KNN and Logistic Regression.

### Algorithms
{', '.join(HOW)}.

### Technologies
Python, pandas, scikit-learn {meta['versions'][0]}, XGBoost {meta['versions'][1]}, Plotly, Streamlit, Joblib.

### Limitations
- {'The data and labels are random, so no model can perform meaningfully better than chance.' if meta['synthetic'] else 'Results come from one dataset.'}
- No cross-validation, tuning or external validation.
- Not clinically validated. Do not use for medical decisions.
""")

P = [st.Page(home, title="Home", default=True), st.Page(prediction_page, title="Prediction"),
     st.Page(comparison, title="Model comparison"), st.Page(insights, title="Model insights"),
     st.Page(about, title="About")]
st.navigation(P, position="top").run()

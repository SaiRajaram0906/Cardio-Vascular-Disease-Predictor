# Cardio-Vascular Disease Predictor

Streamlit app for six classifiers (Random Forest, XGBoost, SVM, KNN, Decision Tree, Logistic Regression).

> **The bundled models are trained on random synthetic data with random labels. Predictions are meaningless
> medically. Even with real data this is an experimental screening demo, not a diagnostic tool.**

## Run locally (Python 3.12)
    pip install -r requirements.txt
    streamlit run app.py
    python verify.py

## Retrain
    python train_model.py                          # notebook's synthetic data, including SVM probability (slow)
    python train_model.py --data cardio_train.csv  # real semicolon-separated CSV

The bundled SVM was trained with `--only svm --no-svm-proba`: same class predictions, no probability or ROC-AUC
(the notebook reported AUC 0.4999). `verify.py` applies to synthetic-data models only.

## Deploy on Streamlit Community Cloud
1. Push these files, including `models/` and `.streamlit/`, to the root of your GitHub repository.
2. Open share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Select the repository, branch `main`, main file `app.py`.
4. Under **Advanced settings**, choose Python 3.12. No secrets are needed.
5. Click **Deploy**.

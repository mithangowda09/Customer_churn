# explain_churn.py
import shap
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

# -----------------------------
# Feature mapping for readability
# -----------------------------
FEATURE_LABELS = {
    "customerID": "Customer ID",
    "gender": "Gender",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "tenure": "Tenure (months)",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges",
    # Gap columns
    "PhoneServiceGapTenure": "Phone Service Gap (months)",
    "InternetServiceGapTenure": "Internet Service Gap (months)",
    "OnlineSecurityGapTenure": "Online Security Gap (months)",
    "OnlineBackupGapTenure": "Online Backup Gap (months)",
    "DeviceProtectionGapTenure": "Device Protection Gap (months)",
    "TechSupportGapTenure": "Tech Support Gap (months)",
    "StreamingTVGapTenure": "Streaming TV Gap (months)",
    "StreamingMoviesGapTenure": "Streaming Movies Gap (months)",
    "MultipleLinesGapTenure": "Multiple Lines Gap (months)",
    # One-hot encoded categories
    "Contract_Month-to-month": "Contract = Month-to-month",
    "Contract_One year": "Contract = One year",
    "Contract_Two year": "Contract = Two year",
    "InternetService_DSL": "Internet Service = DSL",
    "InternetService_Fiber optic": "Internet Service = Fiber optic",
    "InternetService_No": "Internet Service = No"
}

# -----------------------------
# Explain function
# -----------------------------
def explain_churn(model, customer_data, background_data=None, top_n=3):
    """
    Explain churn prediction using SHAP for a single customer.
    Returns probability, top risk factors, and protective factors.
    """
    # --- Separate model & preprocessor if pipeline ---
    if isinstance(model, Pipeline):
        preprocessor = model.named_steps.get("preprocessor", None)
        clf = model.named_steps.get("clf", model)
    else:
        clf = model
        preprocessor = None

    # --- Transform customer row ---
    if preprocessor is not None:
        X_customer = preprocessor.transform(customer_data)
    else:
        X_customer = customer_data.values

    # --- Transform background sample ---
    if background_data is not None:
        if preprocessor is not None:
            X_background = preprocessor.transform(background_data)
        else:
            X_background = background_data.values
    else:
        X_background = X_customer[:50] if X_customer.shape[0] > 1 else X_customer

    # --- Feature names ---
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        feature_names = list(preprocessor.get_feature_names_out())
    else:
        feature_names = list(customer_data.columns)

    # --- Compute churn probability ---
    try:
        churn_proba = clf.predict_proba(X_customer)[0][1]
    except:
        churn_proba = clf.predict(X_customer)[0]

    # --- SHAP Explainer ---
    try:
        # Use TreeExplainer for tree models
        if "RandomForest" in str(type(clf)) or "XGB" in str(type(clf)):
            explainer = shap.TreeExplainer(clf, X_background)
        else:
            explainer = shap.Explainer(clf, X_background)

        shap_values = explainer(X_customer)

        # --- Extract SHAP values for positive class if binary classification ---
        if hasattr(shap_values, "values"):
            vals = shap_values.values
            if vals.ndim == 3 and vals.shape[2] == 2:  # binary classification, shape=(1, n_features, 2)
                shap_vals = vals[0, :, 1]
            elif vals.ndim == 2:  # (1, n_features)
                shap_vals = vals[0]
            else:
                shap_vals = np.zeros(len(feature_names))
        else:
            shap_vals = np.zeros(len(feature_names))
    except Exception as e:
        print("⚠️ SHAP explanation failed:", e)
        shap_vals = np.zeros(len(feature_names))

    # --- Build DataFrame ---
    shap_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_vals
    })

    # --- Get actual feature values for customer ---
    feature_values = {}
    for f in shap_df["feature"]:
        base_col = f.split("__")[-1]
        feature_values[f] = customer_data.iloc[0].get(base_col, "Not active")

    shap_df["feature_value"] = shap_df["feature"].map(feature_values)

    # --- Clean feature names ---
    def clean_feature_name(fname):
        base_col = fname.split("__")[-1]
        return FEATURE_LABELS.get(base_col, base_col)

    shap_df["feature"] = shap_df["feature"].apply(clean_feature_name)

    # --- Select top positive & negative SHAP values ---
    shap_df_sorted = shap_df.reindex(shap_df["shap_value"].abs().sort_values(ascending=False).index)

    top_risks = shap_df_sorted[shap_df_sorted["shap_value"] > 0].head(top_n)
    top_protective = shap_df_sorted[shap_df_sorted["shap_value"] < 0].head(top_n)

    risk_explanations = [f"{row['feature']} = {row['feature_value']}" for _, row in top_risks.iterrows()]
    protective_explanations = [f"{row['feature']} = {row['feature_value']}" for _, row in top_protective.iterrows()]

    if not risk_explanations:
        risk_explanations = ["No major churn risks identified."]
    if not protective_explanations:
        protective_explanations = ["No strong protective factors identified."]

    return {
        "probability": churn_proba,
        "risk_factors": risk_explanations,
        "protective_factors": protective_explanations,
        "top_risks": top_risks,
        "top_protective": top_protective
    }

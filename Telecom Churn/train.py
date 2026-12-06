# train.py
import os
import joblib
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
from data_utils import load_data, build_preprocessor, get_feature_names

import warnings
warnings.filterwarnings("ignore")

SEED = 42

def train_and_save(csv_path, target_col="churn", output_dir="saved_models", test_size=0.25):
    os.makedirs(output_dir, exist_ok=True)
    df = load_data(csv_path)
    if df[target_col].dtype != "int64" and df[target_col].dtype != "float64":
        # Convert 'Yes'/'No' to 1/0 if present
        df[target_col] = df[target_col].map(lambda x: 1 if str(x).strip().lower() in ["yes", "y", "1","true"] else 0)

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(df, target_col=target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=y)

    models_info = {}

    # 1) Logistic regression baseline (no hyperopt)
    print("Training Logistic Regression baseline...")
    lr = LogisticRegression(max_iter=200, random_state=SEED)
    pipe_lr = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=SEED)),
        ("clf", lr)
    ])
    pipe_lr.fit(X_train, y_train)
    models_info['logistic'] = pipe_lr
    joblib.dump(pipe_lr, os.path.join(output_dir, "pipeline_logistic.joblib"))

    # 2) Random Forest with RandomizedSearch
    print("Training Random Forest with RandomizedSearchCV...")
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    pipe_rf = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=SEED)),
        ("clf", rf)
    ])
    rf_param_dist = {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 8, 16, 24],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4]
    }
    rs_rf = RandomizedSearchCV(pipe_rf, param_distributions=rf_param_dist, n_iter=12, cv=3, scoring="roc_auc", n_jobs=-1, random_state=SEED, verbose=1)
    rs_rf.fit(X_train, y_train)
    best_rf = rs_rf.best_estimator_
    models_info['random_forest'] = best_rf
    joblib.dump(best_rf, os.path.join(output_dir, "pipeline_random_forest.joblib"))
    print("Best RF params:", rs_rf.best_params_)

    # 3) XGBoost with RandomizedSearch
    print("Training XGBoost with RandomizedSearchCV...")
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=SEED, n_jobs= -1)
    pipe_xgb = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=SEED)),
        ("clf", xgb)
    ])
    xgb_param_dist = {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [3, 6, 10],
        "clf__learning_rate": [0.01, 0.05, 0.1],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__colsample_bytree": [0.6, 0.8, 1.0]
    }
    rs_xgb = RandomizedSearchCV(pipe_xgb, param_distributions=xgb_param_dist, n_iter=12, cv=3, scoring="roc_auc", n_jobs=-1, random_state=SEED, verbose=1)
    rs_xgb.fit(X_train, y_train)
    best_xgb = rs_xgb.best_estimator_
    models_info['xgboost'] = best_xgb
    joblib.dump(best_xgb, os.path.join(output_dir, "pipeline_xgboost.joblib"))
    print("Best XGB params:", rs_xgb.best_params_)

    # Evaluate each model on test set & save reports/plots
    results = {}
    eval_dir = os.path.join("assets")
    os.makedirs(eval_dir, exist_ok=True)

    for name, pipe in models_info.items():
        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)[:,1]
        else:
            y_proba = pipe.decision_function(X_test)
            # scale to [0,1]
            y_proba = 1 / (1 + np.exp(-y_proba))
        auc = roc_auc_score(y_test, y_proba)
        report = classification_report(y_test, y_pred, output_dict=True)
        results[name] = {
            "auc": auc,
            "report": report
        }

        # Save classification report to csv
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(os.path.join(eval_dir, f"{name}_classification_report.csv"))

        # Plot ROC
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure()
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        plt.plot([0,1],[0,1], linestyle='--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve - {name}")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(eval_dir, f"{name}_roc.png"))
        plt.close()

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure()
        plt.matshow(cm)
        plt.title(f"Confusion Matrix - {name}")
        plt.colorbar()
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.savefig(os.path.join(eval_dir, f"{name}_confusion.png"))
        plt.close()

    # Save a summary file
    summary = {k: {"auc": v["auc"]} for k,v in results.items()}
    pd.DataFrame(summary).to_csv(os.path.join(eval_dir, "summary_auc.csv"))

    print("Training and evaluation complete. Models saved to", output_dir)
    return models_info, preprocessor

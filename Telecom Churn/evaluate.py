# evaluate.py
import joblib
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
import os

def evaluate(model_path: str, csv_path: str, target_col="churn", output_dir="assets"):
    os.makedirs(output_dir, exist_ok=True)
    model = joblib.load(model_path)
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"{target_col} not in csv")
    y_true = df[target_col].map(lambda x: 1 if str(x).strip().lower() in ["yes","y","1","true"] else 0).values
    X = df.drop(columns=[target_col])
    y_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X)[:,1]
    else:
        y_proba = model.decision_function(X)
        y_proba = 1/(1+np.exp(-y_proba))

    print("Classification report:")
    print(classification_report(y_true, y_pred))
    auc = roc_auc_score(y_true, y_proba)
    print(f"ROC AUC: {auc:.4f}")

    # save ROC and confusion matrix
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0,1],[0,1], linestyle='--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "eval_roc.png"))
    plt.close()

    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.matshow(cm)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(os.path.join(output_dir, "eval_confusion.png"))
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="path to saved model joblib")
    parser.add_argument("--csv", required=True, help="path to csv with target column")
    parser.add_argument("--target", default="churn")
    parser.add_argument("--out", default="assets")
    args = parser.parse_args()
    evaluate(args.model, args.csv, target_col=args.target, output_dir=args.out)

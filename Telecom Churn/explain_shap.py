import joblib
import pandas as pd
import os
import shap
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Union, List
from scipy.sparse import issparse

# Define small sample sizes for performance
# These values are used ONLY if the fast TreeExplainer fails.
BACKGROUND_SAMPLE_SIZE = 50 
FALLBACK_GLOBAL_ROWS = 50 


def generate_shap(
    saved_model_path: str,
    csv_path: str,
    target_col: str = "Churn",
    output_dir: str = "assets",
    sample_for_local: Optional[Union[str, int]] = None,
    max_rows_for_global: int = 500,
    top_k_features: int = 20,
    all_features: bool = False
):
    """
    Generates global (summary) and local (waterfall) SHAP plots for a trained model,
    with aggressive performance optimization for Random Forest/Pipeline models.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Load model and identify components ---
    print(f"Loading model from {saved_model_path}...")
    model = joblib.load(saved_model_path)
    
    preproc = None
    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
        preproc = model.named_steps["preprocessor"]
        clf = list(model.named_steps.values())[-1]
    else:
        clf = model

    # --- Load data ---
    if csv_path.endswith(".csv"):
        df = pd.read_csv(csv_path)
    elif csv_path.endswith((".xls", ".xlsx")):
        df = pd.read_excel(csv_path)
    else:
        raise ValueError("Unsupported file type. Use .csv or .xlsx.")
        
    if target_col in df.columns:
        X = df.drop(columns=[target_col])
    else:
        X = df.copy()

    # --- Preprocess features ONCE (Caching the preprocessor output) ---
    if preproc is not None:
        X_processed = preproc.transform(X)
        try:
            feature_names: List[str] = list(preproc.get_feature_names_out())
        except Exception:
            feature_names = [f"f{i}" for i in range(X_processed.shape[1])]
        
        if issparse(X_processed):
            print("Detected sparse data, converting to dense array.")
            X_processed = X_processed.toarray()
            
        X_processed = pd.DataFrame(X_processed, columns=feature_names)
        
        # CRITICAL FIX: Create a simple prediction wrapper for Kernel SHAP
        def model_predict_proba(X_data):
            """Predict proba directly on processed data using only the final classifier."""
            return clf.predict_proba(X_data) 
            
    else:
        X_processed = pd.get_dummies(X, drop_first=True)
        feature_names = X_processed.columns.tolist()
        model_predict_proba = clf.predict_proba

    # --- Reduce rows for fast path (max_rows_for_global) ---
    if len(X_processed) > max_rows_for_global:
        X_global = X_processed.sample(n=max_rows_for_global, random_state=42)
    else:
        X_global = X_processed
    
    # --- SHAP / Explainer Initialization and Calculation ---
    explainer = None
    is_array_shap = False
    tree_explainer_success = False
    
    if clf.__class__.__name__ == "LogisticRegression":
        coefs = clf.coef_[0]
        shap_values = X_global.values * coefs
        is_array_shap = True
    else:
        # --- Attempt Fast TreeExplainer Path (Dual attempt) ---
        for mode in [None, "tree_path_dependent"]:
            if tree_explainer_success:
                break
            try:
                explainer = shap.TreeExplainer(clf, feature_perturbation=mode)
                shap_values = explainer.shap_values(X_global.values) 
                tree_explainer_success = True
                print(f"Successfully ran TreeExplainer in mode: {mode}")
            except Exception:
                continue

        if tree_explainer_success:
            # Post-processing steps if TreeExplainer succeeded
            if isinstance(shap_values, list) and len(shap_values) > 1:
                shap_values = shap_values[1] 

            if not isinstance(shap_values, np.ndarray):
                shap_values = shap_values.values
            
            if shap_values.ndim == 3:
                print("Warning: TreeExplainer returned 3D interaction array. Proceeding to fallback.")
                tree_explainer_success = False 

            if tree_explainer_success:
                is_array_shap = True
            
        if not tree_explainer_success:
            # --- FALLBACK PATH: Kernel SHAP (Highly constrained and slow) ---
            print("TreeExplainer failed. Falling back to Kernel Explainer with limited data (may still be slow)...")
            
            # Reduce the dataset size for calculation
            if len(X_global) > FALLBACK_GLOBAL_ROWS:
                X_global_fallback = X_global.sample(n=FALLBACK_GLOBAL_ROWS, random_state=42)
            else:
                X_global_fallback = X_global
            
            # Use a tiny sample for background data
            if len(X_processed) > BACKGROUND_SAMPLE_SIZE:
                X_background = X_processed.sample(n=BACKGROUND_SAMPLE_SIZE, random_state=42).values
            else:
                X_background = X_processed.values
                
            try:
                explainer = shap.Explainer(model_predict_proba, X_background)
                shap_values = explainer(X_global_fallback.values)[:, 1] 
                is_array_shap = False
                X_global = X_global_fallback 
                print(f"Successfully ran Kernel Explainer on {len(X_global)} rows.")
            except Exception as e_fallback:
                 print(f"FATAL: Kernel Explainer failed: {e_fallback}. Aborting SHAP calculation.")
                 return

    # --- Select top-k features ---
    if not all_features and top_k_features and len(feature_names) > top_k_features:
        
        if is_array_shap or isinstance(shap_values, np.ndarray):
            mean_importance = np.abs(shap_values).mean(axis=0)
        else:
            mean_importance = np.abs(shap_values.values).mean(axis=0)

        top_idx = np.argsort(mean_importance)[-top_k_features:].flatten() 

        X_global = X_global.iloc[:, top_idx]
        feature_names = [feature_names[i] for i in top_idx]
        shap_values = shap_values[:, top_idx] 

    # --- Global summary plot ---
    plt.figure(figsize=(8, max(6, len(feature_names) * 0.4)))
    
    shap.summary_plot(
        shap_values=shap_values, 
        features=X_global, 
        feature_names=feature_names, 
        show=False,
        plot_type="dot" 
    )

    plt.tight_layout()
    outpath = os.path.join(output_dir, "shap_summary.png")
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved SHAP summary plot to {outpath}")

    # --- Local explanation (waterfall) ---
    if sample_for_local is not None:
        try:
            idx = int(sample_for_local)
        except ValueError:
            idx = -1
            
        if 0 <= idx < len(X_processed):
            plt.figure()
            X_local_row = X_processed.iloc[idx].to_frame().T
            
            if clf.__class__.__name__ == "LogisticRegression":
                local_vals = X_local_row.values[0] * clf.coef_[0]
                explanation = shap.Explanation(
                    values=local_vals,
                    base_values=clf.intercept_[0],
                    data=X_local_row.values[0],
                    feature_names=X_local_row.columns.tolist(),
                )
            else:
                if explainer is None or not tree_explainer_success: 
                    # If TreeExplainer failed/wasn't run, reuse the constrained Kernel Explainer logic
                    if len(X_processed) > BACKGROUND_SAMPLE_SIZE:
                        X_background = X_processed.sample(n=BACKGROUND_SAMPLE_SIZE, random_state=42).values
                    else:
                        X_background = X_processed.values
                    explainer = shap.Explainer(model_predict_proba, X_background) 

                explanation = explainer(X_local_row.values) 
                
                if isinstance(explanation, list) and len(explanation) > 1:
                    explanation = explanation[1]
                
                explanation = explanation.flatten()

            shap.plots.waterfall(explanation, show=False)

            plt.tight_layout()
            local_path = os.path.join(output_dir, f"shap_local_{idx}.png")
            plt.savefig(local_path, bbox_inches="tight")
            plt.close()
            print(f"✅ Saved SHAP local explanation for row {idx} to {local_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate SHAP plots for a saved model.")
    parser.add_argument("--model", required=True, help="Path to the saved model file (.joblib).")
    parser.add_argument("--csv", required=True, help="Path to the data file (.csv or .xlsx).")
    parser.add_argument("--target", default="Churn", help="Name of the target column (default: Churn).")
    parser.add_argument("--out", default="assets", help="Output directory for SHAP plots (default: assets).")
    parser.add_argument("--sample", default=None, help="Index of sample for local explanation (e.g., 10).")
    parser.add_argument("--maxrows", type=int, default=500, help="Limit rows for global SHAP calculation (default: 500).")
    parser.add_argument("--topk", type=int, default=20, help="Limit to top-k features for the global plot (default: 20).")
    parser.add_argument("--allfeatures", action="store_true", help="Show all features instead of top-k.")
    args = parser.parse_args()

    generate_shap(
        saved_model_path=args.model,
        csv_path=args.csv,
        target_col=args.target,
        output_dir=args.out,
        sample_for_local=args.sample,
        max_rows_for_global=args.maxrows,
        top_k_features=args.topk,
        all_features=args.allfeatures
    )
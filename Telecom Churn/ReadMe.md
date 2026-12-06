# Telecom churn prediction – reference implementation

This repository implements the churn-prediction approach described in the final report (preprocessing, SMOTE balancing, Logistic / RandomForest / XGBoost, SHAP explanations). The code follows the approach in the uploaded project report. :contentReference[oaicite:1]{index=1}

## Quickstart

1. Create a Python virtualenv (recommended) and install requirements:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

streamlit run app_streamlit.py
```
## URL
http://localhost:8501/ 

## Access keys

Restricted actions are enabled by configuring access keys outside the source code.
Set `CHURN_ACCESS_KEYS` to a comma-separated list of keys, or add an `access_keys`
list to Streamlit secrets. For example, in `.streamlit/secrets.toml`:

```toml
access_keys = ["your-own-long-random-key"]
```

Do not commit real access keys or `secrets.toml`.


# Train.py

### Purpose of the File

The train.py script is the core machine learning training pipeline of the telecom churn prediction project.
It performs end-to-end tasks to:

Load and preprocess data.

Handle class imbalance.

Train multiple ML models (Logistic Regression, Random Forest, and XGBoost).

Optimize models using hyperparameter tuning.

Evaluate performance using classification metrics and ROC curves.

Save trained models and performance reports for deployment and analysis.

### Overall Workflow
``` 
Load Data  →  Preprocess Features  →  Train Models (LR, RF, XGB)
             ↓
     Apply SMOTE for imbalance
             ↓
  Evaluate on Test Data (AUC, ROC, Reports)
             ↓
   Save Models, Reports, and Plots
```

### Modules and Libraries Used

   | Library                           | Purpose / Benefit                                                    |
| --------------------------------- | -------------------------------------------------------------------- |
| **os**                            | Create directories for saving models and outputs.                    |
| **joblib**                        | Efficiently serialize (save) trained models for reuse.               |
| **argparse**                      | (Optional future use) handle command-line arguments for automation.  |
| **numpy, pandas**                 | Core data manipulation and numerical computation.                    |
| **scikit-learn (`sklearn`)**      | Provides ML algorithms, preprocessing tools, and evaluation metrics. |
| **xgboost**                       | Advanced gradient boosting algorithm offering high predictive power. |
| **imbalanced-learn (`imblearn`)** | Handles class imbalance using oversampling techniques like SMOTE.    |
| **matplotlib**                    | Visualization (ROC curves, confusion matrices).                      |
| **warnings**                      | Suppresses irrelevant training warnings.                             |
| **data_utils (custom)**           | Handles data loading, preprocessing, and feature extraction.         |



# create_sample_data.py

### Purpose
Generates a synthetic Telco Customer Churn–like dataset for model training, testing, and demonstration purposes

### Description

Creates a realistic telecom customer dataset containing demographic, service, contract, and billing information — along with computed MonthlyCharges, TotalCharges, gap-tenure columns for services, and a probabilistic Churn label.


### Key operations

1. Demographics generation — gender, SeniorCitizen, Partner, Dependents.

2. Service subscriptions — PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies.

3. Contract & billing — Contract, PaperlessBilling, PaymentMethod.

4. MonthlyCharges calculation — sums service-based reference prices.

5. TotalCharges calculation — MonthlyCharges * tenure plus small random noise, clipped at 0.0.

6. Gap tenure columns — for each service, creates <Service>GapTenure (0 if subscribed, else tenure).

7. Churn label assignment — rule-based probability using factors (month-to-month, fiber, tenure < 12, high monthly charge).

8. CSV output — writes the generated dataframe to filename.


### Inputs

- n — number of customer records to generate (default: 2000)

- filename — output CSV filename (default: "sample_telco_churn.csv")

- seed — random seed for reproducibility (default: 42)

### Outputs

* CSV file with columns including (but not limited to):

   - customerID, gender, SeniorCitizen, Partner, Dependents, tenure

   - PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies

   - Contract, PaperlessBilling, PaymentMethod

   - MonthlyCharges, TotalCharges

   - Gap-tenure columns: e.g. PhoneServiceGapTenure, OnlineSecurityGapTenure, ...

   - Churn (Yes / No)


### Monthly charge reference (INR)
   | Service                      | Monthly price (₹) |
   | ---------------------------- | ----------------: |
   | PhoneService                 |               150 |
   | MultipleLines                |               100 |
   | InternetService: DSL         |               400 |
   | InternetService: Fiber optic |               700 |
   | OnlineSecurity               |               120 |
   | OnlineBackup                 |               100 |
   | DeviceProtection             |               150 |
   | TechSupport                  |               200 |
   | StreamingTV                  |               250 |
   | StreamingMovies              |               250 |




# evaluate.py
### Purpose

- Evaluates a trained machine learning model on a given dataset.

- Generates classification metrics, ROC curve, and confusion matrix plots.

- Supports both predict_proba and decision_function models.

### Main Function
evaluate(model_path: str, csv_path: str, target_col="churn", output_dir="assets")

### Description

* This script loads a pre-trained model (from .joblib) and a CSV dataset, then:

* Predicts churn outcomes.

* Calculates classification metrics.

* Computes the ROC AUC score.

* Saves visualizations:

   - ROC Curve → eval_roc.png

   - Confusion Matrix → eval_confusion.png


### Workflow

* Load Model and Data

   - Model is loaded using joblib.load(model_path).

   - CSV is read using pandas.read_csv(csv_path).

* Preprocess Target

   - The target column (churn by default) is converted into binary values:

      - Yes, Y, 1, True → 1

      - Anything else → 0

* Generate Predictions

   - Uses:

      - predict_proba() if available

      - Otherwise, decision_function() (converted using sigmoid)

* Evaluate Metrics

   - Prints:

      - classification_report

      - ROC AUC score

* Plot and Save Visuals

   - ROC Curve: Plots FPR vs TPR and saves as eval_roc.png.

   - Confusion Matrix: Displays and saves as eval_confusion.png.


### Inputs
| Parameter    | Type  | Default    | Description                           |
| ------------ | ----- | ---------- | ------------------------------------- |
| `model_path` | `str` | —          | Path to the trained model (`.joblib`) |
| `csv_path`   | `str` | —          | Path to CSV dataset for evaluation    |
| `target_col` | `str` | `"churn"`  | Target column name in dataset         |
| `output_dir` | `str` | `"assets"` | Directory to save evaluation plots    |



### Outputs

* Console Output

   - Classification report (precision, recall, f1-score)

   - ROC AUC score

* Saved Files (in output_dir)

   - eval_roc.png → ROC Curve

   - eval_confusion.png → Confusion Matrix



# explain_churn.py

### Purpose

   * Generates SHAP-based explanations for churn predictions made by a trained ML model.

   * Identifies top risk and protective factors influencing the customer’s churn probability.

   * Supports both raw models and pipeline models with preprocessing steps.

### Main Function

```explain_churn(model, customer_data, background_data=None, top_n=3)```

### Description

This function provides model interpretability using SHAP (SHapley Additive exPlanations) values.
It helps understand why a particular customer is likely to churn by analyzing individual feature impacts.

* Steps performed:

   - Extracts classifier and preprocessor (if part of a pipeline).

   - Transforms customer data using the preprocessor.

   - Computes churn probability.

   - Calculates SHAP values to identify top contributing features.

   - Returns a structured dictionary of results with human-readable feature names.


### Workflow

* Extract Classifier and Preprocessor

   - Detects whether the model is a pipeline.

   - Retrieves and applies the preprocessor if available.

* Compute Churn Probability

   - Uses predict_proba if available; otherwise, uses predict.

* Generate SHAP Values

   - Creates a SHAP explainer for the classifier.

   - Computes feature contributions (shap_values) for the given customer.

   - Handles dimension mismatches and missing features gracefully.

* Prepare Feature DataFrame

   - Maps raw features to readable names using FEATURE_LABELS.

   - Combines feature name, SHAP value, and actual customer value.

* Identify Key Factors

   - Positive SHAP values → Risk factors (increase churn probability).

   - Negative SHAP values → Protective factors (reduce churn probability).

   - Extracts top N (default: 3) of each.

* Build Explanation Messages

   - Creates natural-language explanations such as:
   - “Tenure = 3 months → increases churn risk”
   - “Two-year contract → reduces churn risk”

### Feature Label Mapping

FEATURE_LABELS provides human-friendly display names for technical column names.

| Feature Key               | Label                     |
| ------------------------- | ------------------------- |
| `MonthlyCharges`          | Monthly Charges           |
| `TechSupportGapTenure`    | Tech Support Gap (months) |
| `Contract_Month-to-month` | Contract = Month-to-month |


### Inputs

| Parameter         | Type        | Default | Description                                                           |
| ----------------- | ----------- | ------- | --------------------------------------------------------------------- |
| `model`           | `object`    | —       | Trained model or pipeline (must support `predict_proba` or `predict`) |
| `customer_data`   | `DataFrame` | —       | Single-customer data (1-row DataFrame)                                |
| `background_data` | `DataFrame` | `None`  | Optional dataset for SHAP background reference                        |
| `top_n`           | `int`       | `3`     | Number of top risk/protective factors to extract                      |

### Output
| Key                  | Type        | Description                                  |
| -------------------- | ----------- | -------------------------------------------- |
| `probability`        | `float`     | Predicted churn probability for the customer |
| `risk_factors`       | `list[str]` | Text descriptions of top risk features       |
| `protective_factors` | `list[str]` | Text descriptions of top protective features |
| `top_risks`          | `DataFrame` | SHAP values for top risk factors             |
| `top_protective`     | `DataFrame` | SHAP values for top protective factors       |


# explain_shap.py

### Purpose

* Generates SHAP-based explanations for a trained ML model.

* Creates both global (summary) and local (waterfall) explanation plots.

* Supports Logistic Regression, tree-based models, and pipelines with preprocessing.

### Main function

generate_shap(
    saved_model_path: str,
    csv_path: str,
    target_col="Churn",
    output_dir="assets",
    sample_for_local=None,
    max_rows_for_global=500,
    top_k_features=20,
    all_features=False
)



### Description

This script provides model interpretability using SHAP:

   * Loads a trained model/pipeline (.joblib).

   * Loads dataset (.csv or .xlsx) and separates target column if present.

   * Preprocesses features (pipeline or one-hot encoding).

   * Reduces rows for faster global SHAP computation.

   * Generates global feature importance plot (summary).

   * Generates local explanation for a specific customer (waterfall).

   * Saves plots to the output_dir.


### Workflow

   * Load Model and Data

      - Load trained model (joblib.load)

      - Read dataset (pandas.read_csv / pd.read_excel)

   * Preprocess Features

      - Handles pipeline preprocessing (preprocessor)

      - Converts data to numeric matrix suitable for SHAP

   * Global SHAP Computation

      - Limits rows to max_rows_for_global for efficiency

      - Uses:

         * Logistic Regression: coefficient-based SHAP

         * Tree models: shap.TreeExplainer

         * Other models: shap.Explainer

   * Feature Selection

      - Shows top-k features (top_k_features) unless all_features=True

   * Plot and Save Visuals

      - Global Summary Plot → shap_summary.png

      - Local Waterfall Plot (if sample_for_local provided) → shap_local_<row>.png

### Inputs
| Parameter             | Type           | Default    | Description                              |
| --------------------- | -------------- | ---------- | ---------------------------------------- |
| `saved_model_path`    | `str`          | —          | Path to saved model/pipeline (`.joblib`) |
| `csv_path`            | `str`          | —          | Path to dataset (`.csv` or `.xlsx`)      |
| `target_col`          | `str`          | `"Churn"`  | Name of target column                    |
| `output_dir`          | `str`          | `"assets"` | Directory to save plots                  |
| `sample_for_local`    | `int` or `str` | `None`     | Index of customer for local explanation  |
| `max_rows_for_global` | `int`          | `500`      | Max rows for global SHAP summary         |
| `top_k_features`      | `int`          | `20`       | Limit to top-k features for global SHAP  |
| `all_features`        | `bool`         | `False`    | Show all features instead of top-k       |

### Outputs

Saved Files (in output_dir)

   - shap_summary.png → Global SHAP summary plot

   - shap_local_<row>.png → Local SHAP waterfall plot for the sample index

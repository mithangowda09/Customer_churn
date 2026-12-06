# data_utils.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Tuple, List

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def build_preprocessor(df: pd.DataFrame, target_col: str = "churn"):
    """
    Build a ColumnTransformer preprocessor:
      - numeric: median impute + standard scale
      - categorical: constant impute + onehot (ignore unknown)
    Returns the preprocessor and lists of columns used.
    """
    # Basic column type inference
    cols = df.columns.tolist()
    if target_col not in cols:
        raise ValueError(f"target_col {target_col} not in dataframe columns")
    feature_cols = [c for c in cols if c != target_col]

    # Heuristics: numeric columns are those with numeric dtype
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Define small pipelines
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])


    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ], remainder="drop")

    return preprocessor, numeric_cols, categorical_cols

def get_feature_names(preprocessor: ColumnTransformer, numeric_cols: List[str], categorical_cols: List[str]) -> List[str]:
    """
    After preprocessor is fit, get the output feature names (for shap/interpretability).
    """
    # scikit-learn >=1.0 supports get_feature_names_out; for ColumnTransformer we combine names
    # numeric output names are numeric_cols (scaled)
    num_names = numeric_cols
    # categorical: get categories from the OneHotEncoder
    # Access onehot encoder via preprocessor.named_transformers_["cat"].named_steps["onehot"]
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        ohe_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
    except Exception:
        # Fallback: just use categorical_cols as placeholders
        ohe_feature_names = categorical_cols
    return num_names + ohe_feature_names

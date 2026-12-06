import streamlit as st
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from train import train_and_save
from evaluate import evaluate
from explain_shap import generate_shap
from create_sample_data import create_telco_like
from explain_churn import explain_churn  # custom SHAP explain
from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode
from io import BytesIO
import time

# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")

# -------------------------
# CSS for cards & dashboard
# -------------------------
st.markdown("""
<style>
/* App Bar */
.app-bar {
    width: 100%;
    background: linear-gradient(90deg,#1f4037,#99f2c8);
    padding: 18px;
    color: white;
    font-size: 32px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 15px;
    border-radius: 0 0 15px 15px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    margin-bottom: 25px;
}

div.stButton > button {
    height: 140px !important;
    width: 100% !important;
    border-radius: 20px !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    color: white !important;
    background: linear-gradient(135deg, #667eea, #764ba2);
    border: none !important;
    cursor: pointer;
    display: flex;
    justify-content: center;
    align-items: center;
    transition: transform 0.3s, box-shadow 0.3s;
}
div.stButton > button:hover {
    transform: translateY(-5px);
    box-shadow: 0px 10px 25px rgba(0,0,0,0.25);
}
div.stButton > button[data-card="0"] { background: linear-gradient(135deg,#f7971e,#ffd200);}
div.stButton > button[data-card="1"] { background: linear-gradient(135deg,#56ab2f,#a8e063);}
div.stButton > button[data-card="2"] { background: linear-gradient(135deg,#e53935,#e35d5b);}
div.stButton > button[data-card="3"] { background: linear-gradient(135deg,#6a11cb,#2575fc);}
div.stButton > button[data-card="4"] { background: linear-gradient(135deg,#ff416c,#ff4b2b);}
div.stButton > button[data-card="5"] { background: linear-gradient(135deg,#00c6ff,#0072ff);}

/* KPI Cards */
.kpi-card {
    background: #ffffff;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 15px;
}
.kpi-card h2 { font-size: 26px; color:#34495e;}
.kpi-card p { font-size: 16px; color:#7f8c8d;}

/* Section Titles */
.section-title {
    font-size: 28px;
    font-weight: 700;
    color: #2c3e50;
    margin-bottom: 15px;
    border-bottom: 3px solid #1f4037;
    display: inline-block;
    padding-bottom: 5px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# App Bar
# -------------------------
st.markdown('<div class="app-bar">📡 Telecom Churn Explorer</div>', unsafe_allow_html=True)

# -------------------------
# Session state
# -------------------------
if "df" not in st.session_state:
    st.session_state["df"] = None
if "active_card" not in st.session_state:
    st.session_state["active_card"] = None

# Configure access keys with the CHURN_ACCESS_KEYS environment variable
# (comma-separated), or with Streamlit secrets as `access_keys = ["..."]`.
VALID_KEYS = [key.strip() for key in os.getenv("CHURN_ACCESS_KEYS", "").split(",") if key.strip()]
try:
    VALID_KEYS.extend(st.secrets.get("access_keys", []))
except Exception:
    pass

access_key = st.query_params.get("key")
# -------------------------
# Card definitions
# -------------------------
actions = [
    "Predict for New Customers",
    "Load & Evaluate Model",
    "Explain (SHAP)",
    "Create Sample Data",
    "Upload & Preview Data",
    "Train Models" if access_key in VALID_KEYS else "Trained Models",
]

icons = ["🛠️","📤","🤖","📊","🔍","🚀"]

# Map cards to whether they require special access
card_access = {
    "Create Sample Data": True,
    "Upload & Preview Data": True,
    "Train Models": True,          # restricted
    "Load & Evaluate Model": False, # restricted
    "Explain (SHAP)": False,        # restricted
    "Predict for New Customers": False
}


TARGET_COL = "Churn"
MODEL_DIR = "saved_models"
ASSETS_DIR = "assets"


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


# -------------------------
# Helper Functions
# -------------------------
def show_monthly_charges_reference():
    st.markdown("### 💰 Monthly Charges per Service (Reference)")
    charges_reference = {
        "PhoneService": "₹150",
        "MultipleLines": "₹100",
        "InternetService_DSL": "₹400",
        "InternetService_Fiber optic": "₹700",
        "OnlineSecurity": "₹120",
        "OnlineBackup": "₹100",
        "DeviceProtection": "₹150",
        "TechSupport": "₹200",
        "StreamingTV": "₹250",
        "StreamingMovies": "₹250",
    }
    charges_df = pd.DataFrame(list(charges_reference.items()), columns=["Service", "Monthly Charge (INR)"])
    charges_df.index = range(1, len(charges_df)+1)
    charges_df.index.name = "S.No"
    st.table(charges_df)
    st.caption("These charges were used internally for generating sample data.")

# def preview_data(df, slider_key="preview_rows", noColumns=False):
#     num_rows = st.slider("Rows to preview", min_value=10, max_value=len(df), value=200, step=10, key=slider_key)
#     df_preview = df.head(num_rows).copy()
#     df_preview.index = range(1, len(df_preview)+1)
#     df_preview.index.name = "S.No"
#     st.dataframe(df_preview, use_container_width=True)
#     if not noColumns:
#         st.write("Columns:", df.columns.tolist())

def preview_data(df, slider_key="preview_rows", noColumns=False):   
   # Dynamically determine the max rows available
    total_rows = len(df)
    
    # If there is only 1 row (Single Customer), don't show the slider at all
    if total_rows <= 1:
        df_preview = df.copy()
        num_rows = total_rows
    else:
        # Adjust slider bounds so min_value is never greater than max_value
        # If total_rows < 10, we set min_value to 1
        min_val = min(10, total_rows)
        max_val = total_rows
        
        num_rows = st.slider(
            "Rows to preview", 
            min_value=min_val, 
            max_value=max_val, 
            value=min(200, total_rows), 
            step=1 if total_rows < 20 else 10, 
            key=slider_key
        )
        df_preview = df.head(num_rows).copy()
    
    # Reset index for display
    df_preview.index = range(1, len(df_preview)+1)
    df_preview.index.name = "S.No"
    
    # -------------------------
    # Configure AgGrid
    # -------------------------
    gb = GridOptionsBuilder.from_dataframe(df_preview)
    
    # Enable horizontal scroll
    gb.configure_grid_options(domLayout='normal', suppressHorizontalScroll=False)
    
    # Tooltips for specific columns
    for col in ["Top Churn Reasons", "Protective Factors"]:
        if col in df_preview.columns:
            # Replace semicolons with line breaks for better readability
            df_preview[col + "_tooltip"] = df_preview[col].apply(
                lambda x: "\n".join([i.strip() for i in str(x).split(";")]) if pd.notnull(x) else ""
            )
            gb.configure_column(
                col, 
                tooltipField=col + "_tooltip",
                tooltipComponent="customTooltip"
            )


    # Custom JS tooltip component
    custom_tooltip = """
    function CustomTooltip() {}
    CustomTooltip.prototype.init = function(params) {
        this.eGui = document.createElement('div');
        this.eGui.style.whiteSpace = 'pre-line';  // preserves line breaks
        this.eGui.innerHTML = params.value;
    };
    CustomTooltip.prototype.getGui = function() { return this.eGui; };
    """

    # Sidebar filters
    gb.configure_side_bar()  # Filters & export options
    
    # Other options
    gb.configure_grid_options(
        enableRangeSelection=True,
        enableBrowserTooltips=True,
        animateRows=True,
        enableCellTextSelection=True,
        suppressMovableColumns=False
    )
    
    gridOptions = gb.build()
    
    # Display the grid
    AgGrid(
        df_preview,
        gridOptions=gridOptions,
        enable_enterprise_modules=True,
        fit_columns_on_grid_load=False,
        theme='light',  # or 'blue', 'fresh', etc.
        allow_unsafe_jscode=True,
        height=400,
        width='100%',
        custom_js={"customTooltip": custom_tooltip},
    )
    
    # -------------------------
    # Download / Export button
    # -------------------------
    to_download = df_preview.copy()
    buffer = BytesIO()
    to_download.to_excel(buffer, index=False)
    buffer.seek(0)
    st.download_button(
        label="💾 Download as Excel",
        data=buffer,
        file_name="preview_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_{int(time.time()*1000)}"
    )
    
    if not noColumns:
        st.write("Columns:", df.columns.tolist())



def show_kpi_cards(df, target_col="Churn"):
    # --------------------------
    # Compute KPI values
    # --------------------------
    total_customers = len(df)
    churned = df[target_col].isin([1, "Yes", "Churn", True]).sum() if target_col in df else 0
    non_churned = total_customers - churned
    avg_monthly = df["MonthlyCharges"].mean() if "MonthlyCharges" in df else "N/A"

    # --------------------------
    # Custom CSS for centered KPI cards
    # --------------------------
    st.markdown("""
        <style>
        .kpi-container {
            display: flex;
            justify-content: center; /* centers horizontally */
            align-items: center;     /* centers vertically */
            gap: 30px;               /* spacing between cards */
            flex-wrap: wrap;         /* wrap on small screens */
            margin-top: 20px;
        }
        .kpi-card {
            background: #ffffff;
            border-radius: 20px;
            padding: 20px 40px;
            text-align: center;
            box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
            transition: transform 0.2s ease;
        }
        .kpi-card:hover {
            transform: translateY(-5px);
        }
        .kpi-card p {
            font-size: 18px;
            color: #555;
            margin-bottom: 5px;
        }
        .kpi-card h2 {
            font-size: 32px;
            color: #1E88E5;
            margin: 0;
        }
        </style>
    """, unsafe_allow_html=True)

    # --------------------------
    # Render KPI cards
    # --------------------------
    st.markdown(
        f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <p>Total Customers</p>
                <h2>{total_customers}</h2>
            </div>
            <div class="kpi-card">
                <p>Churned</p>
                <h2>{churned}</h2>
            </div>
            <div class="kpi-card">
                <p>Non-Churn</p>
                <h2>{non_churned}</h2>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# Filter allowed cards based on key
if access_key in VALID_KEYS:
    allowed_actions = actions
else:
    allowed_actions = [a for a in actions if not card_access.get(a, False)]


# -------------------------
# Render Cards as Buttons
# -------------------------
st.markdown("### Select Action", unsafe_allow_html=True)
cols_per_row = 3
for i in range(0, len(allowed_actions), cols_per_row):
    cols = st.columns(cols_per_row)
    for j, action_name in enumerate(allowed_actions[i:i+cols_per_row]):
        idx = i + j
        with cols[j]:
            btn = st.button(f"{icons[idx]} {action_name}", key=f"card_{idx}")
            # Inject data-card attribute for CSS
            st.markdown(f"""
                <script>
                const btn = window.parent.document.querySelectorAll('button[kind="primary"]')[{idx}];
                if(btn) btn.setAttribute('data-card', '{idx}');
                </script>
            """, unsafe_allow_html=True)
            if btn:
                st.session_state["active_card"] = action_name


# -------------------------
# Functional Sections
# -------------------------
active = st.session_state.get("active_card", None)

# -------------------------
# 1️⃣ Create Sample Data
# -------------------------
if active == "Create Sample Data":
    st.header("🛠️ Create Sample Dataset")
    n = st.slider("Number of rows", min_value=200, max_value=20000, value=2000, step=200)
    if st.button("Create CSV", key="create_sample"):
        filename = "sample_telco_churn.csv"
        create_telco_like(n=n, filename=filename)
        df = pd.read_csv(filename)
        st.session_state["df"] = df
        st.session_state["data_file"] = filename
        st.success(f"✅ Sample CSV created: {filename}")
    if st.session_state["df"] is not None:
        df = st.session_state["df"]
        show_kpi_cards(df, TARGET_COL)
        preview_data(df)
        show_monthly_charges_reference()

# -------------------------
# 2️⃣ Upload & Preview Data
# -------------------------
elif active == "Upload & Preview Data":
    st.header("📤 Upload Dataset")
    uploaded = st.file_uploader("Upload CSV/Excel", type=["csv","xlsx","xls"])
    if uploaded is not None:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
        st.session_state["df"] = df
        st.session_state["data_file"] = uploaded.name
        st.success("✅ Dataset uploaded.")
    elif st.session_state["df"] is not None:
        df = st.session_state["df"]
        st.info("Using previously loaded dataset.")
    else:
        df = None
        st.warning("No dataset uploaded yet.")

    if df is not None:
        show_kpi_cards(df, TARGET_COL)
        preview_data(df)
        show_monthly_charges_reference()

# -------------------------
# 3️⃣ Train Models
# -------------------------
elif active == "Train Models" or active == "Trained Models":
    if access_key in VALID_KEYS:
        st.header("🤖 Train Models")
        if st.session_state["df"] is None:
            st.error("❌ No dataset available. Upload or create dataset first.")
        else:
            if st.button("Start Training"):
                with st.spinner("Training..."):
                    temp_file = "temp_train.csv"
                    st.session_state["df"].to_csv(temp_file, index=False)
                    models_info, preproc = train_and_save(temp_file, target_col=TARGET_COL, output_dir=MODEL_DIR)
                    st.session_state["df"].to_csv(os.path.join(MODEL_DIR, "training_data.csv"), index=False)
                st.success(f"✅ Training finished. Models saved in {MODEL_DIR}")
                st.write("Saved models:")
                for f in os.listdir(MODEL_DIR):
                    st.write(f)
                
    # -------------------------
    # Display trained models and accuracy
    # -------------------------
    st.subheader("📊 Trained Models & Accuracy (AUC)")
    summary_file = os.path.join("assets", "summary_auc.csv")
    if os.path.exists(summary_file):
        summary_df = pd.read_csv(summary_file, index_col=0)
        summary_df = summary_df.T  # transpose for better view
        st.dataframe(summary_df)
    else:
        st.warning("Summary file not found.")


# -------------------------
# 4️⃣ Load & Evaluate Model
# -------------------------
elif active == "Load & Evaluate Model":
    st.header("📊 Load & Evaluate Model")
    # if st.session_state["df"] is None:
    #     st.error("❌ No dataset available.")
    train_data_path = os.path.join(MODEL_DIR, "training_data.csv")

    if not os.path.exists(train_data_path):
        st.error("❌ Training dataset (train_data.csv) not found.")
    else:
        available_models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")]
        if not available_models:
            st.error("No trained models found.")
        else:
            model_file = st.selectbox("Select a model", available_models)
            model_path = os.path.join(MODEL_DIR, model_file)
            if st.button("Evaluate Model"):
                with st.spinner("Evaluating..."):
                    evaluate(model_path, train_data_path, target_col=TARGET_COL, output_dir=ASSETS_DIR)
                st.success("✅ Evaluation done!")

                # --- Existing charts ---
                roc_path = os.path.join(ASSETS_DIR, "eval_roc.png")
                cm_path = os.path.join(ASSETS_DIR, "eval_confusion.png")
                if os.path.exists(roc_path):
                    st.image(roc_path, caption="ROC Curve")
                if os.path.exists(cm_path):
                    st.image(cm_path, caption="Confusion Matrix")

                # --- New evaluation charts ---
                pr_path = os.path.join(ASSETS_DIR, "eval_pr_curve.png")
                proba_path = os.path.join(ASSETS_DIR, "eval_proba_distribution.png")
                fi_path = os.path.join(ASSETS_DIR, "eval_feature_importance.png")

                if os.path.exists(pr_path):
                    st.image(pr_path, caption="Precision-Recall Curve")
                if os.path.exists(proba_path):
                    st.image(proba_path, caption="Predicted Probability Distribution")
                if os.path.exists(fi_path):
                    st.image(fi_path, caption="Top Feature Importances")

                # --- Existing churn distribution chart ---
                df = pd.read_csv(train_data_path)
                if TARGET_COL in df.columns:
                    churn_counts = df[TARGET_COL].value_counts()
                    fig, ax = plt.subplots(figsize=(3, 3))  # small figure
                    churn_counts.plot(
                        kind="pie",
                        autopct='%1.1f%%',
                        ax=ax,
                        startangle=90,
                        textprops={"fontsize": 9}
                    )
                    ax.set_ylabel("")
                    ax.set_title("Churn Distribution", fontsize=11)
                    fig.tight_layout()  # ensures everything fits in figure

                    st.pyplot(fig, use_container_width=False)  # prevents stretching


# -------------------------
# 4️⃣ Load & Evaluate Model
# -------------------------
elif active == "Load & Evaluate Model1":
    st.header("📊 Load & Evaluate Model")
    # if st.session_state["df"] is None:
    #     st.error("❌ No dataset available.")
    train_data_path = os.path.join(MODEL_DIR, "training_data.csv")

    if not os.path.exists(train_data_path):
        st.error("❌ Training dataset (train_data.csv) not found.")
    else:
        available_models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")]
        if not available_models:
            st.error("No trained models found.")
        else:
            model_file = st.selectbox("Select a model", available_models)
            model_path = os.path.join(MODEL_DIR, model_file)
            if st.button("Evaluate Model"):
                # df = st.session_state["df"]
                # temp_file = "temp_eval.csv"
                # df.to_csv(temp_file, index=False)
                with st.spinner("Evaluating..."):
                    evaluate(model_path, train_data_path, target_col=TARGET_COL, output_dir=ASSETS_DIR)
                st.success("✅ Evaluation done!")
                roc_path = os.path.join(ASSETS_DIR, "eval_roc.png")
                cm_path = os.path.join(ASSETS_DIR, "eval_confusion.png")
                if os.path.exists(roc_path):
                    st.image(roc_path, caption="ROC Curve")
                if os.path.exists(cm_path):
                    st.image(cm_path, caption="Confusion Matrix")
                
                df = pd.read_csv(train_data_path)
                if TARGET_COL in df.columns:
                    churn_counts = df[TARGET_COL].value_counts()
                    fig, ax = plt.subplots(figsize=(3, 3))  # small figure
                    churn_counts.plot(
                        kind="pie",
                        autopct='%1.1f%%',
                        ax=ax,
                        startangle=90,
                        textprops={"fontsize": 9}
                    )
                    ax.set_ylabel("")
                    ax.set_title("Churn Distribution", fontsize=11)
                    fig.tight_layout()  # ensures everything fits in figure

                    st.pyplot(fig, use_container_width=False)  # prevents stretching


# -------------------------
# 5️⃣ Explain (SHAP)
# -------------------------
elif active == "Explain (SHAP)":
    st.header("🔍 Explain Model (SHAP)")
    # if st.session_state["df"] is None:
    #     st.error("❌ No dataset available.")
    train_data_path = os.path.join(MODEL_DIR, "training_data.csv")

    if not os.path.exists(train_data_path):
        st.error("❌ Training dataset (train_data.csv) not found.")
    else:
        available_models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")]
        if not available_models:
            st.error("No trained models found.")
        else:
            model_file = st.selectbox("Select model for SHAP", available_models)
            model_path = os.path.join(MODEL_DIR, model_file)
            # sample_idx = st.text_input("Optional sample index for local explanation", "")
            if st.button("Generate SHAP"):
                # df = st.session_state["df"]
                # temp_file = "temp_shap.csv"
                # df.to_csv(temp_file, index=False)
                with st.spinner("Computing SHAP..."):
                    generate_shap(model_path, train_data_path, target_col=TARGET_COL,
                                  output_dir=ASSETS_DIR, sample_for_local=None)
                st.success("✅ SHAP computed!")
                summary_img = os.path.join(ASSETS_DIR, "shap_summary.png")
                if os.path.exists(summary_img):
                    st.image(summary_img, caption="SHAP summary (global)")

# -------------------------
# 6️⃣ Predict for New Customers (Tabs)
# -------------------------
elif active == "Predict for New Customers":
    st.header("🚀 Predict Churn for New Customers")

    available_models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")]
    if not available_models:
        st.error("No trained models found.")
    else:
        model_file = st.selectbox("Select model for prediction", available_models)
        model_path = os.path.join(MODEL_DIR, model_file)
        model = joblib.load(model_path)

        tab_upload, tab_form = st.tabs(["Upload Customer File", "Single Customer Form"])

        # -------------------------
        # Tab 1: Upload CSV/Excel
        # -------------------------
        with tab_upload:
            uploaded_file = st.file_uploader("Upload CSV/Excel", type=["csv","xlsx","xls"], key="upload_tab")
            upload_df = None
            if uploaded_file:
                if uploaded_file.name.endswith(".csv"):
                    upload_df = pd.read_csv(uploaded_file)
                else:
                    upload_df = pd.read_excel(uploaded_file)
                st.session_state["upload_data"] = upload_df
                st.session_state["upload_file_name"] = uploaded_file.name
                st.success(f"✅ Loaded new customer data from: {uploaded_file.name}")
            elif st.session_state.get("upload_data") is not None:
                upload_df = st.session_state["upload_data"]
                st.info(f"Using previously uploaded file: {st.session_state.get('upload_file_name')}")

            if upload_df is not None:
                st.write("### Preview Data for Prediction")
                preview_data(upload_df, slider_key="upload_preview")

                if st.button("Predict Churn for Uploaded File"):
                    try:
                        background_sample = pd.read_csv(os.path.join(MODEL_DIR, "training_data.csv")).sample(n=100, random_state=42)
                        churn_preds, churn_probas, top_risks_list, protective_list = [], [], [], []

                        for idx in range(len(upload_df)):
                            row = upload_df.iloc[[idx]]
                            pred_raw = model.predict(row)[0]
                            proba = model.predict_proba(row)[0][1]
                            churn_preds.append("Churn" if pred_raw in (1,"Yes","Churn",True) else "No Churn")
                            churn_probas.append(proba)

                            res = explain_churn(model, row, background_data=background_sample, top_n=3)
                            top_risks_list.append("; ".join(res.get("risk_factors", [])))
                            protective_list.append("; ".join(res.get("protective_factors", [])))

                        upload_df["Churn"] = churn_preds
                        upload_df["Churn Probability"] = [f"{p*100:.1f}%" for p in churn_probas]
                        upload_df["Top Churn Reasons"] = top_risks_list
                        upload_df["Protective Factors"] = protective_list
                        st.session_state["prediction_result"] = upload_df

                        st.success("✅ Predictions completed!")
                        prediction_result = st.session_state["prediction_result"]
            

                        # Download button
                        # output_file = "predicted_upload.xlsx"
                        # upload_df.to_excel(output_file, index=False)
                        # with open(output_file,"rb") as f:
                        #     st.download_button("📥 Download Predictions", f, file_name=output_file)
                    except Exception as e:
                        st.error(f"❌ Prediction failed: {e}")

                if st.session_state.get("prediction_result") is not None:
                    st.write("### Prediction Results")
                    result_df = st.session_state["prediction_result"]
                    show_kpi_cards(result_df, target_col="Churn")
                    preview_data(result_df, slider_key="upload_pred_preview")

        # -------------------------
        # Tab 2: Single Customer Form
        # -------------------------
        with tab_form:
            form_input = {}
            for col, label in FEATURE_LABELS.items():
                if col in ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"] or col.endswith("GapTenure"):
                    form_input[col] = st.number_input(label, min_value=0, max_value=10000, value=0, key=f"form_{col}")
                elif col.startswith("Contract_") or col.startswith("InternetService_"):
                    continue
                else:
                    form_input[col] = st.text_input(label, value="", key=f"form_{col}")
            form_df = pd.DataFrame([form_input])
            st.session_state["form_data"] = form_df

            if st.button("Predict Churn for Single Customer"):
                try:
                    background_sample = pd.read_csv(os.path.join(MODEL_DIR, "training_data.csv")).sample(n=100, random_state=42)
                    pred_raw = model.predict(form_df)[0]
                    proba = model.predict_proba(form_df)[0][1]
                    pred_label = "Churn" if pred_raw in (1,"Yes","Churn",True) else "No Churn"
                    res = explain_churn(model, form_df, background_data=background_sample, top_n=3)

                    form_df["Churn"] = [pred_label]
                    form_df["Churn Probability"] = [f"{proba*100:.1f}%"]
                    form_df["Top Churn Reasons"] = ["; ".join(res.get("risk_factors", []))]
                    form_df["Protective Factors"] = ["; ".join(res.get("protective_factors", []))]
                    st.session_state["form_pred"] = form_df

                    st.success("✅ Prediction completed!")
                    show_kpi_cards(form_df, target_col="Churn")
                    preview_data(form_df, slider_key="single_pred_preview", noColumns=True)

                    # Download
                    # output_file_form = "predicted_form.xlsx"
                    # form_df.to_excel(output_file_form, index=False)
                    # with open(output_file_form,"rb") as f:
                    #     st.download_button("📥 Download Prediction", f, file_name=output_file_form)
                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")

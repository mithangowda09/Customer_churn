import pandas as pd
import numpy as np

def create_telco_like(n=2000, filename="sample_telco_churn.csv", seed=42):
    np.random.seed(seed)
    
    df = pd.DataFrame()
    df["customerID"] = ["CUST{:06d}".format(i) for i in range(n)]
    
    # Demographics
    df["gender"] = np.random.choice(["Male", "Female"], size=n)
    df["SeniorCitizen"] = np.random.choice([0, 1], size=n, p=[0.84, 0.16])
    df["Partner"] = np.random.choice(["Yes", "No"], size=n)
    df["Dependents"] = np.random.choice(["Yes", "No"], size=n, p=[0.3, 0.7])
    
    # Tenure (1–72 months)
    df["tenure"] = np.random.randint(1, 73, size=n)
    
    # Services
    df["PhoneService"] = np.random.choice(["Yes", "No"], size=n, p=[0.9, 0.1])
    df["MultipleLines"] = np.where(df["PhoneService"]=="No", "No phone service",
                                   np.random.choice(["Yes", "No"], size=n))
    
    df["InternetService"] = np.random.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.4, 0.5, 0.1])
    df["OnlineSecurity"] = np.where(df["InternetService"]=="No", "No internet service",
                                    np.random.choice(["Yes", "No"], size=n))
    df["OnlineBackup"] = np.where(df["InternetService"]=="No", "No internet service",
                                  np.random.choice(["Yes", "No"], size=n))
    df["DeviceProtection"] = np.where(df["InternetService"]=="No", "No internet service",
                                      np.random.choice(["Yes", "No"], size=n))
    df["TechSupport"] = np.where(df["InternetService"]=="No", "No internet service",
                                 np.random.choice(["Yes", "No"], size=n))
    df["StreamingTV"] = np.where(df["InternetService"]=="No", "No internet service",
                                 np.random.choice(["Yes", "No"], size=n))
    df["StreamingMovies"] = np.where(df["InternetService"]=="No", "No internet service",
                                     np.random.choice(["Yes", "No"], size=n))
    
    # Contract & billing
    df["Contract"] = np.random.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.6, 0.2, 0.2])
    df["PaperlessBilling"] = np.random.choice(["Yes", "No"], size=n, p=[0.6, 0.4])
    df["PaymentMethod"] = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n
    )
    
    # ---- Monthly charges reference (INR) ----
    charges_reference = {
        "PhoneService": 150,
        "MultipleLines": 100,
        "InternetService_DSL": 400,
        "InternetService_Fiber optic": 700,
        "OnlineSecurity": 120,
        "OnlineBackup": 100,
        "DeviceProtection": 150,
        "TechSupport": 200,
        "StreamingTV": 250,
        "StreamingMovies": 250
    }

    # ---- Compute MonthlyCharges ----
    monthly_charges = []
    for i, row in df.iterrows():
        total = 0
        if row["PhoneService"]=="Yes":
            total += charges_reference["PhoneService"]
            if row["MultipleLines"]=="Yes":
                total += charges_reference["MultipleLines"]
        if row["InternetService"]=="DSL":
            total += charges_reference["InternetService_DSL"]
        elif row["InternetService"]=="Fiber optic":
            total += charges_reference["InternetService_Fiber optic"]
        for addon in ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]:
            if row[addon]=="Yes":
                total += charges_reference[addon]
        monthly_charges.append(total)
    df["MonthlyCharges"] = monthly_charges

    # ---- Compute TotalCharges ----
    df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"] + np.random.uniform(-50, 50, size=n)).round(2)
    df["TotalCharges"] = df["TotalCharges"].clip(lower=0.0)
    
    # ---- Compute gap tenure columns for services ----
    services = ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup",
                "DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
    for svc in services:
        gap_col = svc + "GapTenure"
        df[gap_col] = np.where(df[svc]=="Yes", 0, np.random.randint(1, df["tenure"] + 1))
    
    # ---- Target Churn ----
    churn_prob = (
        (df["Contract"]=="Month-to-month").astype(int) * 0.4 +
        (df["InternetService"]=="Fiber optic").astype(int) * 0.2 +
        (df["tenure"] < 12).astype(int) * 0.3 +
        (df["MonthlyCharges"] > 800).astype(int) * 0.2
    )
    churn_prob = np.clip(churn_prob, 0, 1)
    df["Churn"] = np.where(np.random.rand(n) < churn_prob, "Yes", "No")
    
    # ---- Save CSV ----
    df.to_csv(filename, index=False)
    print(f"✅ Sample Telco-like data written to {filename} with gap tenure columns for services.")

if __name__ == "__main__":
    create_telco_like()

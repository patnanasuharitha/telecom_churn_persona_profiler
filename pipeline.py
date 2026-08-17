"""
Topic 16: Telecom Churn Driver Discovery & Persona Profiler
Full pipeline: clean -> EDA -> cluster (personas) -> classify (churn) -> save model
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import json
import os

CHARTS = "charts"
MODELS = "models"
os.makedirs(CHARTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

# ---------------------------------------------------------------
# Phase 2-3: Load + Clean
# ---------------------------------------------------------------
df = pd.read_csv("data/Telco-Customer-Churn.csv")

df.drop_duplicates(inplace=True)

# TotalCharges has 11 blank strings (all tenure==0, brand-new customers) -> coerce & fill 0
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

customer_ids = df["customerID"]
df.drop("customerID", axis=1, inplace=True)

print(f"Cleaned shape: {df.shape}")

# ---------------------------------------------------------------
# Phase 5: EDA (saved as PNGs for the report)
# ---------------------------------------------------------------
plt.figure(figsize=(5, 4))
df["Churn"].value_counts().plot(kind="bar", color=["#2E7D32", "#C62828"])
plt.title("Churn Distribution")
plt.xlabel("Churn"); plt.ylabel("Customers"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{CHARTS}/01_churn_distribution.png", dpi=120); plt.close()

plt.figure(figsize=(5, 4))
df["gender"].value_counts().plot(kind="bar", color="#1565C0")
plt.title("Gender Distribution")
plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{CHARTS}/02_gender_distribution.png", dpi=120); plt.close()

plt.figure(figsize=(6, 4))
df["Contract"].value_counts().plot(kind="bar", color="#EF6C00")
plt.title("Contract Type Distribution")
plt.xticks(rotation=20)
plt.tight_layout(); plt.savefig(f"{CHARTS}/03_contract_type.png", dpi=120); plt.close()

plt.figure(figsize=(6, 4))
plt.hist(df["MonthlyCharges"], bins=30, color="#6A1B9A")
plt.title("Monthly Charges Distribution")
plt.xlabel("Monthly Charges"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(f"{CHARTS}/04_monthly_charges.png", dpi=120); plt.close()

plt.figure(figsize=(6, 4))
plt.hist(df["tenure"], bins=30, color="#00838F")
plt.title("Tenure Distribution (months)")
plt.xlabel("Tenure"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(f"{CHARTS}/05_tenure.png", dpi=120); plt.close()

plt.figure(figsize=(6, 4))
df["InternetService"].value_counts().plot(kind="bar", color="#AD1457")
plt.title("Internet Service Distribution")
plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{CHARTS}/06_internet_service.png", dpi=120); plt.close()

# Churn rate by contract type -- a genuinely useful "driver" chart
plt.figure(figsize=(6, 4))
churn_by_contract = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
churn_by_contract.plot(kind="bar", color="#D32F2F")
plt.title("Churn Rate (%) by Contract Type")
plt.ylabel("Churn Rate (%)"); plt.xticks(rotation=20)
plt.tight_layout(); plt.savefig(f"{CHARTS}/07_churn_rate_by_contract.png", dpi=120); plt.close()

print("EDA charts saved.")

# ---------------------------------------------------------------
# Phase 4: Preprocessing (encode categoricals, scale numerics)
# ---------------------------------------------------------------
df_model = df.copy()

binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df_model[col] = df_model[col].map({"Yes": 1, "No": 0})

df_model["gender"] = df_model["gender"].map({"Male": 0, "Female": 1})
df_model["Churn"] = df_model["Churn"].map({"Yes": 1, "No": 0})

multi_cat_cols = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod"
]
encoders = {}
for col in multi_cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    encoders[col] = le

feature_cols = [c for c in df_model.columns if c != "Churn"]

scaler = StandardScaler()
X_scaled_full = scaler.fit_transform(df_model[feature_cols])

print("Encoding + scaling complete.")

# ---------------------------------------------------------------
# Phase 6: Customer Persona Profiling (K-Means, k=4)
# ---------------------------------------------------------------
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_model["Cluster"] = kmeans.fit_predict(X_scaled_full)
df["Cluster"] = df_model["Cluster"]

cluster_profile = df.groupby("Cluster").agg(
    avg_tenure=("tenure", "mean"),
    avg_monthly_charges=("MonthlyCharges", "mean"),
    avg_total_charges=("TotalCharges", "mean"),
    churn_rate_pct=("Churn", lambda s: round((s == "Yes").mean() * 100, 1)),
    size=("Churn", "count"),
).round(1)
print("\nCluster profile:\n", cluster_profile)

# Rule-based persona naming from the actual cluster stats (not hardcoded guesses)
personas = {}
med_tenure = cluster_profile["avg_tenure"].median()
med_charges = cluster_profile["avg_monthly_charges"].median()
for cid, row in cluster_profile.iterrows():
    if row["churn_rate_pct"] >= cluster_profile["churn_rate_pct"].quantile(0.75):
        name = "High-Risk Customers"
    elif row["avg_monthly_charges"] >= med_charges and row["avg_tenure"] >= med_tenure:
        name = "Premium Loyal Customers"
    elif row["avg_tenure"] >= med_tenure:
        name = "Loyal Customers"
    else:
        name = "Budget / New Customers"
    personas[int(cid)] = name

print("\nPersona labels:", personas)

plt.figure(figsize=(6, 4))
pd.Series({personas[i]: v for i, v in cluster_profile["size"].items()}).plot(kind="bar", color="#3949AB")
plt.title("Customer Persona Distribution")
plt.ylabel("Number of Customers"); plt.xticks(rotation=20, ha="right")
plt.tight_layout(); plt.savefig(f"{CHARTS}/08_persona_distribution.png", dpi=120); plt.close()

# ---------------------------------------------------------------
# Phase 7: Churn Prediction (Decision Tree)
# ---------------------------------------------------------------
X = df_model[feature_cols]
y = df_model["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])

print(f"\nAccuracy: {acc:.4f}")
print("Confusion Matrix:\n", cm)
print(report)

plt.figure(figsize=(4, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xticks([0, 1], ["No", "Yes"]); plt.yticks([0, 1], ["No", "Yes"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
plt.tight_layout(); plt.savefig(f"{CHARTS}/09_confusion_matrix.png", dpi=120); plt.close()

# Feature importance -- these ARE the churn "drivers"
importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
plt.figure(figsize=(7, 5))
importances.head(10).plot(kind="barh", color="#00695C")
plt.title("Top 10 Churn Drivers (Feature Importance)")
plt.gca().invert_yaxis()
plt.tight_layout(); plt.savefig(f"{CHARTS}/10_feature_importance.png", dpi=120); plt.close()

print("\nTop churn drivers:\n", importances.head(10))

# ---------------------------------------------------------------
# Phase 8: Save model + encoders + metadata
# ---------------------------------------------------------------
joblib.dump(clf, f"{MODELS}/decision_tree.pkl")
joblib.dump(kmeans, f"{MODELS}/kmeans.pkl")
joblib.dump(scaler, f"{MODELS}/scaler.pkl")
joblib.dump(encoders, f"{MODELS}/label_encoders.pkl")

metadata = {
    "feature_cols": feature_cols,
    "accuracy": round(acc, 4),
    "personas": personas,
    "cluster_profile": cluster_profile.reset_index().to_dict(orient="records"),
    "top_drivers": importances.head(10).round(4).to_dict(),
}
with open(f"{MODELS}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nModel + metadata saved to models/")

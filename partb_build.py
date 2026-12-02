import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# ==========================================
# STEP 1: LOAD CLEAN DATASETS
# ==========================================

subscribers = pd.read_csv(
    "data/clean/subscribers.csv",
    dtype={"subscriber_id": str}
)

recharges = pd.read_csv(
    "data/clean/recharges.csv",
    dtype={"subscriber_id": str}
)

print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))


# ==========================================
# STEP 2: PREPARE RECHARGE DATA
# ==========================================

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges["status"] = (
    recharges["status"].astype(str).str.lower().str.strip()
)

cutoff = pd.Timestamp("2026-03-31")
start_date = pd.Timestamp("2025-10-01")

# Keep recharge records within the six-month period
recent = recharges[
    (recharges["recharge_date"] >= start_date) &
    (recharges["recharge_date"] <= cutoff)
].copy()


# ==========================================
# STEP 3: CALCULATE THREE RECHARGE FEATURES
# ==========================================

# Count successful and failed recharges
counts = recent.pivot_table(
    index="subscriber_id",
    columns="status",
    values="recharge_id",
    aggfunc="count",
    fill_value=0
)

# Make sure both status columns exist
for col in ["success", "failed"]:
    if col not in counts.columns:
        counts[col] = 0

counts = counts[["success", "failed"]].rename(
    columns={
        "success": "n_success_6m",
        "failed": "n_failed_6m"
    }
)

# Find last successful recharge date
last_success = (
    recharges[
        (recharges["status"] == "success") &
        (recharges["recharge_date"] <= cutoff)
    ]
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

# Join recharge features to subscribers
model_data = subscribers.merge(
    counts,
    on="subscriber_id",
    how="left"
)

model_data["n_success_6m"] = (
    model_data["n_success_6m"].fillna(0).astype(int)
)

model_data["n_failed_6m"] = (
    model_data["n_failed_6m"].fillna(0).astype(int)
)

model_data["last_success_date"] = (
    model_data["subscriber_id"].map(last_success)
)

model_data["recency_days"] = (
    cutoff - model_data["last_success_date"]
).dt.days

print("\nRECHARGE FEATURES CREATED")
print("Subscribers with no successful recharge:",
      model_data["recency_days"].isna().sum())


# ==========================================
# STEP 4: CHECK THE MODELLING TABLE
# ==========================================

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

leakage_features = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

print("\nMODELLING TABLE SHAPE:", model_data.shape)

print("\nNUMERIC FEATURES:", len(numeric_features))
print("CATEGORICAL FEATURES:", len(categorical_features))


# ==========================================
# STEP 5: SPLIT INTO TRAIN, VALIDATION, TEST
# ==========================================

X = model_data.drop(columns=["churned"])
y = model_data["churned"].astype(int)

# First split: 80% train+validation, 20% test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Second split: 75% train, 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

print("\nDATASET SPLIT")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

print("\nCHURNERS IN EACH SET")
print("Training:", y_train.sum())
print("Validation:", y_val.sum())
print("Test:", y_test.sum())


# Save split IDs so later tasks use exactly the same split
import os
os.makedirs("outputs", exist_ok=True)

pd.DataFrame({
    "subscriber_id": X_train["subscriber_id"],
    "set": "train"
}).to_csv("outputs/train_ids.csv", index=False)

pd.DataFrame({
    "subscriber_id": X_val["subscriber_id"],
    "set": "validation"
}).to_csv("outputs/validation_ids.csv", index=False)

pd.DataFrame({
    "subscriber_id": X_test["subscriber_id"],
    "set": "test"
}).to_csv("outputs/test_ids.csv", index=False)

# Save modelling table
model_data.to_csv("outputs/modelling_table.csv", index=False)


# ==========================================
# STEP 6: LEAKAGE EXPERIMENT
# ==========================================

# Convert leakage columns to correct types
X_train["next_cycle_recharge_inr"] = pd.to_numeric(
    X_train["next_cycle_recharge_inr"], errors="coerce"
)

X_val["next_cycle_recharge_inr"] = pd.to_numeric(
    X_val["next_cycle_recharge_inr"], errors="coerce"
)

# Define a function for the leakage experiment
def test_leakage(features, title):

    numeric_cols = [
        col for col in features
        if col in numeric_features + ["next_cycle_recharge_inr"]
    ]

    categorical_cols = [
        col for col in features
        if col in categorical_features + ["closure_request_logged"]
    ]

    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numeric_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train[features], y_train)

    predictions = model.predict(X_val[features])

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions)

    print("\n", title)
    print("Accuracy:", round(accuracy, 3))
    print("Churn F1:", round(f1, 3))


# Features without leakage
clean_features = numeric_features + categorical_features

# Features with leakage
leaky_features = (
    clean_features + leakage_features
)

test_leakage(
    leaky_features,
    "WITH DATA LEAKAGE"
)

test_leakage(
    clean_features,
    "WITHOUT DATA LEAKAGE"
)


# ==========================================
# STEP 7: FINISH
# ==========================================

print("\n================================")
print("MODELLING TABLE AND SPLIT READY")
print("================================")

print("Saved: outputs/modelling_table.csv")
print("Saved: outputs/train_ids.csv")
print("Saved: outputs/validation_ids.csv")
print("Saved: outputs/test_ids.csv")
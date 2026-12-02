import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("outputs", exist_ok=True)

# 1. Load & prepare features (identical to Tasks 2 & 3)
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

succ = rech[rech["status"] == "success"]
fail = rech[rech["status"] == "failed"]

n_success = succ.groupby("subscriber_id").size().rename("n_success_6m")
n_failed = fail.groupby("subscriber_id").size().rename("n_failed_6m")
last_succ = succ.groupby("subscriber_id")["recharge_date"].max()
recency = (pd.Timestamp("2026-03-31") - last_succ).dt.days.rename("recency_days")

df = subs.merge(n_success, on="subscriber_id", how="left")
df = df.merge(n_failed, on="subscriber_id", how="left")
df = df.merge(recency, on="subscriber_id", how="left")

df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)

num_cols = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
    "recency_days",
]
cat_cols = ["city", "plan_id", "payment_mode", "auto_renew"]

y = df["churned"]
df_temp, df_test, y_temp, y_test = train_test_split(
    df, y, test_size=0.20, stratify=y, random_state=42
)
df_train, df_val, y_train, y_val = train_test_split(
    df_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

X_train = df_train[num_cols + cat_cols]
X_val = df_val[num_cols + cat_cols]
X_test = df_test[num_cols + cat_cols]

def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

# ==========================================================
# TASK 5: TUNE WITH CROSS-VALIDATION (TRAIN SET ONLY)
# ==========================================================
print("--- TASK 5: GRIDSEARCH CV ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression Grid (5 combinations -> 25 fits)
lr_pipe = Pipeline([
    ("prep", make_preprocessor()),
    ("clf", LogisticRegression(max_iter=1000)),
])
lr_grid = GridSearchCV(
    lr_pipe,
    param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
    cv=cv,
    scoring="f1",
)
lr_grid.fit(X_train, y_train)
lr_idx = lr_grid.best_index_
print(f"LR Best Params: {lr_grid.best_params_}")
print(f"LR Best CV F1 : {lr_grid.best_score_:.3f} (std {lr_grid.cv_results_['std_test_score'][lr_idx]:.3f})")

# Random Forest Grid (3 * 5 * 3 = 45 combinations -> 225 fits)
rf_pipe = Pipeline([
    ("prep", make_preprocessor()),
    ("clf", RandomForestClassifier(random_state=42)),
])
rf_grid = GridSearchCV(
    rf_pipe,
    param_grid={
        "clf__n_estimators": list((50, 100, 150)),
        "clf__max_depth": list((3, 4, 5, 6, 8)),
        "clf__max_features": list((3, 4, 5)),
    },
    cv=cv,
    scoring="f1",
)
rf_grid.fit(X_train, y_train)
rf_idx = rf_grid.best_index_
print(f"RF Best Params: {rf_grid.best_params_}")
print(f"RF Best CV F1 : {rf_grid.best_score_:.3f} (std {rf_grid.cv_results_['std_test_score'][rf_idx]:.3f})")

# ==========================================================
# TASK 6: COST THRESHOLD (VAL) & SINGLE TEST EVALUATION
# ==========================================================
print("\n--- TASK 6: THRESHOLD & TEST EVALUATION ---")
def best_val_threshold(model):
    probs = model.predict_proba(X_val)[:, 1]
    best_t, best_cost = 0.50, float("inf")
    for t in [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        cost = 1200 * fn + 300 * fp
        if cost < best_cost:
            best_cost, best_t = cost, t
    return best_t, best_cost

best_lr = lr_grid.best_estimator_
best_rf = rf_grid.best_estimator_

rf_t, rf_val_cost = best_val_threshold(best_rf)
lr_t, lr_val_cost = best_val_threshold(best_lr)
print(f"Val Optimal -> RF: threshold={rf_t:.2f}, cost=INR {rf_val_cost:,}")
print(f"Val Optimal -> LR: threshold={lr_t:.2f}, cost=INR {lr_val_cost:,}")

def eval_test(label, model, t):
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    cost = 1200 * fn + 300 * fp
    print(
        f"Test {label} (t={t:.2f}) -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
        f"Prec={precision_score(y_test, preds):.3f}, Rec={recall_score(y_test, preds):.3f}, "
        f"F1={f1_score(y_test, preds):.3f} | Cost=INR {cost:,}"
    )
    return probs

rf_test_probs = eval_test("RF", best_rf, rf_t)
lr_test_probs = eval_test("LR", best_lr, lr_t)
print(f"Reference Policies -> No Action: INR {1200 * y_test.sum():,} | Offer All: INR {300 * (y_test == 0).sum():,}")

# Pick winner strictly using validation cost
if rf_val_cost <= lr_val_cost:
    winner, win_name, win_probs = best_rf, "Random Forest", rf_test_probs
else:
    winner, win_name, win_probs = best_lr, "Logistic Regression", lr_test_probs
print(f"Selected Model: {win_name}")

# ==========================================================
# TASK 7: EXPLAIN, PERSIST & EXPORT SCORES
# ==========================================================
print("\n--- TASK 7: EXPLAIN & SAVE ---")
feat_names = best_rf.named_steps["prep"].get_feature_names_out()
importances = best_rf.named_steps["clf"].feature_importances_
for i in np.argsort(importances)[::-1][:5]:
    print(f"RF Top Feature -> {feat_names[i]}: {importances[i]:.4f}")

coefs = best_lr.named_steps["clf"].coef_[0]
for col in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
    idx = list(feat_names).index(col)
    print(f"LR Coef -> {col}: {coefs[idx]:+.4f}")

# Save & verify reload
joblib.dump(winner, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
assert np.allclose(win_probs, reloaded.predict_proba(X_test)[:, 1])
print("Verified: outputs/churn_model.joblib reloads with identical predictions.")

# Save outputs/test_scores.csv
pd.DataFrame({
    "subscriber_id": df_test["subscriber_id"].values,
    "churn_probability": np.round(win_probs, 6),
    "churned": y_test.values,
}).to_csv("outputs/test_scores.csv", index=False)
print("Saved: outputs/test_scores.csv (480 rows)")

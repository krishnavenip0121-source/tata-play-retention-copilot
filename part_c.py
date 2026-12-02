import os
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)

# Load clean subscribers (Part A) and test scores (Part B)
subs = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

print("==========================================")
print("PART C - TASK 1: K-MEANS ELBOW & SILHOUETTE")
print("==========================================")

seg_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
seg_scaler = StandardScaler()
X_seg = seg_scaler.fit_transform(subs[seg_cols])

print("K |  Inertia  | Silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_seg)
    sil = silhouette_score(X_seg, labels)
    print(f"{k} | {km.inertia_:9.1f} |   {sil:.3f}")

print("\n==========================================")
print("PART C - TASK 2: PROFILE, NAME & ASSIGN (K=4)")
print("==========================================")

# Choose K=4 based on the elbow curve and clear business segments
chosen_k = 4
km4 = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
subs["segment_id"] = km4.fit_predict(X_seg)

# Build segment profile table
profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
).reset_index()

# Assign required business names
premium_id = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])

other_ids = [i for i in profile["segment_id"] if i not in (premium_id, at_risk_id)]
other_sorted = (
    profile[profile["segment_id"].isin(other_ids)]
    .sort_values("mean_tenure", ascending=False)["segment_id"]
    .tolist()
)

segment_names = {
    premium_id: "Premium",
    at_risk_id: "At-Risk",
    int(other_sorted[0]): "Loyal Standard",
    int(other_sorted[1]): "Budget Light",
}

profile["segment_name"] = profile["segment_id"].map(segment_names)
subs["segment_name"] = subs["segment_id"].map(segment_names)

print(profile.round({"mean_tenure": 2, "mean_hours": 2, "mean_recharge": 2, "churn_rate": 4}).to_string(index=False))

# Assign a new subscriber by hand: tenure=4, hours=15, monthly_recharge=520
new_sub = pd.DataFrame([[4, 15, 520]], columns=seg_cols)
new_sub_scaled = seg_scaler.transform(new_sub)[0]

hand_distances = {}
for cid in range(chosen_k):
    centroid = km4.cluster_centers_[cid]
    dist = float(np.sqrt(np.sum((new_sub_scaled - centroid) ** 2)))
    hand_distances[cid] = dist

sorted_dists = sorted(hand_distances.items(), key=lambda x: x[1])
nearest_cid, nearest_dist = sorted_dists[0]
second_cid, second_dist = sorted_dists[1]
predict_cid = int(km4.predict(new_sub_scaled.reshape(1, -1))[0])

print("\nHand Assignment for New Subscriber (tenure=4, hours=15, recharge=520):")
for cid, d in sorted_dists:
    print(f"  Cluster {cid} ({segment_names[cid]:14s}): distance = {d:.4f}")
print(f"Nearest cluster by hand: {nearest_cid} ({segment_names[nearest_cid]}) at distance {nearest_dist:.4f}")
print(f"Second nearest cluster : {second_cid} ({segment_names[second_cid]}) at distance {second_dist:.4f}")
print(f"Does kmeans.predict agree? {nearest_cid == predict_cid} (predicted={predict_cid})")

# Save outputs/segments.csv
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("Saved: outputs/segments.csv (2,400 rows)")

print("\n==========================================")
print("PART C - TASK 3: COLLINEARITY & SPEND MODEL")
print("==========================================")

corr_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
corr_matrix = subs[corr_cols].corr()
print("Correlation Matrix:")
print(corr_matrix.round(3))

print("\nPairs with |correlation| > 0.90:")
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.90:
            print(f"  {corr_cols[i]} & {corr_cols[j]}: {r:.3f}")

# 3(b) Spend model on active subscribers (churned == 0)
active = subs[subs["churned"] == 0].copy()
spend_cols = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

X_sp = active[spend_cols]
y_sp = active["next_cycle_recharge_inr"]

X_sp_train, X_sp_test, y_sp_train, y_sp_test = train_test_split(
    X_sp, y_sp, test_size=0.20, random_state=42
)
print(f"\nSpend Model Rows -> Train: {len(X_sp_train)}, Test: {len(X_sp_test)}")

alpha_list = list((0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100))

# Linear Regression
ols_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
ols_pipe.fit(X_sp_train, y_sp_train)
ols_preds = ols_pipe.predict(X_sp_test)
print(
    f"LinearRegression -> Test R2: {r2_score(y_sp_test, ols_preds):.4f} | "
    f"MAE: {mean_absolute_error(y_sp_test, ols_preds):.2f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_sp_test, ols_preds)):.2f}"
)

# Ridge Regression
ridge_search = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
    param_grid={"reg__alpha": alpha_list},
    cv=5,
    scoring="r2",
)
ridge_search.fit(X_sp_train, y_sp_train)
best_ridge = ridge_search.best_estimator_
ridge_preds = best_ridge.predict(X_sp_test)
print(
    f"Ridge (best alpha={ridge_search.best_params_['reg__alpha']}) -> "
    f"CV R2: {ridge_search.best_score_:.4f} | "
    f"Test R2: {r2_score(y_sp_test, ridge_preds):.4f} | "
    f"MAE: {mean_absolute_error(y_sp_test, ridge_preds):.2f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_sp_test, ridge_preds)):.2f}"
)

# Lasso Regression
lasso_search = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
    param_grid={"reg__alpha": alpha_list},
    cv=5,
    scoring="r2",
)
lasso_search.fit(X_sp_train, y_sp_train)
best_lasso = lasso_search.best_estimator_
lasso_preds = best_lasso.predict(X_sp_test)
print(
    f"Lasso (best alpha={lasso_search.best_params_['reg__alpha']}) -> "
    f"CV R2: {lasso_search.best_score_:.4f} | "
    f"Test R2: {r2_score(y_sp_test, lasso_preds):.4f} | "
    f"MAE: {mean_absolute_error(y_sp_test, lasso_preds):.2f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_sp_test, lasso_preds)):.2f}"
)

# 3(c) Lasso zeroed coefficients
print("\nLasso Standardized Coefficients:")
zero_features = []
for name, coef in zip(spend_cols, best_lasso.named_steps["reg"].coef_):
    print(f"  {name:24s}: {coef:+.4f}")
    if coef == 0.0:
        zero_features.append(name)
print(f"Features dropped (coefficient == 0): {zero_features}")

# 3(d) Coefficient stability experiment across 5 subsamples
hours_idx = spend_cols.index("hours_watched_per_week")
ols_coefs = []
ridge30_coefs = []

for k in range(5):
    X_sub = X_sp_train.sample(frac=0.8, random_state=k)
    y_sub = y_sp_train.loc[X_sub.index]

    m1 = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    m1.fit(X_sub, y_sub)
    ols_coefs.append(m1.named_steps["reg"].coef_[hours_idx])

    m2 = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))])
    m2.fit(X_sub, y_sub)
    ridge30_coefs.append(m2.named_steps["reg"].coef_[hours_idx])

print(
    f"\nStability Experiment (std of hours_watched_per_week coef, ddof=0) -> "
    f"LinearRegression: {np.std(ols_coefs, ddof=0):.4f} vs "
    f"Ridge(alpha=30): {np.std(ridge30_coefs, ddof=0):.4f}"
)

print("\n==========================================")
print("PART C - TASK 4: REVENUE AT RISK (TOP 15)")
print("==========================================")

test_merged = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")
test_merged["predicted_next_recharge_inr"] = np.round(
    best_ridge.predict(test_merged[spend_cols]), 2
)
test_merged["revenue_at_risk_inr"] = np.round(
    test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
)

out_cols = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]
top15 = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)[out_cols]
top15.to_csv("outputs/retention_priority.csv", index=False)

print(top15.to_string(index=False))
print(f"\nSum of Revenue at Risk (Top 15): INR {top15['revenue_at_risk_inr'].sum():,.2f}")
print(f"Actual Churners in Top 15      : {int(top15['churned'].sum())} of 15")
print("Saved: outputs/retention_priority.csv (15 rows)")

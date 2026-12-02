import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# STEP 1: LOAD MODELLING TABLE
# ==========================================

df = pd.read_csv("outputs/modelling_table.csv")

train_ids = pd.read_csv("outputs/train_ids.csv")
val_ids = pd.read_csv("outputs/validation_ids.csv")

df = df.set_index("subscriber_id", drop=False)

train = df.loc[train_ids["subscriber_id"]]
validation = df.loc[val_ids["subscriber_id"]]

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

all_features = numeric_features + categorical_features

X_train = train[all_features]
X_val = validation[all_features]

y_train = train["churned"].astype(int)
y_val = validation["churned"].astype(int)


# ==========================================
# STEP 2: CREATE PREPROCESSOR
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==========================================
# STEP 3: MAJORITY CLASS BASELINE
# ==========================================

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

print("\n========== MAJORITY CLASS BASELINE ==========")

print("Accuracy:",
      round(accuracy_score(y_val, baseline_predictions), 3))

print("Churn F1:",
      round(f1_score(y_val, baseline_predictions), 3))


# ==========================================
# STEP 4: LOGISTIC REGRESSION
# ==========================================

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

print("\n========== LOGISTIC REGRESSION ==========")

print("Accuracy:",
      round(accuracy_score(y_val, logistic_predictions), 3))

print("Precision:",
      round(precision_score(y_val, logistic_predictions), 3))

print("Recall:",
      round(recall_score(y_val, logistic_predictions), 3))

print("Churn F1:",
      round(f1_score(y_val, logistic_predictions), 3))


# ==========================================
# STEP 5: DECISION TREE
# ==========================================

tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_val_predictions = tree_model.predict(X_val)

print("\n========== DECISION TREE ==========")

print("Training accuracy:",
      round(accuracy_score(y_train, tree_train_predictions), 3))

print("Validation F1:",
      round(f1_score(y_val, tree_val_predictions), 3))


# ==========================================
# STEP 6: RANDOM FOREST
# ==========================================

forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

forest_model.fit(X_train, y_train)

forest_train_predictions = forest_model.predict(X_train)
forest_val_predictions = forest_model.predict(X_val)

print("\n========== RANDOM FOREST ==========")

print("Training accuracy:",
      round(accuracy_score(y_train, forest_train_predictions), 3))

print("Validation F1:",
      round(f1_score(y_val, forest_val_predictions), 3))


# ==========================================
# STEP 7: DECISION TREE DEPTH EXPERIMENT
# ==========================================

print("\n========== DECISION TREE DEPTH COMPARISON ==========")

results = []

for depth in range(1, 11):

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_f1 = f1_score(
        y_val, val_predictions
    )

    results.append({
        "max_depth": depth,
        "training_accuracy": round(train_accuracy, 3),
        "validation_f1": round(val_f1, 3)
    })


results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

best_row = results_df.loc[
    results_df["validation_f1"].idxmax()
]

print("\nBEST TREE DEPTH:", best_row["max_depth"])
print("BEST VALIDATION F1:", best_row["validation_f1"])


# ==========================================
# STEP 8: FINISH
# ==========================================

print("\n====================================")
print("TASK 4 MODELLING COMPLETED")
print("====================================")
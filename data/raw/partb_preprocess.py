import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from scipy import sparse


# ==========================================
# STEP 1: LOAD MODELLING TABLE
# ==========================================

df = pd.read_csv("outputs/modelling_table.csv")

train_ids = pd.read_csv("outputs/train_ids.csv")
val_ids = pd.read_csv("outputs/validation_ids.csv")
test_ids = pd.read_csv("outputs/test_ids.csv")

print("Modelling table loaded:", df.shape)


# ==========================================
# STEP 2: DEFINE FEATURES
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

all_features = numeric_features + categorical_features


# ==========================================
# STEP 3: RESTORE THE SAME DATA SPLIT
# ==========================================

df = df.set_index("subscriber_id", drop=False)

train = df.loc[train_ids["subscriber_id"]]
validation = df.loc[val_ids["subscriber_id"]]
test = df.loc[test_ids["subscriber_id"]]

X_train = train[all_features].copy()
X_validation = validation[all_features].copy()
X_test = test[all_features].copy()

y_train = train["churned"]
y_validation = validation["churned"]
y_test = test["churned"]

print("\nDATA SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_validation))
print("Test:", len(X_test))


# ==========================================
# STEP 4: CREATE PREPROCESSING PIPELINES
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ==========================================
# STEP 5: CREATE COLUMN TRANSFORMER
# ==========================================

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==========================================
# STEP 6: FIT ONLY ON TRAINING DATA
# ==========================================

X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation and test without fitting again
X_validation_transformed = preprocessor.transform(X_validation)
X_test_transformed = preprocessor.transform(X_test)


# ==========================================
# STEP 7: CHECK OUTPUT FEATURES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

print("\nPREPROCESSING RESULTS")
print("Number of output columns:", len(feature_names))

print("\nOUTPUT FEATURE NAMES:")
print(feature_names.tolist())


# ==========================================
# STEP 8: CHECK LEARNED STATISTICS
# ==========================================

median_age = (
    preprocessor.named_transformers_["num"]
    .named_steps["imputer"]
    .statistics_[numeric_features.index("age")]
)

tenure_mean = (
    preprocessor.named_transformers_["num"]
    .named_steps["scaler"]
    .mean_[numeric_features.index("tenure_months")]
)

full_data_mean = df["tenure_months"].mean()

print("\nLEARNED STATISTICS")
print("Median age:", median_age)
print("Scaler mean tenure_months:", round(tenure_mean, 2))
print("Full data mean tenure_months:", round(full_data_mean, 2))


# ==========================================
# STEP 9: CHECK MISSING VALUES
# ==========================================

def check_missing(data):
    if sparse.issparse(data):
        return np.isnan(data.data).sum()
    return np.isnan(data).sum()


print("\nMISSING VALUES AFTER TRANSFORMATION")
print("Training:", check_missing(X_train_transformed))
print("Validation:", check_missing(X_validation_transformed))
print("Test:", check_missing(X_test_transformed))


print("\n====================================")
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("====================================")
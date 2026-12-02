import pandas as pd

# Load datasets
subscribers = pd.read_csv(r"data\raw\subscribers.csv")

recharges = pd.read_csv(r"data\raw\recharges.csv")


# Function to display shape, data types and missing values
def audit(df, name):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("\nShape:", df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values (Count and Percentage):")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().sum() / len(df) * 100
        ).round(2)
    })
    print(missing)


# 1. SUBSCRIBERS AUDIT
audit(subscribers, "SUBSCRIBERS.CSV")

print("\nSUBSCRIBERS REFERENCE FIGURES")
print("Total rows:", len(subscribers))
print("Exact duplicate rows:", subscribers.duplicated().sum())
print("Distinct subscriber_id:", subscribers["subscriber_id"].nunique())
print("Blank age:", subscribers["age"].isna().sum())

age = pd.to_numeric(subscribers["age"], errors="coerce")
print("Age outside 10-100:", ((age < 10) | (age > 100)).sum())

print("Blank payment_mode:", subscribers["payment_mode"].isna().sum())
print("Distinct raw city spellings:", subscribers["city"].nunique())
print("Distinct raw auto_renew spellings:", subscribers["auto_renew"].nunique())
print("Blank next_cycle_recharge_inr:",
      subscribers["next_cycle_recharge_inr"].isna().sum())


# 2. RECHARGES AUDIT
audit(recharges, "RECHARGES.CSV")

print("\nRECHARGES REFERENCE FIGURES")
print("Total rows:", len(recharges))
print("Exact duplicate rows:", recharges.duplicated().sum())
print("Distinct recharge_id:", recharges["recharge_id"].nunique())

# Check plain numeric values
amount = recharges["amount_inr"].astype("string")
plain_number = amount.str.fullmatch(
    r"[+-]?\d+(?:\.\d+)?",
    na=False
)

print("amount_inr values that are not plain numbers:",
      (~plain_number).sum())

print("Distinct raw status spellings:", recharges["status"].nunique())

# Find recharge records with unknown subscriber IDs
unmatched = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print("Unmatched subscriber_id rows:", unmatched.sum())


print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)
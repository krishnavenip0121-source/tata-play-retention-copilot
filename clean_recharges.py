import pandas as pd
import os
import shutil

#  LOAD THE DATASETS

subscribers = pd.read_csv(
    "cleaned_subscribers.csv",
    dtype={"subscriber_id": "string"}
)

recharges = pd.read_csv(
    "data/raw/recharges.csv",
    dtype={"subscriber_id": "string"}
)

print("Original recharge rows:", len(recharges))


# REMOVE EXACT DUPLICATES

before = len(recharges)

recharges = recharges.drop_duplicates().copy()

duplicates_removed = before - len(recharges)

print("Duplicate rows removed:", duplicates_removed)


#  REMOVE UNKNOWN SUBSCRIBERS

valid_ids = subscribers["subscriber_id"].dropna()

before = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

unmatched_removed = before - len(recharges)

print("Rows with unknown subscribers removed:",
      unmatched_removed)

print("Remaining recharge rows:", len(recharges))


#  CONVERT STATUS TO LOWERCASE

old_status = recharges["status"].copy()

recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

status_changed = (
    old_status.astype("string") != recharges["status"]
).sum()

print("\nSTATUS COUNTS:")
print(recharges["status"].value_counts())



# CONVERT AMOUNT TO NUMBERS

original_amount = recharges["amount_inr"].copy()

numeric_amount = pd.to_numeric(
    original_amount.astype("string").str.strip(),
    errors="coerce"
)

# Identify text values that cannot be converted
invalid_amount = original_amount.notna() & numeric_amount.isna()

amounts_rebuilt = invalid_amount.sum()

# Get monthly recharge amount from subscribers
monthly_amount = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

monthly_amount = pd.to_numeric(
    monthly_amount, errors="coerce"
)

# Replace invalid amounts using monthly recharge amount
recharges["amount_inr"] = numeric_amount

recharges.loc[invalid_amount, "amount_inr"] = (
    recharges.loc[invalid_amount, "subscriber_id"]
    .map(monthly_amount)
)

print("\nAmounts rebuilt:", amounts_rebuilt)


# STEP 6: CONVERT RECHARGE DATE TO DATE

old_dates = recharges["recharge_date"].copy()

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

dates_parsed = recharges["recharge_date"].notna().sum()
invalid_dates = recharges["recharge_date"].isna().sum()

print("Valid recharge dates:", dates_parsed)
print("Missing or invalid recharge dates:", invalid_dates)


#  SUCCESSFUL RECHARGE AMOUNT


successful = recharges[
    recharges["status"] == "success"
]

total_success_amount = successful["amount_inr"].sum()

print("\nFINAL RECHARGE RESULTS")

print("Success:", (recharges["status"] == "success").sum())
print("Failed:", (recharges["status"] == "failed").sum())
print("Pending:", (recharges["status"] == "pending").sum())

print("Total successful recharge amount: INR",
      f"{total_success_amount:,.0f}")


# STEP 8: CREATE CLEAN FOLDER

os.makedirs("data/clean", exist_ok=True)


# STEP 9: SAVE CLEAN TABLES

# Save cleaned subscribers
subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

# Save cleaned recharges
recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

# Copy plans without changing the original
shutil.copyfile(
    "data/raw/plans.csv","data/clean/plans.csv"
)


# CREATE README

readme = f"""
# Data Cleaning Report

## 1. Subscribers
- Used the cleaned subscribers dataset from the previous task.
- Saved as data/clean/subscribers.csv.
- Rows saved: {len(subscribers)}.

## 2. Recharges

Cleaning rules and changes:

- Removed {duplicates_removed} exact duplicate rows.
- Removed {unmatched_removed} rows whose subscriber_id
  did not exist in the cleaned subscribers table.
- Remaining rows: {len(recharges)}.
- Converted status values to lowercase.
- Status values changed: {status_changed}.
- Converted amount_inr into numeric values.
- Rebuilt {amounts_rebuilt} invalid amount values using
  the subscriber's monthly_recharge_inr.
- Parsed recharge_date into date format.
- Valid dates: {dates_parsed}.
- Missing or invalid dates: {invalid_dates}.

## 3. Recharge Status Counts

- Success: {(recharges["status"] == "success").sum()}
- Failed: {(recharges["status"] == "failed").sum()}
- Pending: {(recharges["status"] == "pending").sum()}

## 4. Successful Recharge Amount

- Total successful recharge amount: INR {total_success_amount:,.0f}.

## 5. Plans

- Copied plans.csv without making any changes.
- Saved as data/clean/plans.csv.

## 6. Output Files

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv
"""

with open("data/clean/README.md", "w", encoding="utf-8") as file:
    file.write(readme)


# FINAL MESSAGE

print("\n===================================")
print("CLEANING COMPLETED SUCCESSFULLY!")
print("===================================")

print("Saved: data/clean/subscribers.csv")
print("Saved: data/clean/recharges.csv")
print("Saved: data/clean/plans.csv")
print("Saved: data/clean/README.md")
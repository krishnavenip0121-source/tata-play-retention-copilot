import pandas as pd

# 1. Load subscribers dataset
df = pd.read_csv(r"data\raw\subscribers.csv")

print("ORIGINAL ROWS:", len(df))

# 2. Remove exact duplicate rows
df = df.drop_duplicates().copy()

print("ROWS AFTER REMOVING DUPLICATES:", len(df))


# 3. Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "chennai": "Chennai",
    "bengaluru": "Bengaluru",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata"
}

df["city"] = (
    df["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(city_mapping)
)


# 4. Standardise auto_renew to Yes / No
df["auto_renew"] = (
    df["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)


# 5. Convert invalid ages into missing values
df["age"] = pd.to_numeric(df["age"], errors="coerce")

df.loc[
    (df["age"] < 10) | (df["age"] > 100),
    "age"
] = pd.NA


# 6. Display cleaned city counts
print("\nCITY COUNTS:")

city_order = [
    "Mumbai",
    "Delhi",
    "Chennai",
    "Bengaluru",
    "Hyderabad",
    "Pune",
    "Kolkata"
]

print(
    df["city"].value_counts()
    .reindex(city_order, fill_value=0)
)


# 7. Display auto_renew counts
print("\nAUTO RENEW COUNTS:")

print(
    df["auto_renew"].value_counts()
    .reindex(["No", "Yes"], fill_value=0)
)


# 8. Display missing values
print("\nMISSING VALUES:")

print("Missing age:", df["age"].isna().sum())

print("Missing payment_mode:",
      df["payment_mode"].isna().sum())


# 9. Calculate churned subscribers
# Automatically find the churn column
churn_columns = [
    col for col in df.columns
    if "churn" in col.lower()
]

if len(churn_columns) == 0:
    print("\nChurn column not found.")
    print("Available columns:", df.columns.tolist())

else:
    churn_col = churn_columns[0]

    churn_values = (
        df[churn_col]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    churned = churn_values.isin([
        "yes", "churned", "churn", "true", "1"
    ])

    churn_count = churned.sum()
    churn_percentage = churn_count / len(df) * 100

    print("\nCHURN DETAILS:")
    print("Churned subscribers:", churn_count)
    print("Churn percentage:", round(churn_percentage, 2), "%")


# 10. Save cleaned dataset
df.to_csv("cleaned_subscribers.csv", index=False)

print("\nCleaned dataset saved successfully!")
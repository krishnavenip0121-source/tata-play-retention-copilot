import pandas as pd

# Load cleaned subscribers dataset
df = pd.read_csv("data/clean/subscribers.csv")

# Display dataset information
print("TOTAL ROWS:", len(df))
print("EXACT DUPLICATES:", df.duplicated().sum())

# Use the correct target column
print("\nCHURN CLASS BALANCE:")
print(df["churned"].value_counts().sort_index())

# Calculate churn statistics
churned = (df["churned"] == 1).sum()
not_churned = (df["churned"] == 0).sum()

total = len(df)

churn_percentage = (churned / total) * 100

print("\nCHURNED SUBSCRIBERS:", churned)
print("NON-CHURNED SUBSCRIBERS:", not_churned)
print("CHURN PERCENTAGE:", round(churn_percentage, 2), "%")


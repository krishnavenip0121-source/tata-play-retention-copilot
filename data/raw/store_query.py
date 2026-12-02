import pandas as pd
import sqlite3
import os

# CREATE FOLDERS


os.makedirs("data", exist_ok=True)
os.makedirs("sql", exist_ok=True)


#  LOAD CLEAN CSV FILES

subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
)

recharges = pd.read_csv(
    "data/clean/recharges.csv"
)

plans = pd.read_csv(
    "data/clean/plans.csv"
)

print("All three clean CSV files loaded successfully.")


# CREATE SQLITE DATABASE

conn = sqlite3.connect("data/tataplay.db")

subscribers.to_sql(
    "subscribers", conn, if_exists="replace", index=False
)

recharges.to_sql(
    "recharges", conn, if_exists="replace", index=False
)

plans.to_sql(
    "plans", conn, if_exists="replace", index=False
)

print("\nDatabase created successfully!")
print("Saved: data/tataplay.db")


#  WRITE FOUR SQL QUERIES

queries = {

"Q1": """
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_revenue,
    COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;
""",

"Q2": """
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL;
""",

"Q3": """
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT
        subscriber_id,
        city,
        total,

        RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS rank_position,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS dense_rank_position,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total DESC, subscriber_id
        ) AS row_number_position

    FROM subscriber_totals
)
SELECT *
FROM ranked
ORDER BY city, row_number_position;
""",

"Q4": """
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS running_total

FROM recharges
WHERE subscriber_id = 'TP00010'
AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
"""
}


# SAVE QUERIES IN SQL FILE

with open("sql/queries.sql", "w", encoding="utf-8") as file:

    for name, query in queries.items():
        file.write("-- " + name + "\n")
        file.write(query + "\n")


print("\nSQL queries saved in sql/queries.sql")


# STEP 6: RUN Q1 - REVENUE BY PLAN

print("\n========== Q1: REVENUE BY PLAN ==========")

q1 = pd.read_sql_query(queries["Q1"], conn)

print(q1.to_string(index=False))


# Confirm one row using Pandas groupby

successful = recharges[
    recharges["status"].astype(str).str.lower() == "success"
].copy()

merged = successful.merge(
    subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id",
    how="inner"
)

merged = merged.merge(
    plans[["plan_id", "plan_name"]],
    on="plan_id",
    how="inner"
)

grouped = merged.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    average_revenue=("amount_inr", "mean"),
    subscribers=("subscriber_id", "nunique")
).reset_index()

grouped["average_revenue"] = grouped[
    "average_revenue"
].round(2)

print("\nPANDAS GROUPBY CONFIRMATION - PREMIUM")

print(
    grouped[grouped["plan_name"] == "Premium"].to_string(
        index=False
    )
)


#  RUN Q2 - NEVER RECHARGED

print("\n========== Q2: NEVER RECHARGED ==========")

q2 = pd.read_sql_query(queries["Q2"], conn)

print("Subscribers who never successfully recharged:",
      len(q2))

print("Subscribers with tenure_months = 0:",
      (q2["tenure_months"] == 0).sum())

print("\nExplanation:")
print(
    "An INNER JOIN keeps only subscribers who have a matching "
    "successful recharge."
)
print(
    "Therefore, subscribers without successful recharges are "
    "excluded, hiding all 76 subscribers."
)


# RUN Q3 - CITY RANKING

print("\n========== Q3: RANKING WITHIN CITY ==========")

q3 = pd.read_sql_query(queries["Q3"], conn)

print("\nNumber of subscribers with RANK = 1:")

rank_counts = (
    q3[q3["rank_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print(rank_counts.to_string())

print("\nNumber of ROW_NUMBER = 1 per city:")

row_counts = (
    q3[q3["row_number_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print(row_counts.to_string())

print("\nKOLKATA - FIRST FOUR ROWS:")

kolkata = q3[q3["city"] == "Kolkata"].head(4)

print(kolkata.to_string(index=False))

print("\nRanking explanation:")
print(
    "ROW_NUMBER is suitable for selecting exactly one top "
    "spender per city. RANK and DENSE_RANK can return multiple "
    "subscribers when there is a tie."
)


# RUN Q4 - RUNNING TOTAL

print("\n========== Q4: RUNNING TOTAL ==========")

q4 = pd.read_sql_query(queries["Q4"], conn)

print(q4.to_string(index=False))

print("\nNumber of rows:", len(q4))

if len(q4) > 0:
    print("Final running total:",
          f"{q4['running_total'].iloc[-1]:,.0f}")


# SAVE QUERY RESULTS IN README

readme_text = """

# Task 5 - Store and Query

## Database

- Database: data/tataplay.db
- Tables: subscribers, recharges, plans
- All three tables were stored using pandas DataFrame.to_sql.

## Missing Value Policy

No missing values were filled in Part A.
Missing values were retained because filling them without
reliable source information could introduce incorrect data.

## SQL Queries and Results

### Q1 - Revenue by Plan

"""
readme_text += q1.to_string(index=False)

readme_text += """

### Q2 - Subscribers Who Never Successfully Recharged

"""
readme_text += (
    f"Total subscribers: {len(q2)}\n"
    f"Subscribers with zero tenure: "
    f"{(q2['tenure_months'] == 0).sum()}\n"
)

readme_text += """

An INNER JOIN would exclude subscribers without a matching
successful recharge, hiding these subscribers.

### Q3 - Ranking Within a City

Rank 1 subscriber counts:

"""
readme_text += rank_counts.to_string()

readme_text += """

Kolkata first four rows:

"""
readme_text += kolkata.to_string(index=False)

readme_text += """

ROW_NUMBER is used to select exactly one top spender per city.
RANK and DENSE_RANK can return multiple top subscribers in a tie.

### Q4 - Running Total for TP00010

"""
readme_text += q4.to_string(index=False)

readme_text += """

## SQL File

All four SQL queries are saved in sql/queries.sql.
"""

with open("README.md", "w", encoding="utf-8") as file:
    file.write(readme_text)


# FINISH

print("\n======================================")
print("ALL QUERIES EXECUTED SUCCESSFULLY!")
print("======================================")

print("Database: data/tataplay.db")
print("SQL file: sql/queries.sql")
print("README: README.md")

conn.close()
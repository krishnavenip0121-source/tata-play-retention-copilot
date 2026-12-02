
# Data Cleaning Report

## 1. Subscribers
- Used the cleaned subscribers dataset from the previous task.
- Saved as data/clean/subscribers.csv.
- Rows saved: 2400.

## 2. Recharges

Cleaning rules and changes:

- Removed 60 exact duplicate rows.
- Removed 10 rows whose subscriber_id
  did not exist in the cleaned subscribers table.
- Remaining rows: 12985.
- Converted status values to lowercase.
- Status values changed: 5099.
- Converted amount_inr into numeric values.
- Rebuilt 364 invalid amount values using
  the subscriber's monthly_recharge_inr.
- Parsed recharge_date into date format.
- Valid dates: 12985.
- Missing or invalid dates: 0.

## 3. Recharge Status Counts

- Success: 11442
- Failed: 1422
- Pending: 121

## 4. Successful Recharge Amount

- Total successful recharge amount: INR 6,457,573.

## 5. Plans

- Copied plans.csv without making any changes.
- Saved as data/clean/plans.csv.

## 6. Output Files

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv

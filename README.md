# Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data, machine learning, and generative AI pipeline built to reduce monthly DTH/broadband subscriber churn. It audits and cleans raw subscriber and recharge exports into a trusted SQLite database (**Part A**), predicts April 2026 churn risk without data leakage using cost-sensitive thresholding (**Part B**), segments subscribers with K-Means and ranks monthly revenue at risk via regularized regression (**Part C**), and powers a grounded support & retention copilot for ticket triage, structured Pydantic extraction, policy retrieval (RAG), and personalized retention briefs (**Part D**).

# Reproduce

1. `python -m venv venv`
2. `source venv/bin/activate` *(on Windows PowerShell: `.\venv\Scripts\Activate.ps1`)*
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python audit_raw.py`
6. `python clean_subscribers.py`
7. `python clean_recharges.py`
8. `python data/raw/store_query.py`
9. `python partb_build.py`
10. `python partb_models.py`
# Part A

## Tasks 1â€“4 â€” Raw Data Audit & Cleaning Rules

- **Raw Audit (`subscribers.csv`):** 2,415 rows, 15 exact duplicate rows, 2,400 distinct `subscriber_id`, 99 blank `age`, 6 `age` values outside 10â€“100, 116 blank `payment_mode`, 22 distinct raw `city` spellings, 6 distinct raw `auto_renew` spellings, 516 blank `next_cycle_recharge_inr`.
- **Raw Audit (`recharges.csv`):** 13,055 rows, 60 exact duplicate rows, 12,995 distinct `recharge_id`, 366 `amount_inr` values that are not plain numbers, 6 distinct raw `status` spellings, 10 orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.
- **Cleaned `subscribers.csv` (2,400 rows):** Removed 15 exact duplicates; standardized `city` to 7 cities (`Mumbai`: 524, `Delhi`: 436, `Chennai`: 391, `Bengaluru`: 386, `Hyderabad`: 262, `Pune`: 245, `Kolkata`: 156); mapped `auto_renew` to `No` (1,355) / `Yes` (1,045); converted 6 impossible `age` values to missing (`104` missing `age` and `114` missing `payment_mode` retained); 514 churned subscribers (`21.42%`).
- **Cleaned `recharges.csv` (12,985 rows):** Removed 60 exact duplicates and 10 orphan subscriber rows; lower-cased `status` (`success`: 11,442, `failed`: 1,422, `pending`: 121); rebuilt 364 non-numeric `amount_inr` strings from each subscriber's `monthly_recharge_inr` (total successful recharge amount: **INR 6,457,573**); parsed `recharge_date` as ISO date. Saved clean tables to `data/clean/subscribers.csv`, `data/clean/recharges.csv`, and `data/clean/plans.csv`.


## Task 5 - Store and Query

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

   plan_name  total_revenue  average_revenue  subscribers
     Premium        1471199           860.35          339
    Standard        1323622           492.60          559
 Standard HD        1283471           645.61          407
Premium Plus        1262398          1075.30          228
       Basic         782554           326.61          493
  Basic Lite         334329           224.83          298

### Q2 - Subscribers Who Never Successfully Recharged

Total subscribers: 76
Subscribers with zero tenure: 68


An INNER JOIN would exclude subscribers without a matching
successful recharge, hiding these subscribers.

### Q3 - Ranking Within a City

Rank 1 subscriber counts:

city
Bengaluru    10
Chennai      10
Delhi         5
Hyderabad     5
Kolkata       2
Mumbai        6
Pune          4

Kolkata first four rows:

subscriber_id    city  total  rank_position  dense_rank_position  row_number_position
      TP00074 Kolkata   6876              1                    1                    1
      TP00917 Kolkata   6876              1                    1                    2
      TP00143 Kolkata   6582              3                    2                    3
      TP01355 Kolkata   6582              3                    2                    4

ROW_NUMBER is used to select exactly one top spender per city.
RANK and DENSE_RANK can return multiple top subscribers in a tie.

### Q4 - Running Total for TP00010

subscriber_id recharge_id recharge_date  amount_inr  running_total
      TP00010     R000053    2025-10-15         498            498
      TP00010     R000055    2025-12-15         498            996
      TP00010     R000056    2026-01-15         498           1494
      TP00010     R000057    2026-02-15         498           1992
      TP00010     R000058    2026-03-13         498           2490

## SQL File

All four SQL queries are saved in sql/queries.sql.

# Part B
Part B â€“ Task 1: Problem Framing
1. Problem Framing Questions

Question	Answer
What decision does the prediction drive?	Predict which subscribers are likely to cancel in April 2026 so the retention team can take preventive action.
Who acts and what do they do differently?	The retention team contacts high-risk subscribers and offers suitable retention deals or support.
What is the exact target column?	churned
Is the target a number, category or absent?	Category (binary classification): 0 = Not churned, 1 = Churned.
What does a wrong prediction cost?	Missing a subscriber who actually leaves costs INR 1,200 in lost revenue. Offering a retention deal to a subscriber who would have stayed costs INR 300.
2. Cost of Wrong Predictions
False Negative (FN): INR 1,200 â€“ Missing a subscriber who actually leaves.
False Positive (FP): INR 300 â€“ Offering a retention deal to a subscriber who would have stayed.
3. Churn Class Balance

Category	Number of Subscribers
Total subscribers	2,400
Not churned (0)	1,886
Churned (1)	514
Churn percentage: 21.42% (514 out of 2,400 subscribers).

Problem type: Binary classification.


Part B â€“ Task 2: Modelling Table, Data Split and Leakage
2(a). Modelling Table
Created three recharge features using cleaned recharge data as of 31 March 2026:

n_success_6m: Number of successful recharges in the last six months.
n_failed_6m: Number of failed recharges in the last six months.
recency_days: Days since the last successful recharge.
The modelling table contains 2,400 subscribers and 21 columns.

Numeric features: 12
Categorical features: 4
Subscribers with missing recency_days: 76
2(b). Train, Validation and Test Split

Dataset	Rows	Churners
Training	1,440	308
Validation	480	103
Test	480	103
The data was split using stratified train_test_split with random_state=42.

Training set: Used to train the machine learning models.
Validation set: Used to compare models, tune hyperparameters and select the prediction threshold.
Test set: Used only once for the final model evaluation.
The test set was not used for training, preprocessing, model selection or threshold selection.

2(c). Data Leakage
The following columns were identified as leakage features using the data dictionary's Known when information:

closure_request_logged
next_cycle_recharge_inr
These columns would not be available at the time of prediction and must not be used as model features.


Experiment	Accuracy	Churn F1
With leakage	0.983	0.961
Without leakage	0.823	0.509
The leaky model achieves unusually high performance because it uses information that would not be available when predicting future cancellations. It cannot be deployed reliably because those future or cancellation-related details are unavailable at the actual prediction time.


Part B â€“ Task 3: Preprocessing Without Leakage
A ColumnTransformer was created to preprocess numeric and categorical features.

Numeric preprocessing
SimpleImputer(strategy="median")
StandardScaler()
Categorical preprocessing
SimpleImputer(strategy="most_frequent")
OneHotEncoder(handle_unknown="ignore")
The preprocessing transformer was fitted only on the training dataset (1,440 rows). The validation and test datasets were transformed using the already-fitted transformer.

Preprocessing Results

Measurement	Result
Output columns	31
Learned median age	38.0
Scaler mean tenure_months	22.65
Full-data mean tenure_months	22.46
The scaler mean of 22.65 is calculated using only training data, whereas the full-data mean of 22.46 includes training, validation and test data. This difference demonstrates why preprocessing must be fitted only on training data.

Missing Value Check
Training transformed data: 0 missing values.
Validation transformed data: 0 missing values.
Test transformed data: 0 missing values.


Part B â€“ Task 4: Baseline, Simple Models and Overfitting
Majority-Class Baseline

Metric	Result
Accuracy	0.785
Churn F1	0.000
Logistic Regression

Metric	Result
Accuracy	0.833
Precision	0.646
Recall	0.495
Churn F1	0.560
Decision Tree and Random Forest

Model	Training Accuracy	Validation F1
Decision Tree	1.000	0.459
Random Forest	1.000	0.514
Decision Tree Depth Experiment

Max Depth	Training Accuracy	Validation F1
1	0.815	0.434
2	0.832	0.413
3	0.839	0.408
4	0.844	0.422
5	0.863	0.529
6	0.883	0.545
7	0.908	0.488
8	0.924	0.489
9	0.944	0.468
10	0.957	0.440
The best decision tree depth is 6, with a validation F1 score of 0.545.

Overfitting Explanation
The widening gap between training accuracy and validation performance shows that the decision tree is memorising the training data instead of learning patterns that generalise well to new subscribers. A greedy decision tree overfits because it repeatedly selects splits that improve training performance, even when those splits capture noise rather than useful patterns.


Part B â€“ Task 5: Tune with Cross-Validation

Hyperparameter tuning was performed strictly on the training set (1,440 rows) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `scoring="f1"`.

- **Random Forest grid combinations:** 45 (3 `n_estimators` Ã— 5 `max_depth` Ã— 3 `max_features`)
- **Total Random Forest model fits:** 225 (45 combinations Ã— 5 folds)

Model	Best Parameters	Mean CV F1	CV F1 Std Dev
Logistic Regression	`{'clf__C': 100}`	0.507	0.035
Random Forest	`{'clf__max_depth': 8, 'clf__max_features': 5, 'clf__n_estimators': 100}`	0.439	0.061

Logistic Regression is more consistent across folds (standard deviation 0.035 compared to 0.061 for Random Forest). Lower variance across folds matters because it shows the model's performance is stable and less sensitive to which specific subscribers appear in the training sample, making it more reliable on unseen future cohorts.


Part B â€“ Task 6: Cost-Based Threshold Selection and Test Evaluation

Thresholds from 0.10 to 0.90 (step 0.05) were evaluated on the validation set using the business cost formula `1,200 Ã— FN + 300 Ã— FP`.

Validation Cost-Optimal Thresholds

Model	Optimal Threshold	Validation Cost
Random Forest	0.30	INR 53,100
Logistic Regression	0.20	INR 56,400

Single Evaluation on the Held-Out Test Set (480 rows, 103 churners)

Model / Policy	Threshold	TN	FP	FN	TP	Precision	Recall	F1	Test Cost
Random Forest (Selected)	0.30	310	67	29	74	0.525	0.718	0.607	INR 54,900
Logistic Regression	0.20	275	102	17	86	0.457	0.835	0.591	INR 51,000
No Action Baseline	â€”	377	0	103	0	0.000	0.000	0.000	INR 123,600
Offer Everybody Baseline	â€”	0	377	0	103	0.215	1.000	0.353	INR 113,100

Model Selection Justification
Random Forest (threshold 0.30) was selected strictly because it achieved the lowest cost on the validation set (INR 53,100 vs. INR 56,400 for Logistic Regression). While Logistic Regression is easier to explain using single-feature linear weights, Random Forest captures non-linear interactions (such as frequent support calls paired with manual renewal) that cut needless retention offers on the test set from 102 down to 67. At the same time, Random Forest remains practical for the retention desk through clear feature importance rankings and passes every test-set bar (cost INR 54,900 = 44.4% of the INR 123,600 no-action cost, recall 0.718 >= 0.55, and F1 0.607 >= 0.50).


Part B â€“ Task 7: Explain, Persist and Score

7(a). Model Explainability

Top 5 Random Forest Features (`feature_importances_`)

Rank	Feature	Importance	Business Reading
1	`num__support_calls_90d`	0.1961	High recent support call volume reflects unresolved frustration and is the strongest churn driver.
2	`num__recency_days`	0.0906	Subscribers who have gone longer without a successful recharge are drifting toward cancellation.
3	`num__tenure_months`	0.0818	Newer subscribers with shorter tenure have weaker habit attachment and higher churn risk.
4	`num__n_success_6m`	0.0786	Fewer completed recharges over the past six months signal lower account stability.
5	`num__hd_hours_per_week`	0.0668	Higher HD viewing hours indicate stronger content engagement and lower likelihood of leaving.

Sample Logistic Regression Coefficients

Feature	Coefficient	Business Reading
`num__support_calls_90d`	+1.0747	More recent support calls strongly increase churn probability.
`num__tenure_months`	-0.5112	Longer subscriber tenure reduces churn probability.
`num__n_failed_6m`	+0.2111	Repeated failed recharge attempts increase churn probability.

7(b) & 7(c). Saved Artifacts
- `outputs/churn_model.joblib`: Saved winning Random Forest pipeline; reloaded with `joblib.load` and verified to reproduce exact test probabilities.
- `outputs/test_scores.csv`: Exported 480 test rows with columns `subscriber_id`, `churn_probability`, and `churned`.

7(d). Anti-Leakage and Split Usage Guarantee
No imputer, scaler, encoder, or threshold search ever saw any test rows. The three dataset splits were used in strict order:
1. Training set (1,440 rows): Fit the preprocessing `ColumnTransformer` and tuned models via 5-fold cross-validation.
2. Validation set (480 rows): Evaluated overfitting, selected the cost-optimal alert threshold, and chose the winning model.
3. Test set (480 rows): Evaluated once at the end of Task 6 for final metrics and prediction export.


# Part C
Part C â€“ Task 1: Cluster with K-Means

The three subscriber features `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` (2,400 rows) were standardized with `StandardScaler` and clustered with `KMeans(n_clusters=K, n_init=10, random_state=42)` for `K` from 2 to 8.

K	Inertia	Silhouette Score
2	3728.2	0.420
3	2813.0	0.346
4	2193.9	0.340
5	1781.1	0.343
6	1502.5	0.344
7	1292.8	0.364
8	1191.4	0.336

Chosen K: 4
- Elbow and Silhouette Reading: Inertia drops steeply from K=2 to K=4 (3728.2 -> 2813.0 -> 2193.9) and flattens afterward, making K=4 a clear elbow point while separating the subscriber base into four distinct, actionable business groups.
- Why K=8 has lower inertia, K=2 has higher silhouette, and neither alone picks K: Adding more clusters always shrinks within-cluster distances so K=8 mathematically guarantees lower inertia than K=2, while K=2 achieves the highest silhouette simply by splitting the data into two broad halves. Neither metric alone picks K because inertia always rewards more clusters until every point is its own cluster, whereas K=2 is too coarse for the retention desk to tailor distinct offers.


Part C â€“ Task 2: Profile, Name and Assign (K=4)

Note: Cluster numbers (`0, 1, 2, 3`) are arbitrary labels assigned by K-Means and carry no inherent rank or order.

Segment ID	Segment Name	Size	Mean Tenure (Months)	Mean Weekly Hours	Mean Recharge (INR)	Churn Rate	Recommended Action
0	Budget Light	593	23.58	7.08	301.33	22.43%	Promote low-cost regional add-on packs and auto-renew convenience.
1	Loyal Standard	543	34.16	22.24	559.73	13.44%	Maintain engagement with periodic HD channel previews and loyalty rewards.
2	Premium	480	34.20	33.64	942.32	10.62%	Protect high ARPU with priority 24-hour technician support and VIP perks.
3	At-Risk	784	6.32	14.85	513.51	32.78%	Trigger early onboarding check-ins, payment reminders, and targeted retention offers.

New Subscriber Hand Assignment (`tenure_months=4`, `hours_watched_per_week=15`, `monthly_recharge_inr=520`)
After scaling with the fitted `StandardScaler`, the Euclidean distances to the four cluster centroids are:
- Cluster 3 (At-Risk): 0.1529 (nearest)
- Cluster 0 (Budget Light): 1.7083 (second nearest)
- Cluster 1 (Loyal Standard): 2.0937
- Cluster 2 (Premium): 3.1170
- Verification: `kmeans.predict` assigns the subscriber to Cluster 3 (`At-Risk`), matching the hand computation.
- Saved Artifact: `outputs/segments.csv` (2,400 rows with columns `subscriber_id`, `segment_id`, `segment_name`).


Part C â€“ Task 3: Collinearity and Spend Model with Ridge and Lasso

3(a). Viewing Feature Correlation Matrix

Feature	hours_watched_per_week	hd_hours_per_week	sports_hours_per_week	channels_watched
hours_watched_per_week	1.000	0.979	0.947	0.938
hd_hours_per_week	0.979	1.000	0.927	0.921
sports_hours_per_week	0.947	0.927	1.000	0.891
channels_watched	0.938	0.921	0.891	1.000

Pairs with absolute correlation above 0.90:
1. `hours_watched_per_week` & `hd_hours_per_week`: 0.979
2. `hours_watched_per_week` & `sports_hours_per_week`: 0.947
3. `hours_watched_per_week` & `channels_watched`: 0.938
4. `hd_hours_per_week` & `sports_hours_per_week`: 0.927
5. `hd_hours_per_week` & `channels_watched`: 0.921

3(b). Next-Cycle Spend Regression (`churned = 0`: 1,508 train rows, 378 test rows)

Model	Best Alpha	5-Fold CV RÂ²	Test RÂ²	Test MAE (INR)	Test RMSE (INR)
LinearRegression	â€”	â€”	0.9930	20.16	24.70
Ridge	0.01	0.9941	0.9930	20.16	24.70
Lasso	0.1	0.9941	0.9930	20.11	24.65

3(c). Lasso Feature Selection
- Features with exact zero coefficients (`0.0000`): `tenure_months`, `hours_watched_per_week`, `channels_watched`.
- Why Lasso drops correlated redundant features: Because `hours_watched_per_week` and `channels_watched` are strongly collinear with `hd_hours_per_week` and `sports_hours_per_week` (r > 0.92), they carry duplicate information about viewing activity. Lasso's L1 penalty shrinks redundant weights all the way to zero so the remaining features capture the signal without paying extra penalty weight.

3(d). Coefficient Stability Experiment (5 Random 80% Subsamples, `random_state = 0..4`)
- Population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient:
  - `LinearRegression`: 1.9451
  - `Ridge(alpha=30)`: 0.8955
- Takeaway: When features are highly correlated, ordinary least squares coefficients swing wildly across small data changes because one correlated variable can absorb weight from another, so individual OLS coefficient sizes cannot be trusted at face value without regularization.


Part C â€“ Task 4: Revenue at Risk (Top 15 Priority List)

Using the best Ridge pipeline to predict `predicted_next_recharge_inr` across all 480 test subscribers and computing `revenue_at_risk_inr = churn_probability Ã— predicted_next_recharge_inr`, the top 15 subscribers were saved to `outputs/retention_priority.csv`:

subscriber_id	churn_probability	predicted_next_recharge_inr	revenue_at_risk_inr	segment_name	churned
TP00798	0.817617	973.55	795.99	Premium	1
TP02346	0.727023	1012.06	735.79	Premium	1
TP02228	0.582773	1194.10	695.89	Premium	1
TP00923	0.531902	1298.76	690.81	Premium	1
TP00986	0.704551	908.66	640.20	At-Risk	1
TP00453	0.575806	1037.07	597.15	At-Risk	1
TP00061	0.688686	866.39	596.67	At-Risk	1
TP01620	0.653276	893.39	583.63	At-Risk	1
TP00188	0.657227	784.09	515.33	Loyal Standard	1
TP02317	0.442878	1116.04	494.27	Premium	1
TP01548	0.366243	1320.75	483.72	Premium	0
TP01015	0.402137	1195.13	480.61	Premium	1
TP00834	0.651290	726.82	473.37	At-Risk	1
TP00447	0.443485	1059.25	469.76	At-Risk	0
TP02113	0.745417	621.59	463.34	Loyal Standard	1

- Total Revenue at Risk (Top 15): INR 8,716.53
- Actual Churners Caught: 12 of 15 (80.0%, compared to the 21.42% overall base rate)
- Caveat: This priority list is built from held-out test-set subscribers whose April 2026 outcomes are already known, so it serves to illustrate the ranking method rather than a true forward-looking live deployment evaluation.



# Part D

##Part D Task 1 â€” Reliable Chat API Client (`llm_client.py`)

`llm_client.py` implements `call_llm(messages, temperature=0.0, max_tokens=300)` with Bearer authentication, JSON headers, `model="openai/gpt-4o-mini"`, exponential backoff retries (`0.05 Ã— 2**n` seconds, up to 3 retries) strictly on HTTP `429`, immediate exceptions on `400`/`401`/`404`, and truncation detection when `finish_reason == "length"`.

- **Live Endpoint Configuration:** By default, `call_llm` routes requests offline to `mock_llm.post(mock_llm.URL, ...)`. Setting the environment variable `LLM_MODE=live` switches the client to `requests.post` against `LLM_API_URL` using `LLM_API_KEY` from the environment (kept in `.env` and excluded via `.gitignore`; never hardcoded).

| Demonstration (each preceded by `mock_llm.reset()`) | Observed Result |
| :--- | :--- |
| **1(a). Missing `Authorization` / Wrong URL** | Raises `RuntimeError` immediately without retry: `HTTP 401: Missing or invalid Authorization header` and `HTTP 404: Not Found`. |
| **1(b). Truncation (`max_tokens=3`)** | Returns truncated text `'I am'` and flags `finish_reason == "length"`. |
| **1(c). Stateless Conversation Memory** | Asking `"What is my name?"` alone returns `"I do not know your name."`; passing prior turns (`"My name is Asha."` + assistant reply) in `messages` returns `"Your name is Asha."`. |
| **1(d). Rate-Limit Recovery (30 calls)** | 30 sequential calls trigger 3 HTTP `429` responses (every 9th call); exponential backoff recovers all 3, completing in **33 total `post()` calls**. |

---

## Task 2 â€” Prompt Design and Few-Shot Ticket Classification

All 146 readable tickets in `data/raw/tickets.csv` (excluding the 4 unreadable `"..."` rows) were evaluated with `ChatPromptTemplate.from_messages` piped into `invoke_mock_llm | StrOutputParser()`, calling `mock_llm.reset()` before each prompt run and saving predictions to `outputs/ticket_classification.csv`.

| Prompt Strategy | Valid Labels (out of 146) | Correct Predictions | Accuracy | Rate Limits (`429`) Recovered |
| :--- | :---: | :---: | :---: | :---: |
| **Weak** (`TICKET CLASSIFIER. Classify the ticket.`) | 0 | 0 | 0.00% | 18 |
| **Strong Zero-Shot** (role, 4 allowed labels, `"only the label"` rule) | 146 | 123 | 84.25% | 18 |
| **Few-Shot** (strong prompt + 13 `Ticket:` / `Label:` examples) | 146 | 142 | 97.26% | 18 |

### Four Tickets Missed by Few-Shot Classification

| `ticket_id` | `true_category` | `few_shot` | Ticket Text |
| :--- | :--- | :--- | :--- |
| `T0041` | `plan_change` | `billing` | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| `T0094` | `cancellation` | `signal` | I want to cancel my subscription because the picture keeps freezing. |
| `T0110` | `signal` | `cancellation` | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| `T0136` | `signal` | `cancellation` | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

- **Common Pattern & Proposed Fix:** Every one of the four misclassified tickets mentions **two intents** in the same message (such as a passing mention of `"recharge"` or negated `"cancel"` alongside the primary request). To fix this, we can add explicit tie-breaking rules and negative/contrastive few-shot examples (e.g., *"I do not want to cancel, but there is no signal"* â†’ `signal`) instructing the model to classify by the subscriber's primary requested action rather than secondary context.
- **When Chain-of-Thought (CoT) Is Worth It vs. Not Needed Here:** Chain-of-thought prompting is worth its extra token cost on multi-step reasoning tasksâ€”such as complex billing dispute calculations or multi-clause policy eligibility checksâ€”where intermediate logic prevents errors. It is unnecessary here because single-intent support routing is a direct pattern-matching task where few-shot examples already achieve 97.26% accuracy at minimal output token cost.

---

## Task 3 â€” Validated Structured Extraction with Retry and Graceful Failure

### Pydantic `TicketRecord` Validation Demonstrations
1. **Type Coercion (`urgency="3"`):** Converted automatically to integer `3` (`int`).
2. **Range Constraint (`urgency=9`):** Raised `ValidationError` on field `'urgency'` with error type `'less_than_equal'`.
3. **Allowed Literal (`category="refund"`):** Raised `ValidationError` on field `'category'` with error type `'literal_error'`.

### Extraction Run Across All 150 Tickets (`outputs/ticket_extractions.jsonl`)

| Metric | Count |
| :--- | :---: |
| **Valid on 1st attempt** | 118 |
| **Valid after 1 retry** | 28 |
| **Sent to `manual_review` (after max 2 retries)** | 4 (the 4 unreadable `"..."` tickets) |
| **Total 1st-attempt failures** | 32 (16 invalid JSON: 12 chatty prose + 4 unreadable; 16 schema errors: 6 `urgency=7`, 10 invalid category `"Billing Issue"`) |
| **Rate-limit (`429`) responses recovered** | 23 |
| **Valid records with `wants_refund == True`** | 31 of 146 |
| **Valid records with `subscriber_id is None`** | 75 of 146 |

- **Production Handling of `manual_review` Tickets:** In production, tickets marked `manual_review` would be routed automatically to a human support triage queue alongside the raw ticket text and validation error logs, while alerting operations if unreadable `"..."` inputs exceed normal rates (indicating an upstream IVR/chat ingestion bug).

---

## Task 4 â€” Retrieval-Augmented Policy Assistant

### 4(a) & 4(b). Chunking & Vector Indexing (`size=400, overlap=60`)
- **Embedding Model Used:** ChromaDB's built-in `ONNXMiniLM_L6_V2` (`all-MiniLM-L6-v2` via ONNX Runtime) stored in an in-memory `chromadb.Client()` collection configured with cosine distance (`hnsw:space = "cosine"`), reporting similarity as `1 - distance`.
- **Total Chunks (13):** `cancellation_policy.txt` (2), `plan_change_policy.txt` (3), `recharge_and_refund_policy.txt` (3), `retention_offers_policy.txt` (3), `technical_support_policy.txt` (2).

### 4(c). Retrieval Evaluation vs. Keyword Baseline (`policy_eval.csv`)

| Evaluation Metric | Result |
| :--- | :--- |
| **Answerable questions (12) â€” Top-3 file hit rate** | 12 / 12 (100%) |
| **Answerable questions (12) â€” Top-1 file hit rate** | 12 / 12 (100%) |
| **Answerable Top-1 cosine similarity range (mean)** | 0.334 to 0.637 (mean 0.514) |
| **Unanswerable Top-1 cosine similarities (4 questions)** | `0.069` (cricket world cup), `-0.047` (paneer recipe), `0.295` (student discount), `0.304` (international roaming) |
| **Keyword baseline Top-1 accuracy (12 answerable)** | 9 / 12 (75.0%) |

- **Why Meaning-Based Search Beats Keyword Matching:** Dense embeddings capture semantic synonyms (such as matching *"top-up money deducted"* to *"recharge debited"* or *"breaking up"* to *"pixelation"*), whereas exact keyword overlap misses paraphrased customer questions. Among the four unanswerable questions, *"Is international roaming available on the mobile app?"* (`0.304`) comes closest to the answerable range because `"mobile app"` overlaps semantically with Tata Play's app-based plan and closure policies.

### 4(d). Threshold Calibration & Grounded vs. Ungrounded QA (`outputs/rag_eval.csv`)
- **Chosen Rejection Threshold:** **`0.319`** (midpoint between lowest answerable `0.334` and highest unanswerable `0.304`).
- **Margin Honesty Note:** The gap between the highest unanswerable question (`0.304`) and lowest answerable question (`0.334`) is thinâ€”only **`0.030` wide**â€”meaning a minor embedding build shift could push a borderline query across the cutoff.
- **Grounded Prompt Results:** **12 of 12** answerable questions contain the exact expected policy fact, and **4 of 4** unanswerable questions receive the exact fallback `"I don't have enough information to answer that."`
- **Ungrounded Prompt Results:** Without the grounding rule and threshold, all **16 of 16** questions receive the exact same fabricated answer (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`).

### 4(e). Chunk Size Comparison (`size=200, overlap=30`)

| Setting | Total Chunks | Expected Fact in Top-3 Chunks | Grounded Answers Containing Fact |
| :--- | :---: | :---: | :---: |
| **`size=400, overlap=60`** | 13 | 12 / 12 | 12 / 12 |
| **`size=200, overlap=30`** | 25 | 11 / 12 | 8 / 12 |

- **Why Smaller Chunks Lost Information:** Splitting policies into 200-character fragments cuts multi-clause rules in half, separating condition keywords (like `"Standard plan"` or `"High risk subscriber"`) from their corresponding fee or eligibility figure. As a result, either the right fragment drops out of the top-3 results or the retrieved snippet lacks enough surrounding context for the model to match the question accurately.

---

## Task 5 â€” End-to-End Retention Copilot (`copilot.py`)

`copilot.py` connects all four parts for the 15 priority subscribers in `outputs/retention_priority.csv`: querying `data/tataplay.db` via SQL, rebuilding the 16 features via `features.py` (with `None -> np.nan`), verifying that re-scored probabilities from `outputs/churn_model.joblib` match to 4 decimal places, reading segments from `outputs/segments.csv`, retrieving policy context from ChromaDB, and validating every brief with Pydantic (`RetentionBrief`) and consistency checks into `outputs/retention_briefs.jsonl`.

### Policy Rule Summary (`retention_offers_policy.txt`)

| Subscriber Condition | Policy-Mandated Action | Policy Source |
| :--- | :--- | :--- |
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| `risk_band == "High"`, `< 3` failed recharges, and `tenure_months >= 12` | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |


# Limitations and Next Steps

1. **Synthetic Data & Simplified Behavior:** All subscriber profiles, recharge logs, and support tickets were generated deterministically from scripted rules rather than real Tata Play production telemetry.
2. **Single Historical Snapshot Window:** The churn model was trained on a single observation window ending 2026-03-31 to predict April 2026 cancellations; production deployment requires rolling monthly backtesting to monitor concept drift.
3. **Offline Deterministic Mock LLM:** All language-model classifications, extractions, and retention briefs used mock_llm.py rather than a live hosted LLM, so robustness against noisy real-world phrasing requires live validation.
4. **Retrospective Test-Set Priority List:** The 15-subscriber priority list in Part C was built from held-out test subscribers whose April 2026 outcomes were already known; live deployment must score active unlabelled subscribers ahead of renewal.
5. **Thin RAG Rejection Margin (0.030):** Only 0.030 cosine similarity separates the lowest answerable question (0.334) from the highest out-of-scope question (0.304), so adding a reranker is recommended before customer-facing use.




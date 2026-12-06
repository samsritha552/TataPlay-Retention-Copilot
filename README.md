# Tata Play Subscriber Retention & Support Copilot

An end-to-end data analytics, machine learning, and AI-powered customer support project built using Python, SQL, Scikit-learn, LangChain, Pydantic, ChromaDB, and Sentence Transformers.

The project analyzes synthetic Tata Play subscriber data to identify customers at risk of churn, understand subscriber segments, estimate revenue at risk, classify support tickets, retrieve relevant policy information, and generate personalized retention briefs.

---

## Overview

### Business Problem

Customer churn is a major challenge for subscription-based businesses. Identifying subscribers who may discontinue their subscriptions and understanding the reasons behind their behavior can help businesses take proactive retention measures.

This project simulates a subscriber retention and customer support system for Tata Play.

It combines four major components:

1. **Data Engineering and SQL Analytics:** Auditing, cleaning, and storing subscriber and recharge data in SQLite.
2. **Churn Prediction:** Building machine learning models to identify subscribers at risk of churn.
3. **Subscriber Analytics:** Segmenting subscribers, predicting future spending, and estimating revenue at risk.
4. **AI-Powered Support Copilot:** Classifying support tickets, extracting structured information, retrieving policy information using RAG, and generating retention briefs.

### Project Objectives

- Audit and clean inconsistent subscriber and recharge records.
- Build a relational SQLite database and perform business-oriented SQL analysis.
- Develop a churn prediction model without data leakage.
- Compare classification models and select a decision threshold using validation data.
- Identify meaningful subscriber segments using K-Means clustering.
- Predict future recharge amounts.
- Prioritize subscribers based on churn probability and revenue at risk.
- Classify customer support tickets using LLM prompting.
- Extract structured ticket information with Pydantic validation.
- Build a policy-based Retrieval-Augmented Generation (RAG) assistant.
- Generate personalized retention briefs using subscriber information and retrieved policy context.

### Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Database | SQLite, SQL |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| LLM Integration | Python Requests, supplied mock LLM |
| Prompt Engineering | LangChain Core |
| Structured Output | Pydantic |
| Retrieval-Augmented Generation | ChromaDB, Sentence Transformers |
| Version Control | Git, GitHub |

### Repository Structure

```text
TataPlay-Retention-Copilot/
│
├── generate_data.py
├── mock_llm.py
├── llm_client.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── processed/
│   ├── policies/
│   └── tataplay.db
│
├── sql/
│   └── queries.sql
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
│
└── src/
    ├── features.py
    │
    ├── part_a/
    │   ├── audit_data.py
    │   ├── inspect_values.py
    │   ├── clean_data.py
    │   ├── build_database.py
    │   └── run_queries.py
    │
    ├── part_b/
    │   ├── build_modeling_data.py
    │   ├── leakage_experiment.py
    │   ├── preprocessing.py
    │   ├── baseline_models.py
    │   ├── tune_models.py
    │   ├── select_threshold.py
    │   ├── evaluate_test.py
    │   └── explain_and_save.py
    │
    ├── part_c/
    │   ├── cluster_subscribers.py
    │   ├── profile_segments.py
    │   ├── correlation_analysis.py
    │   ├── spend_prediction.py
    │   └── revenue_at_risk.py
    │
    └── part_d/
        ├── test_llm_client.py
        ├── classify_tickets.py
        ├── extract_tickets.py
        ├── rag_policy_assistant.py
        └── copilot.py
```

---

## Reproduce

### Prerequisites

- Python 3.11 or 3.12 (Python 3.12.3 was used for development).
- SQLite 3.25 or later.
- Git.
- Windows PowerShell or an equivalent terminal.

The project uses synthetic data and the supplied offline mock LLM. No paid API subscription or API key is required for the default reproduction workflow.

### Setup and numbered reproduction commands

Run the following commands from the repository root in the order shown.

**1. Create a virtual environment**

```powershell
py -3.12 -m venv .venv
```

**2. Activate the virtual environment**

```powershell
.\.venv\Scripts\Activate.ps1
```

**3. Upgrade pip**

```powershell
python -m pip install --upgrade pip
```

**4. Install project dependencies**

```powershell
python -m pip install -r requirements.txt
```

**5. Generate the synthetic datasets**

```powershell
python generate_data.py
```

Expected output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### Part A — Data Engineering and SQL

**6. Audit the raw datasets**

```powershell
python -m src.part_a.audit_data
```

**7. Inspect data values**

```powershell
python -m src.part_a.inspect_values
```

**8. Clean the datasets**

```powershell
python -m src.part_a.clean_data
```

**9. Build the SQLite database**

```powershell
python -m src.part_a.build_database
```

**10. Execute SQL analyses**

```powershell
python -m src.part_a.run_queries
```

### Part B — Churn Prediction

**11. Build the modeling dataset and data splits**

```powershell
python -m src.part_b.build_modeling_data
```

**12. Run the data leakage experiment**

```powershell
python -m src.part_b.leakage_experiment
```

**13. Train and compare baseline models**

```powershell
python -m src.part_b.baseline_models
```

**14. Tune model hyperparameters**

```powershell
python -m src.part_b.tune_models
```

**15. Select the classification threshold using validation data**

```powershell
python -m src.part_b.select_threshold
```

**16. Evaluate the selected model on the test set**

```powershell
python -m src.part_b.evaluate_test
```

**17. Explain and save the selected churn model**

```powershell
python -m src.part_b.explain_and_save
```

### Part C — Subscriber Analytics

**18. Perform subscriber clustering**

```powershell
python -m src.part_c.cluster_subscribers
```

**19. Profile subscriber segments**

```powershell
python -m src.part_c.profile_segments
```

**20. Analyze feature correlations**

```powershell
python -m src.part_c.correlation_analysis
```

**21. Train and evaluate spend prediction models**

```powershell
python -m src.part_c.spend_prediction
```

**22. Calculate revenue at risk and retention priorities**

```powershell
python -m src.part_c.revenue_at_risk
```

### Part D — AI-Powered Support Copilot

**23. Test the LLM client**

```powershell
python -m src.part_d.test_llm_client
```

**24. Classify support tickets**

```powershell
python -m src.part_d.classify_tickets
```

**25. Extract structured ticket information**

```powershell
python -m src.part_d.extract_tickets
```

**26. Run the policy RAG assistant and evaluation**

```powershell
python -m src.part_d.rag_policy_assistant
```

**27. Generate retention copilot briefs**

```powershell
python -m src.part_d.copilot
```

The Sentence Transformers embedding model may be downloaded and cached during the first RAG execution.

### LLM Configuration

The project uses the supplied `mock_llm.py` implementation by default. All LLM demonstrations and evaluations can run offline without paid API access.

An optional live mode is supported through `llm_client.py`.

To enable live mode, configure the environment variables:

```powershell
$env:LLM_MODE = "live"
$env:OPENROUTER_API_KEY = "your_api_key"
```

The API key is read from the environment and is not stored in the source code.

The live endpoint is optional and is not required for reproducing the project results.

---

## Part A — Data Engineering and SQL Analytics

### 1. Data Auditing

The synthetic data generator creates:

| Dataset | Generated records |
|---|---:|
| Subscribers | 2,415 |
| Recharge attempts | 13,055 |
| Support tickets | 150 |
| Policy documents | 5 |

The subscriber dataset contains 2,400 distinct subscribers and 15 duplicate rows.

The recharge dataset contains 60 duplicate rows and 10 orphan records.

The audit identified:

- Inconsistent city spellings.
- Multiple spellings of automatic renewal values.
- Missing values in selected subscriber attributes.
- Invalid subscriber age values.
- Malformed recharge amount values.
- Inconsistent recharge status spellings.
- Duplicate and orphan recharge records.

### 2. Data Cleaning

The cleaning process included:

- Removing duplicate subscriber records.
- Standardizing city names.
- Normalizing automatic renewal values.
- Identifying invalid ages and treating them as missing.
- Removing duplicate recharge records.
- Removing recharge records with no matching subscriber.
- Rebuilding malformed recharge amounts using the subscriber's monthly recharge amount.
- Standardizing recharge status values.

Missing values were deliberately not imputed during Part A. Imputation was handled later inside the machine learning preprocessing pipeline.

Final cleaned dataset sizes:

| Dataset | Final records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

Cleaned subscriber data still contains missing values:

| Column | Missing values |
|---|---:|
| Age | 104 |
| Payment mode | 114 |
| Next-cycle recharge amount | 514 |

Recharge status distribution after cleaning:

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |
| **Total** | **12,985** |

Total successful recharge amount:

**₹6,457,573**

### 3. SQLite Database

A SQLite database named `tataplay.db` was created with three relational tables:

- `subscribers`
- `recharges`
- `plans`

The database was validated after loading:

| Table | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

Foreign key validation returned zero violations.

### 4. SQL Business Analysis

The project includes four major SQL analyses in `sql/queries.sql`.

**Q1 — Revenue by subscription plan**

| Plan | Revenue (₹) | Average recharge (₹) | Unique subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 — Subscribers without successful recharges**

A LEFT JOIN was used to retain subscribers even when they had no successful recharge records.

- Subscribers without successful recharges: **76**
- Of these, subscribers with zero tenure: **68**

An INNER JOIN would exclude subscribers without matching successful recharge records, so LEFT JOIN was more appropriate for this analysis.

**Q3 — Top spender in each city**

Window functions were used to compare subscriber spending across cities.

- `ROW_NUMBER()` selects exactly one subscriber per city.
- `RANK()` and `DENSE_RANK()` preserve ties.

Kolkata illustrates why tie handling matters: multiple subscribers shared the highest spending value of ₹6,876.

**Q4 — Running recharge total**

A window function calculates the cumulative successful recharge amount for a subscriber.

For subscriber `TP00010`:

- Successful recharge records: 5
- Recharge amount per record: ₹498
- Final cumulative recharge amount: **₹2,490**

---

## Part B — Machine Learning: Churn Prediction

### 1. Modeling Dataset

A subscriber-level modeling dataset was created using subscriber information and recharge behavior.

The observation window ends on **31 March 2026**. The churn label represents subscriber churn during **April 2026**.

Dataset summary:

| Metric | Value |
|---|---:|
| Distinct subscribers | 2,400 |
| Churned subscribers | 514 |
| Non-churned subscribers | 1,886 |
| Churn rate | 21.42% |

The modeling dataset contains:

- 12 numeric features.
- 4 categorical features.

The data was split into training, validation, and test sets using stratification.

| Dataset | Records | Churned |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |
| **Total** | **2,400** | **514** |

### 2. Data Leakage Experiment

Two experiments were performed to demonstrate the effect of data leakage.

Features that would only become known after the prediction point were excluded from the final model.

In particular:

- `closure_request_logged`
- `next_cycle_recharge_inr`

These features were excluded because they leak information about future subscriber behavior.

| Experiment | Accuracy | F1-score |
|---|---:|---:|
| With leakage features | 0.983 | 0.961 |
| Without leakage features | 0.823 | 0.514 |

The comparison demonstrates how leakage can produce misleadingly strong evaluation results.

### 3. Preprocessing

A Scikit-learn preprocessing pipeline was used.

**Numeric features:**

- Median imputation.
- Standard scaling.

**Categorical features:**

- Most-frequent imputation.
- One-hot encoding with unknown-category handling.

The preprocessing pipeline was fitted only on the training data and then applied to validation and test data.

The final transformed feature matrix contained **31 features**.

### 4. Baseline Models

The following models were compared:

| Model | Training Accuracy | Validation Accuracy | Validation F1 |
|---|---:|---:|---:|
| Majority Class | — | 0.785 | 0.000 |
| Logistic Regression | 0.833 | 0.833 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.514 |

The unrestricted decision tree and random forest showed signs of overfitting.

A tree-depth experiment identified depth 6 as a better-performing configuration, with validation F1 of approximately 0.545.

### 5. Hyperparameter Tuning

Five-fold stratified cross-validation was used for model tuning.

| Model | Selected configuration | Mean CV F1 |
|---|---|---:|
| Logistic Regression | C = 100 | 0.507 |
| Random Forest | 100 estimators, depth 8, max features 5 | 0.439 |

### 6. Threshold Selection

Instead of relying on the default classification threshold of 0.5, thresholds were evaluated using validation data.

The business cost function was:

- False Negative (FN): ₹1,200
- False Positive (FP): ₹300

The cost function:

`Total Cost = (FN × 1200) + (FP × 300)`

Selected validation thresholds:

| Model | Selected threshold | Validation cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹53,100 |

Random Forest was selected based on validation cost.

The test set was kept untouched until final evaluation.

### 7. Final Test Evaluation

The selected Random Forest model was evaluated on the test set using the threshold of 0.30.

| Metric | Random Forest |
|---|---:|
| True Negatives | 310 |
| False Positives | 67 |
| False Negatives | 29 |
| True Positives | 74 |
| Accuracy | 0.800 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1-score | 0.607 |
| Total business cost | ₹54,900 |

Comparison of business costs:

| Strategy | Cost |
|---|---:|
| No retention action | ₹123,600 |
| Offer everyone | ₹113,100 |
| Selected Random Forest | ₹54,900 |

The selected model reduced the estimated cost by **55.58% compared with taking no retention action**.

The model also achieved:

- Recall of 0.718.
- F1-score of 0.607.
- Business cost below the defined acceptance limit.

### 8. Model Interpretation

Random Forest feature importance identified the following influential features:

| Feature | Importance |
|---|---:|
| Support calls in last 90 days | 0.1961 |
| Recency days | 0.0906 |
| Tenure months | 0.0818 |
| Successful recharges in last 6 months | 0.0786 |
| HD viewing hours per week | 0.0668 |

Support call frequency was the strongest feature in the fitted model.

The selected model was saved as:

`outputs/churn_model.joblib`

The saved model was reloaded and tested to confirm that its predictions matched the original model.

---

## Part C — Subscriber Analytics and Revenue at Risk

### 1. Subscriber Segmentation

K-Means clustering was used to identify subscriber groups based on behavioral and subscription characteristics.

The number of clusters was evaluated using inertia and silhouette scores.

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.22 | 0.4199 |
| 3 | 2812.96 | 0.3464 |
| 4 | 2193.93 | 0.3400 |
| 5 | 1781.09 | 0.3434 |
| 6 | 1502.48 | 0.3440 |
| 7 | 1292.83 | 0.3638 |
| 8 | 1191.42 | 0.3355 |

K = 4 was selected to provide useful business-level segmentation, balancing cluster quality with interpretability.

### 2. Subscriber Segment Profiles

Four subscriber segments were identified.

| Segment | Subscribers | Mean Tenure | Weekly Viewing Hours | Mean Recharge (₹) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Value Seekers | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal Regulars | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

**Business interpretation and possible actions**

- **Value Seekers:** Offer affordable add-ons and suitable lower-priced plans.
- **Loyal Regulars:** Encourage automatic renewal and reward continued engagement.
- **Premium:** Provide premium content benefits and loyalty incentives.
- **At-Risk:** Prioritize proactive support and carefully targeted retention offers.

Cluster numbers are arbitrary identifiers. Segment names were assigned based on the observed subscriber characteristics.

A new subscriber example with four months of tenure, 15 weekly viewing hours, and a monthly recharge of ₹520 was assigned to the At-Risk segment.

### 3. Feature Correlation Analysis

The correlation analysis identified strong relationships between viewing behavior features.

| Feature Pair | Correlation |
|---|---:|
| Viewing hours and HD hours | 0.979 |
| Viewing hours and sports hours | 0.947 |
| Viewing hours and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |
| Sports hours and channels watched | 0.891 |

These strong correlations indicate that several viewing-related features contain overlapping information.

### 4. Future Spend Prediction

Regression models were trained to estimate `next_cycle_recharge_inr` for non-churned subscribers.

The target variable was predicted using:

- Monthly recharge amount.
- Tenure.
- Weekly viewing hours.
- HD viewing hours.
- Sports viewing hours.
- Number of channels watched.
- Support calls.

Dataset split:

- Training records: 1,508
- Test records: 378

Models compared:

- Linear Regression
- Ridge Regression
- Lasso Regression

Results:

| Model | Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | — | 0.993 | 20.1567 | 24.7015 |
| Ridge Regression | 0.01 | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso Regression | 0.1 | 0.9941 | 0.993 | 20.1135 | 24.6488 |

Ridge Regression was selected as the persisted spend prediction model.

The Lasso experiment showed that some correlated features received zero coefficients. This does not mean those features have no relationship with spending; correlated predictors can substitute for one another.

A coefficient stability experiment also showed lower coefficient variation for Ridge Regression compared with ordinary Linear Regression under correlated predictors.

### 5. Revenue at Risk and Retention Prioritization

Subscriber churn probabilities were combined with predicted next-cycle recharge amounts to prioritize retention efforts.

The priority score uses:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

The top 15 subscribers were saved in:

`outputs/retention_priority.csv`

Summary:

- Subscribers prioritized: **15**
- Total estimated revenue at risk: **₹8,716.53**
- Subscribers who actually churned among the top 15: **12**

The priority output includes:

- Subscriber ID.
- Churn probability.
- Predicted next recharge amount.
- Estimated revenue at risk.
- Subscriber segment.
- Actual churn label.

---

## Part D — AI-Powered Support Copilot

### Task 1 — LLM Client and Reliability

A reusable LLM client was implemented in `llm_client.py`.

The client supports:

- System, user, and assistant messages.
- Authorization and content-type headers.
- Configurable temperature and token limits.
- Offline execution through the supplied `mock_llm.py`.
- Optional live execution through an environment-configured endpoint.
- HTTP status validation.
- Exponential backoff for HTTP 429 rate limits.
- Clear error handling for unsuccessful requests.
- Warnings when the response reaches the token limit.

The retry mechanism retries only rate-limit responses, with a maximum of three retries.

Tests verified:

- Missing authorization returns HTTP 401.
- Incorrect endpoint returns HTTP 404.
- Token-limit warnings are detected.
- Conversation history is maintained correctly.
- The mock LLM can recover from temporary rate limits.

Test results:

- Successful calls: 30
- Recovered rate limits: 3
- Total mock requests: 33

### Task 2 — Support Ticket Classification

Support tickets were classified into four categories:

- Billing
- Signal
- Plan Change
- Cancellation

Three prompt strategies were evaluated:

1. Weak prompt.
2. Strong zero-shot prompt.
3. Few-shot prompt.

The few-shot prompt used labeled ticket examples to guide classification.

There were 150 total tickets, of which 146 contained readable ticket text. Four unreadable tickets were excluded from classification evaluation.

Results:

| Prompt Strategy | Valid Labels | Accuracy |
|---|---:|---:|
| Weak Prompt | 0/146 | 0% |
| Strong Zero-Shot | 146/146 | 84.25% |
| Few-Shot | 146/146 | 97.26% |

The few-shot prompt produced the strongest classification performance.

Four tickets were misclassified. The errors mainly involved overlapping customer intents, competing categories, and negation.

The results suggest that additional examples involving multiple intents and explicit negation could further improve classification.

Chain-of-thought prompting was not required for this fixed-label classification task.

Output:

`outputs/ticket_classification.csv`

### Task 3 — Structured Ticket Extraction

Pydantic was used to validate structured information extracted from support tickets.

The `TicketRecord` schema contains:

| Field | Type / Constraint |
|---|---|
| subscriber_id | Optional string |
| category | Literal: billing, signal, plan_change, cancellation, other |
| urgency | Integer from 1 to 5 |
| wants_refund | Boolean |

`PydanticOutputParser` was used to provide format instructions and validate model responses.

When validation failed, the previous assistant response and a validation-error message were included in the retry conversation.

Records that still failed validation were marked for manual review.

Results:

| Metric | Count |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review | 4 |
| Valid refund records | 31 |
| Valid records missing subscriber ID | 75 |
| Recovered rate limits | 23 |

Output:

`outputs/ticket_extractions.jsonl`

### Task 4 — Policy RAG Assistant

A Retrieval-Augmented Generation system was developed using:

- ChromaDB for vector storage.
- Sentence Transformers for embeddings.
- Policy documents as the knowledge source.
- Similarity-based retrieval.
- The supplied mock LLM for grounded responses.

Five policy documents were indexed:

1. Cancellation Policy.
2. Plan Change Policy.
3. Recharge and Refund Policy.
4. Retention Offers Policy.
5. Technical Support Policy.

The documents were split into chunks of 400 characters with an overlap of 60 characters.

This produced 13 chunks.

The retrieval process returns the top three relevant chunks with source names and similarity scores.

### Retrieval Evaluation

The evaluation contained 16 questions:

- 12 answerable policy questions.
- 4 unanswerable questions.

A keyword retrieval baseline was compared with embedding-based retrieval.

A similarity threshold was selected using the midpoint between the lowest answerable similarity and the highest unanswerable similarity.

| Evaluation Metric | Result |
|---|---:|
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Top-1 retrieval accuracy | 12/12 |
| Top-3 retrieval accuracy | 12/12 |
| Keyword baseline accuracy | 9/12 |
| Grounded answer facts correct | 12/12 |
| Unanswerable questions correctly refused | 4/4 |

Similarity threshold:

**0.3188**

The lowest answerable similarity was approximately 0.334, while the highest unanswerable similarity was approximately 0.3037.

The observed gap was approximately 0.0303.

### Chunk Size Experiment

A smaller chunk configuration was also tested:

| Configuration | Number of Chunks | Fact Present in Top 3 | Grounded Answer Facts Correct |
|---|---:|---:|---:|
| 400 characters, overlap 60 | 13 | 12/12 | 12/12 |
| 200 characters, overlap 30 | 25 | 11/12 | 8/12 |

The original 400-character chunk configuration performed better on this evaluation set.

The RAG assistant also correctly refused all four unanswerable questions instead of inventing unsupported policy information.

Output:

`outputs/rag_eval.csv`

### Task 5 — Personalized Retention Copilot

The retention copilot combines subscriber information, churn predictions, segment information, and retrieved policy context to generate retention briefs.

The copilot processes the top 15 subscribers from the retention priority list.

For each subscriber, it:

1. Retrieves subscriber information from SQLite.
2. Calculates relevant recharge behavior features.
3. Loads the selected churn model.
4. Recalculates the subscriber's churn probability.
5. Verifies that the recalculated probability matches the stored priority score.
6. Identifies the subscriber's segment.
7. Assigns a risk band.
8. Retrieves relevant retention policy information.
9. Generates a structured retention brief.
10. Validates the generated response using Pydantic.

Risk bands:

| Risk Band | Churn Probability |
|---|---|
| High | 0.40 or above |
| Medium | 0.20 to below 0.40 |
| Low | Below 0.20 |

### Retention Copilot Results

| Metric | Result |
|---|---:|
| Priority subscribers processed | 15 |
| Valid retention briefs | 15 |
| Manual review records | 0 |
| Recovered rate limits | 1 |

Risk band distribution:

| Risk Band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

Recommended action distribution:

| Recommended Action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount | 4 |
| No retention offer; monitor account | 1 |

All 15 briefs used the retention offers policy as their recorded policy source.

All 15 briefs passed validation on the first attempt.

Output:

`outputs/retention_briefs.jsonl`

---

## Limitations and Next Steps

### Limitations

1. **Synthetic Dataset:** The project uses generated subscriber, recharge, and ticket data. Results do not represent actual Tata Play customers or business performance.

2. **Limited Observation Window:** The churn prediction model uses a specific observation period and a single subsequent churn-label period. Its performance may change with different customer populations and time periods.

3. **Model Generalization:** The selected model was evaluated on a synthetic test set. Its real-world performance would require validation on actual production data.

4. **Churn Cost Assumptions:** The business cost function assigns fixed costs to false positives and false negatives. Actual retention costs and customer lifetime value may differ.

5. **Clustering Interpretation:** K-Means segment assignments depend on the selected features, preprocessing, and number of clusters. Segment names are business interpretations rather than predefined customer categories.

6. **Spend Prediction:** The high regression scores may partly reflect strong relationships between the generated target and input features. Performance should be tested on independent real-world data.

7. **Mock LLM:** The default LLM is deterministic and designed for offline testing. Its responses do not represent the full capabilities or variability of a production language model.

8. **RAG Evaluation Size:** The policy retrieval evaluation contains only 16 questions. The similarity threshold is based on this small evaluation set and may not generalize to larger collections of questions.

9. **Simplified Retention Rules:** Retention offers are generated using a limited set of predefined policy rules and synthetic subscriber information.

10. **Privacy and Production Readiness:** A real deployment would require appropriate customer-data protection, access controls, monitoring, human review, and integration with production systems.

### Next Steps

- Evaluate the churn model on real subscriber data and across multiple time periods.
- Incorporate additional behavioral and customer interaction features.
- Monitor model drift and retrain models when necessary.
- Improve the retention cost function using customer lifetime value and actual campaign costs.
- Expand subscriber segmentation with additional behavioral information.
- Evaluate spend prediction on independent future recharge data.
- Expand the ticket classification dataset with more complex and multi-intent examples.
- Increase the number and diversity of RAG evaluation questions.
- Improve retrieval quality through alternative chunking and ranking strategies.
- Add human approval and feedback for retention recommendations.
- Integrate the copilot with a real customer support workflow.

---

## Conclusion

The Tata Play Subscriber Retention & Support Copilot demonstrates an end-to-end workflow that connects data engineering, SQL analytics, machine learning, subscriber segmentation, revenue prioritization, LLM-based ticket processing, structured extraction, and policy-grounded retrieval.

The project demonstrates how subscriber data can be transformed into actionable insights and how predictive models and AI-assisted workflows can support proactive customer retention and customer service operations.

**Built using Python, SQL, Machine Learning, LangChain, Pydantic, ChromaDB, and Sentence Transformers.**
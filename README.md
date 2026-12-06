# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds an end-to-end subscriber analytics and retention support system using synthetic Tata Play subscriber, recharge, and support-ticket data.

The project combines data cleaning, SQL analytics, churn prediction, customer segmentation, spend prediction, ticket classification, structured information extraction, retrieval-augmented generation (RAG), and an AI-assisted retention copilot.

The system is designed to help a subscription business:

- Identify subscribers who are likely to churn.
- Understand customer segments and their behaviour.
- Estimate upcoming subscriber recharge value.
- Prioritize subscribers based on churn risk and revenue at risk.
- Classify support tickets and extract structured information.
- Retrieve relevant policy information and generate policy-grounded retention recommendations.

**Technology stack:** Python 3.12, pandas, NumPy, SQLite, scikit-learn, Joblib, LangChain Core, Pydantic, ChromaDB, Sentence Transformers, PyTorch, and Transformers.

All LLM demonstrations use the supplied deterministic `mock_llm.py` client by default. No paid API is required to reproduce the project.

---

## Reproduce

### Prerequisites

- Python 3.11 or 3.12 (this project was developed with Python 3.12.3).
- SQLite 3.25 or later.
- Git.
- Internet access for installing dependencies and downloading the embedding model on the first RAG run.

### Setup

Run these commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Generate the synthetic data

```powershell
python generate_data.py
```

Expected generator output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### Part A — Data audit, cleaning, and SQL

```powershell
python -m src.part_a.audit_data
python -m src.part_a.inspect_values
python -m src.part_a.clean_data
python -m src.part_a.build_database
python -m src.part_a.run_queries
```

### Part B — Churn prediction

```powershell
python -m src.part_b.build_modeling_data
python -m src.part_b.leakage_experiment
python -m src.part_b.baseline_models
python -m src.part_b.tune_models
python -m src.part_b.select_threshold
python -m src.part_b.evaluate_test
python -m src.part_b.explain_and_save
```

### Part C — Segmentation and revenue analysis

```powershell
python -m src.part_c.cluster_subscribers
python -m src.part_c.profile_segments
python -m src.part_c.correlation_analysis
python -m src.part_c.spend_prediction
python -m src.part_c.revenue_at_risk
```

### Part D — LLM applications and retention copilot

```powershell
python -m src.part_d.test_llm_client
python -m src.part_d.classify_tickets
python -m src.part_d.extract_tickets
python -m src.part_d.rag_policy_assistant
python -m src.part_d.copilot
```

The RAG and copilot steps use the Sentence Transformers embedding model. The model may be downloaded and cached the first time they run.

The default LLM mode is offline and uses `mock_llm.py`. No API key is needed for the reproduction commands above.

### Optional live LLM mode

The client supports an optional live mode using OpenRouter. To enable it, configure the following environment variables in your local terminal:

```powershell
$env:LLM_MODE = "live"
$env:OPENROUTER_API_KEY = "your_api_key"
```

Never commit API keys or `.env` files. The live endpoint is optional and is not required for the project evaluation.

---

## Part A

### Data audit and cleaning

The generated dataset contains subscriber records, monthly recharge attempts, support tickets, and policy documents.

The initial subscriber dataset contains 2,415 rows, including 15 duplicate rows. After deduplication and validation, 2,400 unique subscribers remain.

The recharge dataset initially contains 13,055 rows. Cleaning removes 60 duplicate rows and 10 orphan records, leaving 12,985 recharge records.

Key cleaning operations:

- Removed duplicate subscriber and recharge records.
- Standardized inconsistent city names and auto-renew values.
- Validated subscriber ages and removed invalid values.
- Standardized recharge status values.
- Rebuilt malformed recharge amounts using the subscriber's monthly recharge amount.
- Removed recharge records that referenced nonexistent subscribers.
- Preserved missing values instead of imputing them during Part A.

### Missing values

After cleaning, missing values remain in the subscriber dataset:

| Column | Missing values |
|---|---:|
| age | 104 |
| payment_mode | 114 |
| next_cycle_recharge_inr | 514 |

There are also 76 subscribers with missing recharge recency values in the modeling dataset.

Missing values are intentionally retained in Part A. Imputation is performed later inside the machine-learning preprocessing pipeline to prevent data leakage.

### SQLite database

The cleaned datasets are stored in `data/tataplay.db`.

| Table | Rows |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

Foreign-key validation returned zero violations.

### SQL analysis

Four SQL analyses were implemented in `sql/queries.sql`.

**Q1 — Revenue by plan**

| Plan | Successful recharge revenue (INR) | Average recharge (INR) | Unique subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 — Subscribers without successful recharges**

There are 76 subscribers without a successful recharge in the observation window. Of these, 68 have a tenure of zero months.

A `LEFT JOIN` is used to preserve subscribers who have no matching successful recharge. An `INNER JOIN` would exclude those subscribers.

**Q3 — Top spender in each city**

Window functions are used to rank subscribers by successful recharge spending within each city.

- `ROW_NUMBER()` selects exactly one subscriber per city using a deterministic subscriber-ID tie-breaker.
- `RANK()` and `DENSE_RANK()` preserve ties.

For example, Kolkata has two subscribers tied for the highest spending at INR 6,876.

**Q4 — Running recharge total**

For subscriber `TP00010`, five successful recharges of INR 498 produce a cumulative total of INR 2,490.

A window function calculates the running total.

---

## Part B

### Churn prediction

The modeling dataset contains 2,400 subscribers, of whom 514 are labeled as churned.

| Dataset | Subscribers | Churned |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |
| Total | 2,400 | 514 |

The churn label covers April 2026, while the observation window ends on March 31, 2026.

### Leakage experiment

Two experiments were conducted to demonstrate the effect of target leakage.

| Experiment | Accuracy | F1-score |
|---|---:|---:|
| With leakage features | 0.983 | 0.961 |
| Without leakage features | 0.823 | 0.514 |

`closure_request_logged` and `next_cycle_recharge_inr` were excluded from the final model because they contain information that would not be legitimately available at prediction time.

The experiment demonstrates why seemingly strong model performance can be misleading when leakage is present.

### Preprocessing

The preprocessing pipeline uses:

- Median imputation for numerical features.
- Standard scaling for numerical features.
- Most-frequent imputation for categorical features.
- One-hot encoding with unknown-category handling.

The preprocessing pipeline is fitted only on the training data. Validation and test data are transformed using the fitted training pipeline.

The resulting feature matrix contains 31 transformed features.

### Model comparison and tuning

The baseline models included a majority-class classifier, Logistic Regression, Decision Tree, and Random Forest.

A depth experiment was also conducted for the Decision Tree. The best validation F1-score occurred at depth 6, while deeper trees showed signs of overfitting.

Five-fold stratified cross-validation was used for hyperparameter tuning.

| Model | Best parameters | Mean CV F1 |
|---|---|---:|
| Logistic Regression | C = 100 | 0.507 |
| Random Forest | 100 estimators, max depth = 8, max features = 5 | 0.439 |

### Threshold selection

The business cost function assigns:

- INR 1,200 for each false negative.
- INR 300 for each false positive.

Threshold selection is performed using validation data only.

| Model | Selected threshold | Validation cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

Random Forest was selected based on the lower validation cost.

### Final test evaluation

The test set is evaluated only after model and threshold selection.

| Strategy | Test cost |
|---|---:|
| No retention action | INR 123,600 |
| Offer everyone | INR 113,100 |
| Logistic Regression | INR 51,000 |
| Random Forest | INR 54,900 |

Selected Random Forest test metrics:

| Metric | Result |
|---|---:|
| Accuracy | 0.800 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1-score | 0.607 |
| Business cost | INR 54,900 |

Confusion matrix:

| | Predicted not churned | Predicted churned |
|---|---:|---:|
| Actual not churned | 310 | 67 |
| Actual churned | 29 | 74 |

The selected model reduces test cost by approximately 55.58% compared with taking no retention action.

The model was selected using validation results, not by choosing whichever model performed best on the test set.

### Model interpretation

The leading Random Forest feature importances were:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.1961 |
| recency_days | 0.0906 |
| tenure_months | 0.0818 |
| n_success_6m | 0.0786 |
| hd_hours_per_week | 0.0668 |

The model and its preprocessing pipeline are saved in `outputs/churn_model.joblib`.

---

## Part C

### Subscriber segmentation

K-Means clustering was evaluated for values of K from 2 to 8 using inertia and silhouette score.

K = 4 was selected for useful business-level segmentation, even though K = 2 produced the highest silhouette score. The choice balances cluster separation with actionable business granularity.

### Segment profiles

| Segment | Subscribers | Mean tenure (months) | Weekly viewing hours | Mean recharge (INR) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Value Seekers | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal Regulars | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Suggested business actions:

- **Value Seekers:** Recommend affordable add-ons or suitable lower-priced plans.
- **Loyal Regulars:** Encourage auto-renewal and reward continued engagement.
- **Premium:** Offer loyalty benefits and premium content.
- **At-Risk:** Prioritize proactive support and targeted retention offers.

Cluster labels are assigned for interpretation; the numeric cluster IDs themselves do not have an inherent business meaning.

### Correlation analysis

Strong positive relationships were observed among viewing-related features:

| Feature pair | Correlation |
|---|---:|
| hours and HD hours | 0.979 |
| hours and sports hours | 0.947 |
| hours and channels | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels | 0.921 |
| sports hours and channels | 0.891 |

These correlations indicate substantial overlap among viewing-related predictors.

### Next-cycle spend prediction

Spend prediction was performed on non-churned subscribers.

The dataset was divided into 1,508 training records and 378 test records.

| Model | Alpha | CV R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | — | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.1135 | 24.6488 |

Ridge was selected as the final spend model.

The Lasso model set some coefficients to zero, illustrating how regularization can help with correlated predictors. A coefficient of zero should not be interpreted as proof that the feature has no relationship with spending.

A coefficient stability experiment showed:

| Model | Coefficient standard deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge | 0.8955 |

Ridge produced more stable coefficients under correlated predictors.

### Revenue at risk and retention priority

The retention priority list ranks subscribers using churn probability and predicted next-cycle recharge value.

Revenue at risk is calculated using:

`churn_probability × predicted_next_recharge_inr`

For the top 15 prioritized subscribers:

- Total estimated revenue at risk: INR 8,716.53.
- 12 of the 15 subscribers were actually labeled as churned.

The priority output includes subscriber ID, churn probability, predicted next recharge, revenue at risk, segment, and actual churn label.

The actual churn label is retained for retrospective evaluation and must not be used as an input to a real-time retention decision.

---

## Part D

### Task 1 — LLM client

A reusable LLM client was implemented in `llm_client.py`.

It supports:

- Authorization and request headers.
- Configurable temperature and token limits.
- HTTP error handling.
- Exponential backoff for HTTP 429 rate limits.
- Response extraction and token-length warnings.
- Optional live mode using environment variables.
- Default offline operation through the supplied mock client.

Tests verified:

- Missing authorization returns HTTP 401.
- Incorrect endpoint returns HTTP 404.
- A short token limit triggers a length warning.
- The mock client is memoryless unless conversation history is supplied.
- Thirty successful requests recover from three rate-limit responses, resulting in 33 total mock calls.

All tests passed.

### Task 2 — Ticket classification

A LangChain prompt pipeline was used to classify readable support tickets into four categories:

- Billing
- Signal
- Plan change
- Cancellation

The dataset contains 150 tickets, of which 146 are readable. Four unreadable tickets are excluded from classification.

Three prompt approaches were compared:

| Prompt | Valid labels | Accuracy |
|---|---:|---:|
| Weak prompt | 0/146 | 0% |
| Strong zero-shot | 146/146 | 84.25% |
| Few-shot | 146/146 | 97.26% |

Few-shot classification improved accuracy from 84.25% to 97.26%.

Four few-shot misclassifications involved competing intents or negation. For example, a subscriber explicitly stating that they do not want to cancel while reporting a signal issue was sometimes classified as cancellation.

A useful improvement would be to add examples containing multiple intents and explicit negation, while prioritizing the action the customer is actually requesting.

Chain-of-thought prompting was not necessary for this fixed four-category classification task. Few-shot examples provided strong performance without the additional token cost.

### Task 3 — Structured ticket extraction

Pydantic was used to validate structured ticket information.

The `TicketRecord` schema contains:

- `subscriber_id`
- `category`
- `urgency`
- `wants_refund`

Validation checks include category restrictions and an urgency range from 1 to 5.

The extraction pipeline processes all 150 tickets and allows up to two retries after an initial validation failure.

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review required | 4 |
| Valid records requesting refunds | 31 |
| Valid records with missing subscriber ID | 75 |

Pydantic successfully converts a string urgency value such as `"3"` into an integer and rejects invalid urgency values and unsupported categories.

### Task 4 — Policy RAG assistant

A retrieval-augmented generation pipeline was built using:

- Sentence Transformers with the MiniLM embedding model.
- ChromaDB for vector storage.
- Cosine-distance-based retrieval.
- Policy-grounded prompts.
- A keyword-overlap baseline for comparison.

Five policy documents were divided into 13 chunks using a chunk size of 400 characters and an overlap of 60 characters.

The evaluation dataset contains 16 questions: 12 answerable policy questions and 4 unanswerable questions.

A similarity threshold was selected using the midpoint between the lowest answerable similarity and highest unanswerable similarity.

| Evaluation | Result |
|---|---:|
| Lowest answerable similarity | 0.3340 |
| Highest unanswerable similarity | 0.3037 |
| Selected threshold | 0.3188 |
| Separation margin | 0.0303 |
| Top-1 retrieval accuracy | 12/12 |
| Top-3 retrieval accuracy | 12/12 |
| Keyword baseline | 9/12 |
| Grounded answer fact checks | 12/12 |
| Correct unanswerable refusals | 4/4 |

A smaller chunk experiment used a size of 200 and overlap of 30, producing 25 chunks.

Although the smaller chunks sometimes improved retrieval granularity, the fact was present in the top three results for 11/12 answerable questions, and grounded answer fact checks passed for 8/12. The original chunk configuration performed better overall on the evaluation set.

The assistant refuses to answer when the best retrieved similarity does not meet the selected threshold.

### Task 5 — Retention copilot

The retention copilot generates briefs for the 15 subscribers in the retention priority list.

It combines:

- Subscriber facts retrieved from SQLite.
- Churn probabilities from the saved churn model.
- Subscriber segments from the segmentation output.
- Relevant retention policy chunks retrieved through RAG.
- Structured LLM output validated using Pydantic.

Each brief contains the subscriber ID, risk band, recommended action, and policy source.

The system re-scores each subscriber and verifies that the result agrees with the stored churn probability to four decimal places.

Risk bands:

- High: churn probability >= 0.40.
- Medium: churn probability >= 0.20 and below 0.40.
- Low: churn probability below 0.20.

Retention recommendations follow the policy rules:

| Condition | Recommended action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of at least 12 months | 15% loyalty discount |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

Copilot results:

| Result | Count |
|---|---:|
| Priority subscribers | 15 |
| Valid briefs | 15 |
| Manual review required | 0 |
| High-risk subscribers | 14 |
| Medium-risk subscribers | 1 |
| Low-risk subscribers | 0 |

Recommended action distribution:

| Action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount | 4 |
| No retention offer; monitor account | 1 |

All 15 briefs cite `retention_offers_policy.txt` as their policy source and passed validation on the first attempt.

---

## Limitations and Next Steps

### Limitations

1. **Synthetic dataset:** The project uses generated data rather than real Tata Play subscriber records. Results should not be interpreted as actual company performance.

2. **Single observation window:** The churn model uses one defined observation period and an April 2026 churn label. It does not establish performance across multiple future periods.

3. **Deterministic mock LLM:** The default LLM client is a supplied deterministic mock, not a production language model. Real-world response quality, latency, and reliability may differ.

4. **Test-set-based priority list:** The retention priority list is produced for retrospective evaluation. A production workflow should generate priorities from current, unseen subscriber data.

5. **Thin RAG threshold margin:** The difference between the lowest answerable and highest unanswerable similarity is only 0.0303. More policy documents and a larger, more diverse evaluation set are needed to establish robust refusal behaviour.

6. **Model generalization:** Churn and spend model metrics are measured on synthetic data. Real deployment would require monitoring, temporal validation, retraining, and business review.

7. **Simplified retention rules:** The copilot uses a small set of fixed policy rules. A production system would need eligibility checks, offer budgets, customer consent, and safeguards against inappropriate recommendations.

### Next Steps

- Evaluate the churn model on additional time periods and real-world data.
- Monitor model drift and retention campaign outcomes.
- Improve ticket classification using multi-intent and negation examples.
- Expand the policy knowledge base and RAG evaluation dataset.
- Add stronger retrieval confidence checks and human review for uncertain answers.
- Integrate real customer-support and subscription systems through secure APIs.
- Evaluate live LLM performance before considering production deployment.

The project demonstrates an end-to-end workflow connecting subscriber analytics, machine learning, policy retrieval, and structured AI-assisted retention recommendations.
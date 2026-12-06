
"""Build validated, policy-grounded retention briefs for priority subscribers."""

import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm
from src.features import (
    ALL_FEATURES,
    build_single_subscriber_features,
)
from src.part_d.rag_policy_assistant import (
    build_collection,
    retrieve,
)


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "tataplay.db"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
OUTPUT_PATH = ROOT / "outputs" / "retention_briefs.jsonl"

AS_OF_DATE = pd.Timestamp("2026-03-31")
POLICY_FILENAME = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    """Validate the fields returned by the retention brief assistant."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=1)
    policy_source: str = Field(min_length=1)


def get_subscriber_facts(subscriber_id):
    """Read subscriber details and six-month recharge aggregates from SQLite."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:
        subscriber = connection.execute(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            (subscriber_id,),
        ).fetchone()

        if subscriber is None:
            raise ValueError(f"Subscriber not found: {subscriber_id}")

        recharge = connection.execute(
            """
            SELECT
                COALESCE(
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                    0
                ) AS n_success_6m,
                COALESCE(
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END),
                    0
                ) AS n_failed_6m,
                MAX(
                    CASE WHEN status = 'success'
                    THEN recharge_date END
                ) AS last_success_date
            FROM recharges
            WHERE subscriber_id = ?
              AND recharge_date <= '2026-03-31'
            """,
            (subscriber_id,),
        ).fetchone()

    finally:
        connection.close()

    subscriber = dict(subscriber)
    recharge = dict(recharge)

    last_success = recharge["last_success_date"]

    if last_success is None:
        recency_days = np.nan
    else:
        recency_days = (
            AS_OF_DATE - pd.Timestamp(last_success)
        ).days

    facts = {
        "n_success_6m": int(recharge["n_success_6m"]),
        "n_failed_6m": int(recharge["n_failed_6m"]),
        "recency_days": recency_days,
    }

    return subscriber, facts


def get_segment_name(subscriber_id, priority_row):
    """Look up the subscriber's segment in the segmentation output."""
    segments = pd.read_csv(SEGMENTS_PATH)

    if "subscriber_id" not in segments.columns:
        raise ValueError(
            "segments.csv must contain a subscriber_id column."
        )

    possible_names = ["segment_name", "segment", "cluster_name"]
    name_column = next(
        (name for name in possible_names if name in segments.columns),
        None,
    )

    if name_column is None:
        # The priority file also records the segment assigned in Part C.
        return str(priority_row["segment_name"])

    match = segments.loc[
        segments["subscriber_id"].astype(str) == str(subscriber_id)
    ]

    if match.empty:
        raise ValueError(
            f"Segment not found for subscriber {subscriber_id}."
        )

    return str(match.iloc[0][name_column])


def calculate_risk_band(probability):
    """Convert a churn probability into the project's risk bands."""
    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


def build_brief(
    subscriber_id,
    model=None,
    collection=None,
    priority_data=None,
):
    """Build and validate one policy-grounded retention brief."""
    if model is None:
        model = joblib.load(MODEL_PATH)

    if priority_data is None:
        priority_data = pd.read_csv(PRIORITY_PATH)

    if collection is None:
        _, collection, _ = build_collection()

    priority_match = priority_data.loc[
        priority_data["subscriber_id"].astype(str) == str(subscriber_id)
    ]

    if priority_match.empty:
        raise ValueError(
            f"Subscriber is not in the priority list: {subscriber_id}"
        )

    priority_row = priority_match.iloc[0]

    subscriber, recharge_facts = get_subscriber_facts(subscriber_id)

    feature_row = build_single_subscriber_features(
        subscriber,
        recharge_facts,
    )

    # SQLite represents missing values as None.
    # Convert them to NaN so sklearn's imputers handle them correctly.
    feature_row = feature_row.replace({None: np.nan})
    feature_row = feature_row[ALL_FEATURES]

    probability = float(model.predict_proba(feature_row)[0, 1])
    expected_probability = float(priority_row["churn_probability"])

    if round(probability, 4) != round(expected_probability, 4):
        raise AssertionError(
            f"Probability mismatch for {subscriber_id}: "
            f"re-scored={probability:.6f}, "
            f"priority={expected_probability:.6f}"
        )

    risk_band = calculate_risk_band(probability)
    tenure_months = int(subscriber["tenure_months"])
    failed_recharges = int(recharge_facts["n_failed_6m"])

    segment_name = get_segment_name(subscriber_id, priority_row)

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    retrieved_chunks = retrieve(collection, query, k=3)

    if not retrieved_chunks:
        raise RuntimeError(
            f"No policy chunks retrieved for {subscriber_id}."
        )

    policy_context_parts = []

    for item in retrieved_chunks:
        policy_context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    policy_context = "\n\n".join(policy_context_parts)

    system_message = """
RETENTION BRIEF

You are a retention operations assistant.

Return exactly one JSON object with these fields:
subscriber_id, risk_band, recommended_action, policy_source.

Use only the supplied subscriber facts and retrieved policy context.
Do not invent offers, eligibility rules, or policy sources.
Apply the policy rules in the supplied context.
If the subscriber is not eligible for an offer, state that no
retention offer applies and recommend continued monitoring.
The policy_source must be the exact filename shown in the context.
Return JSON only, with no Markdown fences or extra explanation.
""".strip()

    user_message = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}

POLICY CONTEXT:
{policy_context}"""

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    validated_brief = None
    validation_errors = []
    attempts = 0

    for attempt in range(3):
        attempts = attempt + 1

        reply = llm_client.call_llm(messages)

        try:
            brief = RetentionBrief.model_validate_json(reply)

            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Returned subscriber_id does not match the request."
                )

            if brief.risk_band != risk_band:
                raise ValueError(
                    "Returned risk_band does not match the calculated band."
                )

            retrieved_sources = {
                item["source"] for item in retrieved_chunks
            }

            if brief.policy_source not in retrieved_sources:
                raise ValueError(
                    "policy_source is not one of the retrieved filenames."
                )

            if brief.policy_source != POLICY_FILENAME:
                raise ValueError(
                    "The brief must cite the retention offers policy."
                )

            validated_brief = brief
            break

        except (ValidationError, ValueError) as error:
            validation_errors.append(str(error))

            messages.append({
                "role": "assistant",
                "content": reply,
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    f"{error}\n"
                    "Return a corrected JSON object only. "
                    "Use the same subscriber facts and policy context."
                ),
            })

    result = {
        "subscriber_id": subscriber_id,
        "churn_probability": probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment_name": segment_name,
        "retrieved_policy_chunks": [
            {
                "source": item["source"],
                "similarity": round(float(item["similarity"]), 4),
            }
            for item in retrieved_chunks
        ],
        "attempts": attempts,
        "status": "valid" if validated_brief else "manual_review",
        "validation_errors": validation_errors,
        "brief": (
            validated_brief.model_dump()
            if validated_brief is not None
            else None
        ),
    }

    return result


def main():
    """Generate and save briefs for all 15 retention-priority subscribers."""
    model = joblib.load(MODEL_PATH)
    priority_data = pd.read_csv(PRIORITY_PATH)

    # Build the vector collection once and reuse it for all subscribers.
    _, collection, chunk_counts = build_collection()

    print("Policy chunks:", chunk_counts)
    print("Priority subscribers:", len(priority_data))

    mock_llm.reset()

    results = []

    for subscriber_id in priority_data["subscriber_id"].astype(str):
        result = build_brief(
            subscriber_id,
            model=model,
            collection=collection,
            priority_data=priority_data,
        )

        results.append(result)

        print(
            f"{subscriber_id}: "
            f"{result['risk_band']} risk | "
            f"{result['status']} | "
            f"attempts={result['attempts']}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for result in results:
            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    valid_results = [
        result for result in results
        if result["status"] == "valid"
    ]

    print("\nRETENTION COPILOT SUMMARY")
    print("Total briefs:", len(results))
    print("Valid briefs:", len(valid_results))
    print("Manual review:", len(results) - len(valid_results))

    print("\nRisk band counts:")
    print(
        pd.Series(
            [result["risk_band"] for result in results]
        ).value_counts().to_string()
    )

    print("\nRecommended action counts:")
    actions = [
        result["brief"]["recommended_action"]
        for result in valid_results
    ]

    if actions:
        print(pd.Series(actions).value_counts().to_string())

    print("\nPolicy source counts:")
    sources = [
        result["brief"]["policy_source"]
        for result in valid_results
    ]

    if sources:
        print(pd.Series(sources).value_counts().to_string())

    print("\nRecovered mock rate limits:", llm_client.RATE_LIMIT_RECOVERIES)
    print("Saved:", OUTPUT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()

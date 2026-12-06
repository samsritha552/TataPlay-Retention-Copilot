
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/tataplay.db")
SQL_PATH = Path("sql/queries.sql")

# Read SQL file
sql_text = SQL_PATH.read_text(encoding="utf-8")

# Split the four queries using their section markers
sections = {}
current_name = None
current_lines = []

for line in sql_text.splitlines():
    if line.strip().startswith("-- Q"):
        if current_name and current_lines:
            sections[current_name] = "\n".join(current_lines)
        current_name = line.strip().lstrip("- ").split(":")[0]
        current_lines = []
    elif current_name:
        current_lines.append(line)

if current_name and current_lines:
    sections[current_name] = "\n".join(current_lines)

# Remove empty lines and comments, then execute each query


def clean_sql(statement):
    lines = [
        line for line in statement.splitlines()
        if line.strip() and not line.strip().startswith("--")
    ]
    return "\n".join(lines).strip().rstrip(";")


connection = sqlite3.connect(DB_PATH)

try:
    print("\n========== Q1: REVENUE BY PLAN ==========")

    q1 = clean_sql(sections["Q1"])
    q1_df = pd.read_sql_query(q1, connection)
    print(q1_df.to_string(index=False))

    # Confirm one SQL result using pandas groupby
    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers", connection
    )
    recharges = pd.read_sql_query(
        "SELECT * FROM recharges WHERE status = 'success'",
        connection
    )
    plans = pd.read_sql_query(
        "SELECT * FROM plans", connection
    )

    merged = recharges.merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="subscriber_id"
    ).merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id"
    )

    pandas_check = merged.groupby("plan_name").agg(
        total_revenue=("amount_inr", "sum"),
        average_recharge=("amount_inr", "mean"),
        unique_subscribers=("subscriber_id", "nunique")
    ).reset_index()

    print("\nPandas groupby confirmation — Premium:")
    print(
        pandas_check[
            pandas_check["plan_name"] == "Premium"
        ].round(2).to_string(index=False)
    )

    print("\n========== Q2: NEVER SUCCESSFULLY RECHARGED ==========")

    q2 = clean_sql(sections["Q2"])
    q2_df = pd.read_sql_query(q2, connection)

    print("Subscribers without successful recharges:", len(q2_df))
    print(
        "Of these, subscribers with zero tenure:",
        (q2_df["tenure_months"] == 0).sum()
    )

    print("\n========== Q3: CITY-WISE RANKING ==========")

    q3 = clean_sql(sections["Q3"])
    q3_df = pd.read_sql_query(q3, connection)

    rank_one_counts = (
        q3_df[q3_df["rank_position"] == 1]
        .groupby("city")
        .size()
        .sort_index()
    )

    print("\nNumber of subscribers with RANK() = 1 per city:")
    print(rank_one_counts.to_string())

    print("\nNumber of subscribers with ROW_NUMBER() = 1 per city:")
    print(
        q3_df[q3_df["row_number_position"] == 1]
        .groupby("city")
        .size()
        .sort_index()
        .to_string()
    )

    print("\nKolkata — first four rows:")
    print(
        q3_df[q3_df["city"] == "Kolkata"]
        .head(4)
        .to_string(index=False)
    )

    print("\n========== Q4: RUNNING TOTAL ==========")

    q4 = clean_sql(sections["Q4"])
    q4_df = pd.read_sql_query(q4, connection)

    print(q4_df.to_string(index=False))
    print("\nNumber of successful recharges:", len(q4_df))

    if not q4_df.empty:
        print("Final running total:", q4_df["running_total"].iloc[-1])

    print("\n========== ALL FOUR QUERIES EXECUTED ==========")

finally:
    connection.close()

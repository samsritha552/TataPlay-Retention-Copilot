
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/tataplay.db")
CLEAN_DIR = Path("data/clean")

# Load the corrected clean CSV files
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

connection = sqlite3.connect(DB_PATH)

try:
    connection.execute("PRAGMA foreign_keys = ON")
    cursor = connection.cursor()

    # Drop existing tables in dependency order
    cursor.execute("DROP TABLE IF EXISTS recharges")
    cursor.execute("DROP TABLE IF EXISTS subscribers")
    cursor.execute("DROP TABLE IF EXISTS plans")

    # Create plans table
    cursor.execute("""
        CREATE TABLE plans (
            plan_id TEXT PRIMARY KEY,
            plan_name TEXT NOT NULL,
            monthly_price_inr INTEGER,
            hd_included INTEGER,
            channel_count INTEGER
        )
    """)

    # Create subscribers table
    cursor.execute("""
        CREATE TABLE subscribers (
            subscriber_id TEXT PRIMARY KEY,
            city TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            tenure_months INTEGER,
            age REAL,
            payment_mode TEXT,
            auto_renew TEXT,
            add_on_count INTEGER,
            monthly_recharge_inr REAL,
            hours_watched_per_week REAL,
            hd_hours_per_week REAL,
            sports_hours_per_week REAL,
            channels_watched INTEGER,
            support_calls_90d INTEGER,
            closure_request_logged TEXT,
            next_cycle_recharge_inr REAL,
            churned INTEGER,
            FOREIGN KEY (plan_id)
                REFERENCES plans(plan_id)
        )
    """)

    # Create recharges table
    cursor.execute("""
        CREATE TABLE recharges (
            recharge_id TEXT PRIMARY KEY,
            subscriber_id TEXT NOT NULL,
            recharge_date TEXT,
            amount_inr REAL,
            status TEXT,
            channel TEXT,
            FOREIGN KEY (subscriber_id)
                REFERENCES subscribers(subscriber_id)
        )
    """)

    connection.commit()

    # Insert data in dependency order
    plans.to_sql(
        "plans", connection, if_exists="append", index=False
    )

    subscribers.to_sql(
        "subscribers", connection, if_exists="append", index=False
    )

    recharges.to_sql(
        "recharges", connection, if_exists="append", index=False
    )

    connection.commit()

    print("\n========== DATABASE SUMMARY ==========")

    for table in ["plans", "subscribers", "recharges"]:
        count = cursor.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]
        print(f"{table}: {count} rows")

    for table in ["subscribers", "recharges"]:
        violations = cursor.execute(
            f"PRAGMA foreign_key_check({table})"
        ).fetchall()
        print(f"{table} foreign key violations: {len(violations)}")

    print("\nSQLite database rebuilt successfully!")

except Exception:
    connection.rollback()
    raise

finally:
    connection.close()

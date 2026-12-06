
"""Compare weak, zero-shot, and few-shot ticket classification prompts."""

from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import llm_client
import mock_llm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TICKETS_FILE = PROJECT_ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_FILE = PROJECT_ROOT / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "ticket_classification.csv"

LABELS = {"billing", "signal", "plan_change", "cancellation"}


def your_function(prompt_value):
    """Convert LangChain messages into the format required by call_llm."""
    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content,
        })

    return llm_client.call_llm(messages, temperature=0.0, max_tokens=100)


def build_chain(system_prompt):
    """Build a classification chain from a system prompt."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}"),
    ])

    return prompt | your_function | StrOutputParser()


def run_classification(chain, tickets, run_name):
    """Classify all supplied tickets and report recovered rate limits."""
    mock_llm.reset()

    previous_recoveries = llm_client.RATE_LIMIT_RECOVERIES
    predictions = []

    for ticket in tickets:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip())

    recovered = (
        llm_client.RATE_LIMIT_RECOVERIES - previous_recoveries
    )

    valid_count = sum(
        prediction in LABELS for prediction in predictions
    )

    print(f"\n{run_name}")
    print(f"Tickets processed: {len(predictions)}")
    print(f"Valid labels: {valid_count}/{len(predictions)}")
    print(f"Recovered rate limits: {recovered}")

    return predictions


def main():
    """Run all three classification experiments and save results."""
    tickets_df = pd.read_csv(TICKETS_FILE)
    examples_df = pd.read_csv(EXAMPLES_FILE)

    # Exclude the four unreadable tickets.
    tickets_df = tickets_df[
        tickets_df["text"].notna()
        & tickets_df["text"].str.strip().ne("")
        & tickets_df["text"].str.strip().ne("...")
    ].copy()

    print("Readable tickets:", len(tickets_df))
    print("Few-shot examples:", len(examples_df))

    # 1. Weak prompt.
    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    # 2. Strong zero-shot prompt.
    strong_prompt = """
TICKET CLASSIFIER

You are a customer-support ticket classification assistant.

Classify the customer's ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Use only these allowed labels. Do not create new labels.
Return only the label, with no explanation or additional text.
"""

    # 3. Few-shot prompt: use the exact format expected by mock_llm.py.
    example_lines = []

    for _, example in examples_df.iterrows():
        example_lines.append(
            f"Ticket: {example['text']}\n"
            f"Label: {example['label']}"
        )

    few_shot_prompt = (
        strong_prompt
        + "\nHere are examples of correctly classified tickets:\n\n"
        + "\n\n".join(example_lines)
    )

    # Build the three chains.
    weak_chain = build_chain(weak_prompt)
    zero_shot_chain = build_chain(strong_prompt)
    few_shot_chain = build_chain(few_shot_prompt)

    ticket_texts = tickets_df["text"].tolist()

    # Run each experiment after resetting the mock.
    weak_predictions = run_classification(
        weak_chain, ticket_texts, "WEAK PROMPT"
    )

    zero_shot_predictions = run_classification(
        zero_shot_chain, ticket_texts, "STRONG ZERO-SHOT PROMPT"
    )

    few_shot_predictions = run_classification(
        few_shot_chain, ticket_texts, "FEW-SHOT PROMPT"
    )

    # Calculate accuracy for the two strict-label prompts.
    true_labels = tickets_df["true_category"].tolist()

    zero_correct = sum(
        predicted == actual
        for predicted, actual in zip(zero_shot_predictions, true_labels)
    )

    few_correct = sum(
        predicted == actual
        for predicted, actual in zip(few_shot_predictions, true_labels)
    )

    print("\n========== ACCURACY ==========")
    print(
        f"Zero-shot: {zero_correct}/{len(true_labels)} "
        f"({zero_correct / len(true_labels) * 100:.2f}%)"
    )
    print(
        f"Few-shot:  {few_correct}/{len(true_labels)} "
        f"({few_correct / len(true_labels) * 100:.2f}%)"
    )

    # Save the required output columns.
    results = pd.DataFrame({
        "ticket_id": tickets_df["ticket_id"].values,
        "true_category": true_labels,
        "zero_shot": zero_shot_predictions,
        "few_shot": few_shot_predictions,
    })

    results.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved classification results to: {OUTPUT_FILE}")

    # Display tickets misclassified by the few-shot prompt.
    mistakes = results[
        results["few_shot"] != results["true_category"]
    ]

    print("\n========== FEW-SHOT MISCLASSIFICATIONS ==========")
    print(f"Number of mistakes: {len(mistakes)}")

    for _, row in mistakes.iterrows():
        print(
            f"\n{row['ticket_id']}: {tickets_df.loc[
                tickets_df['ticket_id'] == row['ticket_id'], 'text'
            ].iloc[0]}"
        )
        print("Actual:", row["true_category"])
        print("Predicted:", row["few_shot"])


if __name__ == "__main__":
    main()

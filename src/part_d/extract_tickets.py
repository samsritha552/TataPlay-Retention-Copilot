
"""Extract and validate structured records from all support tickets."""

import json
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import llm_client
import mock_llm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TICKETS_FILE = PROJECT_ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "ticket_extractions.jsonl"


class TicketRecord(BaseModel):
    """Validated information extracted from a support ticket."""

    subscriber_id: str | None = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def your_function(prompt_value):
    """Send a LangChain prompt value to the configured LLM client."""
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

    return llm_client.call_llm(
        messages,
        temperature=0.0,
        max_tokens=300,
    )


def demonstrate_validation():
    """Demonstrate successful coercion and rejected invalid values."""
    print("\n========== PYDANTIC VALIDATION DEMO ==========")

    # Pydantic converts the string "3" into the integer 3.
    valid_record = TicketRecord.model_validate({
        "subscriber_id": "TP12345",
        "category": "billing",
        "urgency": "3",
        "wants_refund": True,
    })

    print("String urgency '3' converted to:", valid_record.urgency)
    print("Converted urgency type:", type(valid_record.urgency).__name__)

    # Urgency 9 violates the allowed range.
    try:
        TicketRecord.model_validate({
            "subscriber_id": "TP12345",
            "category": "billing",
            "urgency": 9,
            "wants_refund": False,
        })
    except ValidationError as error:
        for item in error.errors():
            print(
                "Invalid urgency:",
                "field =", item["loc"],
                "| error type =", item["type"],
            )

    # "refund" is not one of the allowed categories.
    try:
        TicketRecord.model_validate({
            "subscriber_id": "TP12345",
            "category": "refund",
            "urgency": 2,
            "wants_refund": True,
        })
    except ValidationError as error:
        for item in error.errors():
            print(
                "Invalid category:",
                "field =", item["loc"],
                "| error type =", item["type"],
            )


def build_extraction_chain(parser):
    """Build a prompt, LLM function, and Pydantic parser chain."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the requested fields from the support ticket.\n"
            "Return only a JSON object matching the required schema.\n"
            "{format_instructions}",
        ),
        ("human", "{ticket}"),
    ])

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | your_function | parser

    return prompt, chain


def extract_one_ticket(ticket_text, prompt, chain, parser):
    """Extract one ticket, retry validation failures twice, and return its status."""
    prompt_value = prompt.invoke({"ticket": ticket_text})

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content,
        }
        for message in prompt_value.to_messages()
    ]

    # First attempt: call the LLM and parse its response.
    first_reply = your_function(prompt_value)

    try:
        record = parser.parse(first_reply)
        return "valid", 1, record

    except (OutputParserException, ValidationError) as error:
        validation_message = str(error)

    # Preserve the invalid response and retry up to two times.
    messages.append({
        "role": "assistant",
        "content": first_reply,
    })

    for retry_number in range(2):
        messages.append({
            "role": "user",
            "content": "VALIDATION ERROR: " + validation_message,
        })

        reply = llm_client.call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
        )

        try:
            record = parser.parse(reply)
            return "valid", retry_number + 2, record

        except (OutputParserException, ValidationError) as error:
            validation_message = str(error)

        messages.append({
            "role": "assistant",
            "content": reply,
        })

    return "manual_review", 3, None


def main():
    """Process all tickets and save validated extraction results as JSONL."""
    demonstrate_validation()

    tickets_df = pd.read_csv(TICKETS_FILE)

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt, chain = build_extraction_chain(parser)

    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    results = []

    for _, row in tickets_df.iterrows():
        status, attempts, record = extract_one_ticket(
            str(row["text"]),
            prompt,
            chain,
            parser,
        )

        result = {
            "ticket_id": row["ticket_id"],
            "status": status,
            "attempts": attempts,
            "record": (
                record.model_dump()
                if record is not None
                else None
            ),
        }

        results.append(result)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    results_df = pd.DataFrame(results)

    valid = results_df[results_df["status"] == "valid"]
    first_attempt = valid[valid["attempts"] == 1]
    retried = valid[valid["attempts"] == 2]
    manual_review = results_df[
        results_df["status"] == "manual_review"
    ]

    print("\n========== EXTRACTION RESULTS ==========")
    print("Total tickets:", len(results_df))
    print("Valid on first attempt:", len(first_attempt))
    print("Valid after one retry:", len(retried))
    print("Manual review:", len(manual_review))
    print(
        "Recovered rate limits:",
        llm_client.RATE_LIMIT_RECOVERIES,
    )

    refund_count = sum(
        item["record"]["wants_refund"]
        for item in valid.to_dict("records")
    )

    missing_subscriber_count = sum(
        item["record"]["subscriber_id"] is None
        for item in valid.to_dict("records")
    )

    print("Valid records requesting refunds:", refund_count)
    print(
        "Valid records with missing subscriber ID:",
        missing_subscriber_count,
    )

    print("\nSaved output to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

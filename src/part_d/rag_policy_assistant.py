
"""Build and evaluate the Tata Play RAG policy assistant."""

import re
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

import llm_client
import mock_llm


PROJECT_ROOT = Path(__file__).resolve().parents[2]

POLICY_DIR = PROJECT_ROOT / "data" / "policies"
EVAL_FILE = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "rag_eval.csv"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

FALLBACK = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character-based chunks."""
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def load_policy_documents(size=400, overlap=60):
    """Load policy documents and create chunk IDs and metadata."""
    documents = []
    metadatas = []
    ids = []
    chunk_counts = {}

    for policy_file in sorted(POLICY_DIR.glob("*.txt")):
        text = policy_file.read_text(encoding="utf-8")
        chunks = chunk_text(text, size, overlap)

        chunk_counts[policy_file.name] = len(chunks)

        for chunk_number, chunk in enumerate(chunks):
            documents.append(chunk)

            metadatas.append({
                "source": policy_file.name,
                "chunk": chunk_number,
            })

            ids.append(
                f"{policy_file.stem}_chunk_{chunk_number}"
            )

    return documents, metadatas, ids, chunk_counts


def build_collection(size=400, overlap=60):
    """Build a fresh in-memory ChromaDB collection."""
    documents, metadatas, ids, chunk_counts = (
        load_policy_documents(size, overlap)
    )

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name=f"tataplay_policies_{size}_{overlap}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )

    return client, collection, chunk_counts


def retrieve(collection, query, k=3):
    """Retrieve relevant chunks and convert distance to similarity."""
    result = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        retrieved.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1 - distance,
            "text": document,
        })

    return retrieved


def answer(question, collection, threshold):
    """Answer a question using retrieved policy context and a similarity threshold."""
    sources = retrieve(collection, question, k=3)

    if not sources or sources[0]["similarity"] < threshold:
        return FALLBACK, sources

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in sources
    )

    system_message = (
        "POLICY ASSISTANT. Answer the question using only the "
        "provided policy context. If the answer is not present "
        "in the context, say exactly: "
        "I don't have enough information to answer that."
    )

    user_message = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    response = llm_client.call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ], temperature=0.0, max_tokens=300)

    return response.strip(), sources


def ungrounded_answer(question):
    """Demonstrate the model response without policy grounding."""
    response = llm_client.call_llm([
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question.",
        },
        {
            "role": "user",
            "content": question,
        },
    ], temperature=0.0, max_tokens=300)

    return response.strip()


def keyword_baseline(question, policy_texts):
    """Rank policy files by shared non-stopword tokens."""
    query_words = (
        set(re.findall(r"[a-z]+", question.lower()))
        - mock_llm.STOP
    )

    scores = {}

    for filename, text in policy_texts.items():
        document_words = (
            set(re.findall(r"[a-z]+", text.lower()))
            - mock_llm.STOP
        )

        scores[filename] = len(query_words & document_words)

    # Alphabetical order breaks ties.
    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )[0][0]


def evaluate_main_collection(collection, threshold):
    """Evaluate retrieval, grounded answers, and ungrounded answers."""
    evaluation = pd.read_csv(EVAL_FILE)

    policy_texts = {
        file.name: file.read_text(encoding="utf-8")
        for file in POLICY_DIR.glob("*.txt")
    }

    results = []

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        retrieved = retrieve(collection, question, k=3)

        top1_source = retrieved[0]["source"]
        top1_similarity = retrieved[0]["similarity"]

        hit_at_3 = (
            expected_file in [item["source"] for item in retrieved]
            if pd.notna(expected_file)
            else False
        )

        grounded_text, _ = answer(
            question,
            collection,
            threshold,
        )

        ungrounded_text = ungrounded_answer(question)

        results.append({
            "question": question,
            "expected_file": (
                expected_file if pd.notna(expected_file) else ""
            ),
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 6),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_text,
            "ungrounded_answer": ungrounded_text,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False)

    return results_df, policy_texts


def compare_chunk_sizes(threshold):
    """Compare retrieval and grounded answers using smaller chunks."""
    print("\n========== SMALL CHUNK EXPERIMENT ==========")

    client, small_collection, counts = build_collection(
        size=200,
        overlap=30,
    )

    print("Total chunks with size 200:", small_collection.count())

    evaluation = pd.read_csv(EVAL_FILE)
    answerable = evaluation[evaluation["expected_file"].notna()]

    fact_retrieval_hits = 0
    answer_fact_hits = 0

    for _, row in answerable.iterrows():
        question = row["question"]
        expected_fact = str(row["expected_fact"]).lower()

        retrieved = retrieve(
            small_collection,
            question,
            k=3,
        )

        combined_chunks = " ".join(
            item["text"].lower() for item in retrieved
        )

        if expected_fact in combined_chunks:
            fact_retrieval_hits += 1

        grounded_text, _ = answer(
            question,
            small_collection,
            threshold,
        )

        if expected_fact in grounded_text.lower():
            answer_fact_hits += 1

    print(
        "Expected facts present in top 3 chunks:",
        f"{fact_retrieval_hits}/{len(answerable)}",
    )

    print(
        "Grounded answers containing expected facts:",
        f"{answer_fact_hits}/{len(answerable)}",
    )


def main():
    """Build the RAG system and run its evaluation."""
    print("Building the policy knowledge base...")

    client, collection, chunk_counts = build_collection()

    print("\n========== CHUNK COUNTS ==========")

    for filename, count in chunk_counts.items():
        print(filename, ":", count)

    print("Total chunks:", collection.count())

    evaluation = pd.read_csv(EVAL_FILE)

    # Calculate similarities before selecting a threshold.
    similarity_rows = []

    for _, row in evaluation.iterrows():
        retrieved = retrieve(
            collection,
            row["question"],
            k=3,
        )

        similarity_rows.append({
            "expected_file": row["expected_file"],
            "top1_similarity": retrieved[0]["similarity"],
        })

    similarity_df = pd.DataFrame(similarity_rows)

    answerable = similarity_df[
        similarity_df["expected_file"].notna()
    ]

    unanswerable = similarity_df[
        similarity_df["expected_file"].isna()
    ]

    answerable_min = answerable["top1_similarity"].min()
    unanswerable_max = unanswerable["top1_similarity"].max()

    threshold = (answerable_min + unanswerable_max) / 2

    print("\n========== THRESHOLD CALIBRATION ==========")
    print("Lowest answerable similarity:", round(answerable_min, 4))
    print("Highest unanswerable similarity:", round(unanswerable_max, 4))
    print("Selected threshold:", round(threshold, 4))
    print(
        "Similarity gap:",
        round(answerable_min - unanswerable_max, 4),
    )

    # Reset mock state and rate-limit counter for the evaluation.
    mock_llm.reset()
    llm_client.RATE_LIMIT_RECOVERIES = 0

    results_df, policy_texts = evaluate_main_collection(
        collection,
        threshold,
    )

    answerable_results = results_df[
        results_df["expected_file"] != ""
    ]

    unanswerable_results = results_df[
        results_df["expected_file"] == ""
    ]

    top1_hits = sum(
        answerable_results["top1_source"]
        == answerable_results["expected_file"]
    )

    top3_hits = answerable_results["hit_at_3"].sum()

    keyword_hits = 0

    for _, row in answerable_results.iterrows():
        predicted = keyword_baseline(
            row["question"],
            policy_texts,
        )

        if predicted == row["expected_file"]:
            keyword_hits += 1

    fact_hits = sum(
        str(row["expected_fact"]).lower()
        in str(answer).lower()
        for (_, row), answer in zip(
            evaluation[evaluation["expected_file"].notna()].iterrows(),
            answerable_results["grounded_answer"],
        )
    )

    fallback_hits = sum(
        answer == FALLBACK
        for answer in unanswerable_results["grounded_answer"]
    )

    print("\n========== MAIN EVALUATION ==========")
    print("Answerable questions:", len(answerable_results))
    print("Top-1 correct:", f"{top1_hits}/12")
    print("Top-3 correct:", f"{top3_hits}/12")
    print("Keyword baseline correct:", f"{keyword_hits}/12")
    print("Grounded answers containing expected fact:", f"{fact_hits}/12")
    print("Unanswerable questions correctly refused:", f"{fallback_hits}/4")

    print(
        "\nAnswerable top-1 similarity range:",
        round(answerable["top1_similarity"].min(), 4),
        "to",
        round(answerable["top1_similarity"].max(), 4),
    )

    print(
        "Unanswerable top-1 similarity range:",
        round(unanswerable["top1_similarity"].min(), 4),
        "to",
        round(unanswerable["top1_similarity"].max(), 4),
    )

    print(
        "\nRecovered rate limits:",
        llm_client.RATE_LIMIT_RECOVERIES,
    )

    print("\nSaved evaluation to:", OUTPUT_FILE)

    # Show the four unanswerable questions and their closest policy.
    print("\n========== UNANSWERABLE QUESTIONS ==========")

    for _, row in unanswerable_results.iterrows():
        print("\nQuestion:", row["question"])
        print("Closest policy:", row["top1_source"])
        print("Similarity:", row["top1_similarity"])
        print("Grounded answer:", row["grounded_answer"])

    compare_chunk_sizes(threshold)


if __name__ == "__main__":
    main()

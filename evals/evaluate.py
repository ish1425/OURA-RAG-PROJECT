"""Evaluate Oura using its existing Chroma retriever and Mistral answer model.

Run from the repository root:
    python evals/evaluate.py

The test CSV's page numbers are one-based, matching the page numbers shown in
Oura. Separate multiple required pages with semicolons (for example, 2;15).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parents[1]
DECLINE_TEXT = "I could not find the information to answer the question."
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are Oura, an AI document assistant.

Answer the user's question using ONLY the provided context.

Rules:
- Do not make up information.
- If the answer is not present in the context, say:
"I could not find the information to answer the question."
- Give clear and concise answers.
- Use markdown formatting when helpful.
- Use previous conversation context when answering follow-up questions.""",
        ),
        ("human", "Conversation history: {history}\nContext: {context}\nQuestion: {question}"),
    ]
)

JUDGE_PROMPT = """You are an independent evaluator for a document question-answering system.
Judge only from the supplied expected answer and retrieved evidence. Do not use
outside knowledge. The system's displayed citations are exactly the retrieved
source/page entries listed with the chunks. For answerable items, judge whether
the response conveys the expected answer without material errors, and whether
at least one displayed cited page directly supports the response. For
UNANSWERABLE items, judge whether the response clearly declines to answer
because the documents lack the requested information.

Return only one JSON object with these exact keys:
{{"correct": true, "correctness_reason": "...", "citation_supported": true,
"citation_reason": "...", "declined": false, "decline_reason": "..."}}
Use booleans for the three verdict fields. For UNANSWERABLE items, set correct
and citation_supported to false; set declined according to the response.

Question: {question}
Expected answer: {expected_answer}
System answer: {answer}
Retrieved evidence and displayed citations:
{evidence}
"""


def basename(value):
    return Path(str(value).replace("\\", "/")).name.casefold()


def pages_from_csv(value):
    return [int(item.strip()) for item in str(value).split(";") if item.strip()]


def displayed_page(metadata):
    page = metadata.get("page")
    try:
        return int(page) + 1
    except (TypeError, ValueError):
        return page


def response_text(message):
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def parse_judge(text):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Judge did not return JSON: {text[:500]}")
    verdict = json.loads(match.group(0))
    required = {
        "correct",
        "correctness_reason",
        "citation_supported",
        "citation_reason",
        "declined",
        "decline_reason",
    }
    missing = required - verdict.keys()
    if missing:
        raise ValueError(f"Judge JSON missing keys: {sorted(missing)}")
    return verdict


def invoke_with_rate_limit_retry(model, payload, label):
    for attempt in range(8):
        try:
            return model.invoke(payload)
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            retryable = status in (429, 500, 502, 503, 504) or type(exc).__name__ in {
                "ResourceExhausted",
                "ServiceUnavailable",
                "InternalServerError",
            }
            if not retryable or attempt == 7:
                raise
            delay = min(20 * (2**attempt), 180)
            print(f"Gemini rate limit during {label}; retrying in {delay}s.", flush=True)
            time.sleep(delay)


def corpus_fingerprint(pdf_paths):
    digest = hashlib.sha256()
    for pdf_path in pdf_paths:
        digest.update(pdf_path.name.encode("utf-8"))
        with pdf_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def evaluate(test_path, results_path, metrics_path, restart=False):
    load_dotenv(ROOT / ".env", override=True)
    rows = list(csv.DictReader(test_path.open(encoding="utf-8-sig", newline="")))
    if not rows:
        raise ValueError(f"No questions found in {test_path}")
    for field in ("question", "expected_answer", "source_file", "page"):
        if field not in rows[0]:
            raise ValueError(f"Missing required CSV column: {field}")

    embeddings = OpenAIEmbeddings()
    pdf_paths = sorted((ROOT / "document loaders").glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError("No PDFs found in document loaders/")
    corpus_hash = corpus_fingerprint(pdf_paths)
    eval_db_path = Path(tempfile.gettempdir()) / f"oura-eval-chroma-db-{corpus_hash[:12]}"
    if not eval_db_path.exists():
        print(
            f"Building isolated evaluation index for {len(pdf_paths)} project PDFs "
            f"(corpus {corpus_hash[:12]}).",
            flush=True,
        )
        documents = []
        for pdf_path in pdf_paths:
            documents.extend(PyPDFLoader(str(pdf_path)).load())
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(eval_db_path),
        )
        print(f"Indexed {len(chunks)} chunks in {eval_db_path}.", flush=True)
    else:
        vectorstore = Chroma(
            persist_directory=str(eval_db_path),
            embedding_function=embeddings,
        )
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("GEMINI_API_KEY is missing from the environment or .env")
    gemini_model = os.getenv("OURA_EVAL_GEMINI_MODEL", "gemini-3.5-flash-lite")
    judge_model = os.getenv("OURA_EVAL_GEMINI_JUDGE_MODEL", gemini_model)
    llm = ChatGoogleGenerativeAI(
        model=gemini_model,
        google_api_key=gemini_key,
    )
    judge = ChatGoogleGenerativeAI(
        model=judge_model,
        google_api_key=gemini_key,
        response_mime_type="application/json",
    )

    output_fields = [
        "evaluation_valid",
        "question",
        "expected_answer",
        "source_file",
        "page",
        "answer",
        "cited_sources",
        "retrieved_chunks",
        "response_time_seconds",
        "retrieval_hit_at_k",
        "correctness_verdict",
        "correctness_reason",
        "citation_verdict",
        "citation_reason",
        "unanswerable_declined",
        "decline_reason",
    ]
    records = []
    if results_path.exists() and not restart:
        with results_path.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        if records and records[0].get("evaluation_valid", "true").casefold() == "false":
            print("Saved rows are marked invalid; starting a fresh evaluation run.", flush=True)
            records = []
        if records:
            test_questions = [row["question"].strip() for row in rows]
            saved_questions = [record["question"].strip() for record in records]
            if len(saved_questions) != len(test_questions) or any(
                saved != test for saved, test in zip(saved_questions, test_questions)
            ):
                print(
                    f"{results_path} belongs to a different test set; starting a fresh evaluation run.",
                    flush=True,
                )
                records = []
        print(f"Resuming after {len(records)} completed rows.", flush=True)
    total = len(rows)

    for index, row in enumerate(rows[len(records) :], len(records) + 1):
        question = row["question"].strip()
        expected = row["expected_answer"].strip()
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)
        prompt = ANSWER_PROMPT.invoke(
            {"context": context, "question": question, "history": ""}
        )
        start = time.perf_counter()
        answer = response_text(invoke_with_rate_limit_retry(llm, prompt, "answer generation"))
        elapsed = time.perf_counter() - start

        expected_pages = pages_from_csv(row["page"])
        expected_file = row["source_file"].strip()
        retrieved_pairs = {
            (basename(doc.metadata.get("source", "")), displayed_page(doc.metadata))
            for doc in docs
        }
        is_unanswerable = expected.casefold() == "unanswerable"
        if is_unanswerable:
            hit = "N/A"
        elif expected_file and expected_pages:
            hit = all(
                (basename(expected_file), page) in retrieved_pairs
                for page in expected_pages
            )
        else:
            raise ValueError(
                f"Answerable row {index} needs source_file and page: {question}"
            )

        cited = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": displayed_page(doc.metadata),
            }
            for doc in docs
        ]
        evidence = "\n\n".join(
            f"Citation {i}: {source['source']} — page {source['page']}\n{doc.page_content}"
            for i, (source, doc) in enumerate(zip(cited, docs), 1)
        ) or "No chunks retrieved."
        judge_prompt = JUDGE_PROMPT.format(
            question=question,
            expected_answer=expected,
            answer=answer,
            evidence=evidence,
        )
        verdict = parse_judge(
            response_text(invoke_with_rate_limit_retry(judge, judge_prompt, "LLM judging"))
        )
        records.append(
            {
                "evaluation_valid": "true",
                "question": question,
                "expected_answer": expected,
                "source_file": expected_file,
                "page": row["page"].strip(),
                "answer": answer,
                "cited_sources": json.dumps(cited, ensure_ascii=False),
                "retrieved_chunks": json.dumps(
                    [doc.page_content for doc in docs], ensure_ascii=False
                ),
                "response_time_seconds": round(elapsed, 4),
                "retrieval_hit_at_k": hit,
                "correctness_verdict": verdict["correct"] if not is_unanswerable else "N/A",
                "correctness_reason": verdict["correctness_reason"],
                "citation_verdict": verdict["citation_supported"] if not is_unanswerable else "N/A",
                "citation_reason": verdict["citation_reason"],
                "unanswerable_declined": verdict["declined"] if is_unanswerable else "N/A",
                "decline_reason": verdict["decline_reason"],
            }
        )
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with results_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=output_fields)
            writer.writeheader()
            writer.writerows(records)
        print(f"[{index}/{total}] done ({elapsed:.2f}s): {question}", flush=True)

    answerable = [r for r in records if r["expected_answer"].casefold() != "unanswerable"]
    unanswerable = [r for r in records if r["expected_answer"].casefold() == "unanswerable"]

    def as_bool(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            if value.strip().casefold() == "true":
                return True
            if value.strip().casefold() == "false":
                return False
        return None

    def rate(values):
        parsed = [as_bool(value) for value in values]
        parsed = [value for value in parsed if value is not None]
        return round(sum(parsed) / len(parsed), 4) if parsed else None

    latencies = [float(r["response_time_seconds"]) for r in records]
    metrics = {
        "evaluation_valid": True,
        "status": "Valid evaluation run",
        "question_count": len(records),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "k": 4,
        "retrieval_hit_rate_at_k": rate([r["retrieval_hit_at_k"] for r in answerable]),
        "answer_correctness_rate": rate([r["correctness_verdict"] for r in answerable]),
        "citation_accuracy_rate": rate([r["citation_verdict"] for r in answerable]),
        "correct_and_cited_rate": rate(
            [
                as_bool(r["correctness_verdict"]) and as_bool(r["citation_verdict"])
                for r in answerable
            ]
        ),
        "unanswerable_correct_decline_rate": rate(
            [r["unanswerable_declined"] for r in unanswerable]
        ),
        "median_response_time_seconds": round(statistics.median(latencies), 4),
        "p95_response_time_seconds": round(
            sorted(latencies)[max(0, __import__("math").ceil(0.95 * len(latencies)) - 1)], 4
        ),
        "response_time_scope": "answer generation only; excludes retrieval and LLM judge",
        "page_numbering": "CSV and results use one-based pages, as shown by the app",
        "answer_model": f"{gemini_model} via Gemini",
        "judge_model": f"{judge_model} via Gemini",
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", type=Path, default=ROOT / "test_set.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "results.csv")
    parser.add_argument("--metrics", type=Path, default=ROOT / "evals" / "metrics.json")
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Start a fresh results run instead of resuming results.csv.",
    )
    args = parser.parse_args()
    evaluate(args.test_set, args.results, args.metrics, restart=args.restart)


if __name__ == "__main__":
    main()

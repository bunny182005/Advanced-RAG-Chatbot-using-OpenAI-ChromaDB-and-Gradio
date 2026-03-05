

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Generator, Tuple

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from evaluation.test import TestQuestion, load_tests

# Import the RAG answer function
from implementation.answer import answer_question, fetch_context

# ============================================================
# Ollama judge LLM  (same model as your RAG stack)
# ============================================================
JUDGE_MODEL = "llama3.2"
_judge_llm = ChatOllama(model=JUDGE_MODEL, temperature=0)


def call_judge(prompt: str) -> str:
    """Call the local Ollama judge model."""
    messages = [
        SystemMessage(content="You are a strict, concise evaluator. Follow the instructions exactly."),
        HumanMessage(content=prompt),
    ]
    return _judge_llm.invoke(messages).content


# ============================================================
# Retrieval metrics
# ============================================================

@dataclass
class RetrievalResult:
    mrr: float        # Mean Reciprocal Rank (0–1)
    ndcg: float       # Normalised DCG (0–1)
    keyword_coverage: float  # % of required keywords found in retrieved context


def _keyword_coverage(docs, keywords: list[str]) -> float:
    """Fraction of required keywords that appear in the retrieved chunks."""
    if not keywords:
        return 100.0
    combined = " ".join(doc.page_content.lower() for doc in docs)
    found = sum(1 for kw in keywords if kw.lower() in combined)
    return 100.0 * found / len(keywords)


def _mrr(docs, keywords: list[str]) -> float:
    """
    Treat the first chunk that contains ANY required keyword as 'relevant'.
    MRR = 1 / rank_of_first_relevant  (0 if none found).
    """
    for rank, doc in enumerate(docs, start=1):
        text = doc.page_content.lower()
        if any(kw.lower() in text for kw in keywords):
            return 1.0 / rank
    return 0.0


def _ndcg(docs, keywords: list[str], k: int = 10) -> float:
    """
    Binary relevance: chunk is relevant if it contains any required keyword.
    nDCG@k compared to ideal (all relevant chunks at top).
    """
    relevances = [
        1 if any(kw.lower() in doc.page_content.lower() for kw in keywords) else 0
        for doc in docs[:k]
    ]
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))
    ideal = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(test: TestQuestion) -> RetrievalResult:
    docs = fetch_context(test.question)
    return RetrievalResult(
        mrr=_mrr(docs, test.keywords),
        ndcg=_ndcg(docs, test.keywords),
        keyword_coverage=_keyword_coverage(docs, test.keywords),
    )


def evaluate_all_retrieval() -> Generator[Tuple[TestQuestion, RetrievalResult, float], None, None]:
    tests = load_tests()
    total = len(tests)
    for i, test in enumerate(tests):
        result = evaluate_retrieval(test)
        yield test, result, (i + 1) / total


# ============================================================
# Answer evaluation
# ============================================================

_ANSWER_PROMPT = """\
You are evaluating a RAG system answer.

Question:
{question}

Reference answer:
{reference_answer}

System answer:
{system_answer}

Score the system answer from 0.0 to 1.0:
  1.0 = fully correct and complete
  0.5 = partially correct
  0.0 = wrong or missing

Reply ONLY with:  score: <number>
"""


def parse_score(text: str) -> float:
    """Extract a 0–1 float from the judge's reply."""
    match = re.search(r"score[^\d]*([01]\.?\d*)", text.lower())
    if match:
        val = float(match.group(1))
        return min(max(val, 0.0), 1.0)
    # fallback: grab first decimal-looking number
    match = re.search(r"([01]\.\d+)", text)
    return float(match.group(1)) if match else 0.0


def evaluate_answer(test: TestQuestion) -> Tuple[str, float]:
    """
    Returns (judge_text, score_0_to_1).
    """
    system_answer, _ = answer_question(test.question)
    prompt = _ANSWER_PROMPT.format(
        question=test.question,
        reference_answer=test.reference_answer,
        system_answer=system_answer,
    )
    judge_text = call_judge(prompt)
    score = parse_score(judge_text)
    return judge_text, score


def evaluate_all_answers() -> Generator[Tuple[TestQuestion, str, float], None, None]:
    tests = load_tests()
    total = len(tests)
    for i, test in enumerate(tests):
        judge_text, score = evaluate_answer(test)
        yield test, judge_text, (i + 1) / total